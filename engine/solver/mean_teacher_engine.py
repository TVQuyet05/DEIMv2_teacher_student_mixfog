"""
Mean Teacher Training Engine for DEIMv2
Implements train_one_epoch with supervised loss, consistency loss, MixStyle and Noise Augmentation
Based on train_dual_mean_teacher.py from mean_teacher_student_yolo
"""

import sys
import math
import numpy as np
from typing import Iterable
from itertools import cycle

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.amp
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp.grad_scaler import GradScaler

import albumentations as A
from albumentations.pytorch import ToTensorV2

from ..optim import ModelEMA, Warmup
from ..data import CocoEvaluator
from ..misc import MetricLogger, SmoothedValue, dist_utils


def sigmoid_rampup(current_epoch, rampup_length):
    """
    Sigmoid rampup for consistency weight scheduling
    Same as train_dual_mean_teacher.py line 127-132
    """
    if rampup_length == 0:
        return 1.0
    current = np.clip(current_epoch, 0.0, rampup_length)
    phase = 1.0 - current / rampup_length
    return float(np.exp(-5.0 * phase * phase))


# ==================== Noise Augmentation ====================
# Similar to add_random_noise in train_dual_mean_teacher.py (from helpers/add_noise.py)
noise_augmentation = A.Compose([
    A.OneOf([
        A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
        A.MultiplicativeNoise(multiplier=(0.9, 1.1), per_channel=True, p=1.0),
    ], p=0.5),
    A.OneOf([
        A.MotionBlur(blur_limit=7, p=1.0),
        A.GaussianBlur(blur_limit=(3, 7), p=1.0),
        A.Defocus(radius=(3, 5), alias_blur=(0.1, 0.5), p=1.0),
    ], p=0.3),
    A.OneOf([
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=1.0),
    ], p=0.4),
    ToTensorV2(),
])


def add_random_noise(batch_imgs: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Add random noise augmentation to batch images
    Corresponds to add_random_noise() used in train_dual_mean_teacher.py lines 411-413
    
    Args:
        batch_imgs: torch tensor [B, C, H, W] normalized (0-1 range)
        device: target device
    Returns:
        torch tensor [B, C, H, W] with noise applied
    """
    imgs = batch_imgs.detach().cpu()
    
    # Check if normalized (values in 0-1 range) or already in 0-255
    is_normalized = imgs.max() <= 1.0
    if is_normalized:
        imgs = (imgs * 255).clamp(0, 255)
    
    imgs = imgs.to(torch.uint8)

    out = []
    for img in imgs:  # img shape: [C, H, W]
        # Convert to HWC for albumentations
        img_np = img.permute(1, 2, 0).numpy()
        # Apply augmentation (expects uint8 in 0-255)
        aug = noise_augmentation(image=img_np)['image']
        # ToTensorV2 outputs [C, H, W] float32 in 0-255
        out.append(aug)

    noisy_batch = torch.stack(out, dim=0)
    
    # Normalize back to 0-1 range if original was normalized
    if is_normalized:
        noisy_batch = noisy_batch / 255.0
    
    return noisy_batch.to(device)


def mixstyle_cross_domain(x1, x2, alpha=0.1, eps=1e-6):
    """
    MixStyle implementation for explicit cross-domain mixing
    Same as train_dual_mean_teacher.py lines 84-124
    
    Args:
        x1: first batch [B, C, H, W] - e.g., [source, target_student]
        x2: second batch [B, C, H, W] - e.g., [target_student, source] (reversed order)
        alpha: interpolation strength (default 0.3 in YOLO version, line 425)
        eps: small value to avoid division by zero
    Returns:
        mixed batch with cross-domain statistics
    """
    if not x1.requires_grad:
        return x1
    
    B = x1.size(0)
    if B < 2:
        return x1
    
    # Compute instance statistics for both batches
    mu1 = x1.mean(dim=[2, 3], keepdim=True)
    var1 = x1.var(dim=[2, 3], keepdim=True)
    sig1 = (var1 + eps).sqrt()
    
    mu2 = x2.mean(dim=[2, 3], keepdim=True)
    var2 = x2.var(dim=[2, 3], keepdim=True)
    sig2 = (var2 + eps).sqrt()
    
    # Normalize x1
    x1_normed = (x1 - mu1) / sig1
    
    # Generate mixing weight from Beta distribution
    lmda = torch.distributions.Beta(alpha, alpha).sample((B, 1, 1, 1)).to(x1.device)
    
    # Mix statistics between x1 and x2 (guaranteed cross-domain)
    mu_mix = lmda * mu1 + (1 - lmda) * mu2
    sig_mix = lmda * sig1 + (1 - lmda) * sig2
    
    # Apply mixed statistics to x1
    return x1_normed * sig_mix + mu_mix


def update_teacher_ema(student_model, teacher_model, alpha):
    """
    Update teacher model using exponential moving average of student weights
    Corresponds to update_teacher() in train_dual_mean_teacher.py line 521
    
    Args:
        student_model: Student model (nn.Module)
        teacher_model: Teacher model (nn.Module)  
        alpha: EMA decay factor (0.99 in YOLO version, line 186)
               teacher = alpha * teacher + (1 - alpha) * student
    """
    with torch.no_grad():
        student_state = dist_utils.de_parallel(student_model).state_dict()
        teacher_state = dist_utils.de_parallel(teacher_model).state_dict()
        
        for key in teacher_state.keys():
            if teacher_state[key].dtype.is_floating_point:
                teacher_state[key] = alpha * teacher_state[key] + (1 - alpha) * student_state[key]
        
        dist_utils.de_parallel(teacher_model).load_state_dict(teacher_state)


def compute_consistency_loss(student_outputs, teacher_outputs):
    """
    Compute consistency loss between student and teacher predictions on target domain
    Similar to train_dual_mean_teacher.py lines 483-492
    
    In YOLO version, consistency is computed on prediction heads:
        consistency_loss += F.smooth_l1_loss(student_tensor, teacher_tensor, reduction='mean')
    
    Args:
        student_outputs: dict with 'pred_logits' [B, num_queries, num_classes] 
                        and 'pred_boxes' [B, num_queries, 4]
        teacher_outputs: dict with 'pred_logits' and 'pred_boxes'
    Returns:
        consistency_loss: scalar tensor
    """
    consistency_loss = 0.0
    
    # Consistency on classification logits (similar to comparing prediction heads)
    student_logits = student_outputs['pred_logits']
    teacher_logits = teacher_outputs['pred_logits'].detach()
    
    # Use smooth_l1_loss as in YOLO version
    cls_consistency = F.smooth_l1_loss(student_logits, teacher_logits, reduction='mean')
    
    # Consistency on bounding boxes
    student_boxes = student_outputs['pred_boxes']
    teacher_boxes = teacher_outputs['pred_boxes'].detach()
    
    box_consistency = F.smooth_l1_loss(student_boxes, teacher_boxes, reduction='mean')
    
    # Combined consistency loss
    consistency_loss = cls_consistency + box_consistency
    
    return consistency_loss


def train_one_epoch_mean_teacher(
    self_lr_scheduler, 
    lr_scheduler, 
    student_model: torch.nn.Module, 
    teacher_model: torch.nn.Module,
    criterion: torch.nn.Module,
    source_dataloader: Iterable,  # Clear images with labels (train_loader in YOLO)
    target_dataloader: Iterable,  # Foggy images without labels (unsupervised_loader in YOLO)
    optimizer: torch.optim.Optimizer,  # student_optimizer in YOLO
    device: torch.device, 
    epoch: int, 
    max_norm: float = 0, 
    **kwargs
):
    """
    Train one epoch with Mean Teacher framework
    Based on train() function in train_dual_mean_teacher.py
    
    Training flow (lines 403-521 in YOLO version):
    1. Add noise to images: source_imgs, imgs_student, imgs_teacher
    2. Apply MixStyle cross-domain mixing
    3. Compute supervised loss on source domain
    4. Compute consistency loss on target domain (student vs teacher)
    5. Backward and optimize
    6. Update teacher with EMA
    
    Args:
        self_lr_scheduler: Whether using self-defined lr scheduler
        lr_scheduler: Learning rate scheduler (student_scheduler in YOLO)
        student_model: Student model to train
        teacher_model: Teacher model (EMA of student, frozen)
        criterion: Loss criterion (compute_loss in YOLO)
        source_dataloader: DataLoader for source domain - clear images with labels
        target_dataloader: DataLoader for target domain - foggy images without labels
        optimizer: Optimizer (student_optimizer in YOLO)
        device: Device to train on
        epoch: Current epoch
        max_norm: Max gradient norm for clipping (10.0 in YOLO, line 510)
        **kwargs: Additional arguments including:
            - alpha: EMA decay for teacher update (0.99 in YOLO)
            - rampup_length: Epochs for consistency weight rampup (20 in YOLO)
            - weight_consistency_loss: Max consistency weight (opt.weight_consistency_loss in YOLO)
            - mixstyle_alpha: MixStyle interpolation strength (0.3 in YOLO)
            - use_mixstyle: Whether to use MixStyle
            - use_noise_aug: Whether to use noise augmentation
    """
    # Set models to appropriate modes
    student_model.train()
    teacher_model.train()  # In YOLO version, teacher is also in train mode (line 381)
    criterion.train()
    
    # Setup metric logger
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('sup_loss', SmoothedValue(window_size=20, fmt='{value:.4f}'))
    metric_logger.add_meter('con_loss', SmoothedValue(window_size=20, fmt='{value:.4f}'))
    header = 'Epoch: [{}]'.format(epoch)

    # Get kwargs with defaults matching YOLO version
    print_freq = kwargs.get('print_freq', 10)
    writer: SummaryWriter = kwargs.get('writer', None)
    scaler: GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler: Warmup = kwargs.get('lr_warmup_scheduler', None)
    
    # Mean Teacher specific params (matching YOLO variable names)
    alpha = kwargs.get('alpha', 0.99)  # EMA decay, line 186 in YOLO
    rampup_length = kwargs.get('rampup_length', 20)  # line 406 in YOLO
    weight_consistency_loss = kwargs.get('weight_consistency_loss', 1.0)  # opt.weight_consistency_loss
    mixstyle_alpha = kwargs.get('mixstyle_alpha', 0.3)  # line 425 in YOLO
    use_mixstyle = kwargs.get('use_mixstyle', True)
    use_noise_aug = kwargs.get('use_noise_aug', True)

    # Calculate current consistency weight with sigmoid rampup (lines 406-407 in YOLO)
    current_consistency_weight = weight_consistency_loss * sigmoid_rampup(epoch, rampup_length)
    
    # Number of batches for iteration tracking
    nb = len(source_dataloader)
    cur_iters = epoch * nb
    
    # Create cyclic iterator for target domain (line 404 in YOLO)
    target_iter = cycle(target_dataloader)
    
    for i, (source_samples, source_targets) in enumerate(metric_logger.log_every(source_dataloader, print_freq, header)):
        # Get target domain batch (lines 408-409 in YOLO)
        target_samples, _ = next(target_iter)
        
        # Number of integrated batches since train start (line 412 in YOLO)
        ni = i + nb * epoch
        
        global_step = epoch * nb + i
        metas = dict(epoch=epoch, step=i, global_step=global_step, epoch_step=nb)
        
        optimizer.zero_grad()
        
        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                # ==================== Add Noise to Images ====================
                # Lines 411-413 in YOLO: add_random_noise to target_imgs and source_imgs
                if use_noise_aug:
                    imgs_student = add_random_noise(target_samples, device)
                    imgs_teacher = add_random_noise(target_samples, device)
                    source_imgs = add_random_noise(source_samples, device)
                else:
                    imgs_student = target_samples.to(device)
                    imgs_teacher = target_samples.to(device)
                    source_imgs = source_samples.to(device)
                
                # Move to device and normalize (lines 414-416 in YOLO)
                # Note: In YOLO, images are uint8 0-255, converted to float 0-1
                # In DEIM, images may already be normalized
                source_targets = [{k: v.to(device) for k, v in t.items()} for t in source_targets]
                
                # ==================== MixStyle Cross-Domain Mixing ====================
                # Lines 418-427 in YOLO
                if use_mixstyle and source_imgs.size(0) == imgs_student.size(0):
                    B_source = source_imgs.size(0)
                    
                    # Create cross-domain pairs (lines 419-420)
                    X1 = torch.cat([source_imgs, imgs_student], dim=0)
                    X2 = torch.cat([imgs_student, source_imgs], dim=0)
                    
                    # Apply MixStyle (line 425)
                    mixed_batch = mixstyle_cross_domain(X1, X2, alpha=mixstyle_alpha)
                    mixed_source_imgs = mixed_batch[:B_source]  # Manipulated source images
                    mixed_target_imgs = mixed_batch[B_source:]  # Manipulated target images
                    
                    # Combine original and mixed samples (lines 430-437)
                    target_imgs = torch.cat([imgs_student, mixed_target_imgs], dim=0)
                    teacher_imgs = torch.cat([imgs_teacher, mixed_target_imgs], dim=0)
                    source_imgs = torch.cat([source_imgs, mixed_source_imgs], dim=0)
                    
                    # Duplicate targets for both original and mixed source images
                    combined_source_targets = source_targets + source_targets
                else:
                    target_imgs = imgs_student
                    teacher_imgs = imgs_teacher
                    combined_source_targets = source_targets
                
                # ==================== Supervised Loss on Source Domain ====================
                # Lines 472-476 in YOLO: student_pred = student_model(source_imgs)
                student_source_outputs = student_model(source_imgs, targets=combined_source_targets)
                
                # Check for NaN in outputs
                if torch.isnan(student_source_outputs['pred_boxes']).any() or \
                   torch.isinf(student_source_outputs['pred_boxes']).any():
                    print("Warning: NaN/Inf in student outputs")
                    continue
                
                with torch.autocast(device_type=str(device), enabled=False):
                    supervised_loss_dict = criterion(student_source_outputs, combined_source_targets, **metas)
                
                supervised_loss = sum(supervised_loss_dict.values())
                
                # ==================== Consistency Loss on Target Domain ====================
                # Lines 479-492 in YOLO
                # Student forward on target domain
                student_target_outputs = student_model(target_imgs, targets=None)
                
                # Teacher forward on target domain (no gradient)
                with torch.no_grad():
                    teacher_target_outputs = teacher_model(teacher_imgs)
                
                # Compute consistency loss (line 488-491)
                consistency_loss = compute_consistency_loss(
                    student_target_outputs, 
                    teacher_target_outputs
                )
                
                # ==================== Total Loss ====================
                # Line 497 in YOLO
                total_loss = supervised_loss + current_consistency_weight * consistency_loss
            
            # ==================== Backward ====================
            # Line 505 in YOLO
            scaler.scale(total_loss).backward()
            
            # ==================== Optimize ====================
            # Lines 508-513 in YOLO
            scaler.unscale_(optimizer)
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            
        else:
            # Non-AMP training path (same logic without scaler)
            if use_noise_aug:
                imgs_student = add_random_noise(target_samples, device)
                imgs_teacher = add_random_noise(target_samples, device)
                source_imgs = add_random_noise(source_samples, device)
            else:
                imgs_student = target_samples.to(device)
                imgs_teacher = target_samples.to(device)
                source_imgs = source_samples.to(device)
            
            source_targets = [{k: v.to(device) for k, v in t.items()} for t in source_targets]
            
            # MixStyle
            if use_mixstyle and source_imgs.size(0) == imgs_student.size(0):
                B_source = source_imgs.size(0)
                X1 = torch.cat([source_imgs, imgs_student], dim=0)
                X2 = torch.cat([imgs_student, source_imgs], dim=0)
                mixed_batch = mixstyle_cross_domain(X1, X2, alpha=mixstyle_alpha)
                mixed_source_imgs = mixed_batch[:B_source]
                mixed_target_imgs = mixed_batch[B_source:]
                
                target_imgs = torch.cat([imgs_student, mixed_target_imgs], dim=0)
                teacher_imgs = torch.cat([imgs_teacher, mixed_target_imgs], dim=0)
                source_imgs = torch.cat([source_imgs, mixed_source_imgs], dim=0)
                combined_source_targets = source_targets + source_targets
            else:
                target_imgs = imgs_student
                teacher_imgs = imgs_teacher
                combined_source_targets = source_targets
            
            # Supervised loss
            student_source_outputs = student_model(source_imgs, targets=combined_source_targets)
            supervised_loss_dict = criterion(student_source_outputs, combined_source_targets, **metas)
            supervised_loss = sum(supervised_loss_dict.values())
            
            # Consistency loss
            student_target_outputs = student_model(target_imgs, targets=None)
            with torch.no_grad():
                teacher_target_outputs = teacher_model(teacher_imgs)
            consistency_loss = compute_consistency_loss(student_target_outputs, teacher_target_outputs)
            
            # Total loss and backward
            total_loss = supervised_loss + current_consistency_weight * consistency_loss
            total_loss.backward()
            
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm)
            
            optimizer.step()
            optimizer.zero_grad()
        
        # ==================== Update Teacher with EMA ====================
        # Line 521 in YOLO: update_teacher(student_model, teacher_model, alpha)
        update_teacher_ema(student_model, teacher_model, alpha)
        
        # ==================== Learning Rate Scheduling ====================
        if self_lr_scheduler:
            optimizer = lr_scheduler.step(cur_iters + i, optimizer)
        else:
            if lr_warmup_scheduler is not None:
                lr_warmup_scheduler.step()
        
        # ==================== Logging ====================
        loss_dict_reduced = dist_utils.reduce_dict(supervised_loss_dict)
        supervised_loss_value = sum(loss_dict_reduced.values())
        
        if not math.isfinite(supervised_loss_value):
            print("Loss is {}, stopping training".format(supervised_loss_value))
            print(loss_dict_reduced)
            sys.exit(1)
        
        metric_logger.update(loss=supervised_loss_value + consistency_loss.item(), **loss_dict_reduced)
        metric_logger.update(sup_loss=supervised_loss_value)
        metric_logger.update(con_loss=consistency_loss.item())
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        
        if writer and dist_utils.is_main_process() and global_step % 10 == 0:
            writer.add_scalar('Loss/total', (supervised_loss_value + consistency_loss).item(), global_step)
            writer.add_scalar('Loss/supervised', supervised_loss_value.item(), global_step)
            writer.add_scalar('Loss/consistency', consistency_loss.item(), global_step)
            writer.add_scalar('Loss/consistency_weight', current_consistency_weight, global_step)
            for j, pg in enumerate(optimizer.param_groups):
                writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar(f'Loss/{k}', v.item(), global_step)
    
    # Gather stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model: torch.nn.Module, criterion: torch.nn.Module, postprocessor, 
             data_loader, coco_evaluator: CocoEvaluator, device):
    """
    Evaluate model on validation set
    Similar to validate.run() in YOLO version (lines 545-556)
    """
    model.eval()
    criterion.eval()
    coco_evaluator.cleanup()

    metric_logger = MetricLogger(delimiter="  ")
    header = 'Test:'

    iou_types = coco_evaluator.iou_types

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)

        results = postprocessor(outputs, orig_target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = {}
    if coco_evaluator is not None:
        if 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in iou_types:
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()

    return stats, coco_evaluator
