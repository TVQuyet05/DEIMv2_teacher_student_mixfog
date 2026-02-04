"""
Mean Teacher Training Engine for DEIMv2
Implements train_one_epoch with supervised loss, consistency loss, and MixStyle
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

from ..optim import ModelEMA, Warmup
from ..data import CocoEvaluator
from ..misc import MetricLogger, SmoothedValue, dist_utils


def sigmoid_rampup(current_epoch, rampup_length):
    """Sigmoid rampup for consistency weight scheduling"""
    if rampup_length == 0:
        return 1.0
    current = np.clip(current_epoch, 0.0, rampup_length)
    phase = 1.0 - current / rampup_length
    return float(np.exp(-5.0 * phase * phase))


def mixstyle_cross_domain(x1, x2, alpha=0.1, eps=1e-6):
    """
    MixStyle implementation for explicit cross-domain mixing
    Args:
        x1: first batch [B, C, H, W] 
        x2: second batch [B, C, H, W] (different domain order)
        alpha: interpolation strength
        eps: small value to avoid division by zero
    Returns:
        Mixed style tensor
    """
    if not x1.requires_grad:
        x1.requires_grad_(True)
    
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
    
    # Generate mixing weight
    lmda = torch.distributions.Beta(alpha, alpha).sample((B, 1, 1, 1)).to(x1.device)
    
    # Mix statistics between x1 and x2 (guaranteed cross-domain)
    mu_mix = lmda * mu1 + (1 - lmda) * mu2
    sig_mix = lmda * sig1 + (1 - lmda) * sig2
    
    # Apply mixed statistics to x1
    return x1_normed * sig_mix + mu_mix


def update_teacher_ema(student_model, teacher_model, alpha):
    """
    Update teacher model using exponential moving average of student weights
    Args:
        student_model: Student model (nn.Module)
        teacher_model: Teacher model (nn.Module)
        alpha: EMA decay factor (0.99 - 0.9999)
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
    Compute consistency loss between student and teacher predictions
    Uses Smooth L1 Loss on both classification logits and bounding box predictions
    
    Args:
        student_outputs: dict with 'pred_logits' and 'pred_boxes'
        teacher_outputs: dict with 'pred_logits' and 'pred_boxes'
    Returns:
        consistency_loss: scalar tensor
    """
    consistency_loss = 0.0
    
    # Consistency on classification logits
    student_logits = student_outputs['pred_logits']
    teacher_logits = teacher_outputs['pred_logits'].detach()
    
    # Use soft targets from teacher (after sigmoid)
    student_probs = torch.sigmoid(student_logits)
    teacher_probs = torch.sigmoid(teacher_logits)
    
    cls_consistency = F.smooth_l1_loss(student_probs, teacher_probs, reduction='mean')
    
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
    source_dataloader: Iterable,  # Clear images with labels
    target_dataloader: Iterable,  # Foggy images without labels
    optimizer: torch.optim.Optimizer,
    device: torch.device, 
    epoch: int, 
    max_norm: float = 0, 
    **kwargs
):
    """
    Train one epoch with Mean Teacher framework:
    1. Supervised loss on source domain (clear images)
    2. Consistency loss between student and teacher on target domain (foggy images)
    3. MixStyle for domain adaptation
    
    Args:
        self_lr_scheduler: Whether using self-defined lr scheduler
        lr_scheduler: Learning rate scheduler
        student_model: Student model to train
        teacher_model: Teacher model (EMA of student)
        criterion: Loss criterion
        source_dataloader: DataLoader for source domain (supervised)
        target_dataloader: DataLoader for target domain (unsupervised)
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch
        max_norm: Max gradient norm for clipping
        **kwargs: Additional arguments
    """
    student_model.train()
    teacher_model.eval()  # Teacher always in eval mode (no denoising needed)
    criterion.train()
    
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('sup_loss', SmoothedValue(window_size=20, fmt='{value:.4f}'))
    metric_logger.add_meter('con_loss', SmoothedValue(window_size=20, fmt='{value:.4f}'))
    header = 'Epoch: [{}]'.format(epoch)

    print_freq = kwargs.get('print_freq', 10)
    writer: SummaryWriter = kwargs.get('writer', None)
    scaler: GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler: Warmup = kwargs.get('lr_warmup_scheduler', None)
    
    # Mean Teacher specific params
    ema_decay = kwargs.get('ema_decay', 0.999)
    rampup_epochs = kwargs.get('rampup_epochs', 20)
    consistency_weight = kwargs.get('consistency_weight', 1.0)
    mixstyle_alpha = kwargs.get('mixstyle_alpha', 0.3)
    use_mixstyle = kwargs.get('use_mixstyle', True)

    # Calculate consistency weight with rampup
    current_consistency_weight = consistency_weight * sigmoid_rampup(epoch, rampup_epochs)
    
    cur_iters = epoch * len(source_dataloader)
    
    # Create cyclic iterator for target domain
    target_iter = cycle(target_dataloader)
    
    for i, (source_samples, source_targets) in enumerate(metric_logger.log_every(source_dataloader, print_freq, header)):
        # Get target domain batch
        target_samples, _ = next(target_iter)
        
        source_samples = source_samples.to(device)
        source_targets = [{k: v.to(device) for k, v in t.items()} for t in source_targets]
        target_samples = target_samples.to(device)
        
        global_step = epoch * len(source_dataloader) + i
        metas = dict(epoch=epoch, step=i, global_step=global_step, epoch_step=len(source_dataloader))
        
        optimizer.zero_grad()
        
        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                # ==================== MixStyle ====================
                if use_mixstyle and source_samples.size(0) == target_samples.size(0):
                    B_source = source_samples.size(0)
                    
                    # Create cross-domain pairs
                    X1 = torch.cat([source_samples, target_samples], dim=0)
                    X2 = torch.cat([target_samples, source_samples], dim=0)
                    
                    # Apply MixStyle
                    mixed_batch = mixstyle_cross_domain(X1, X2, alpha=mixstyle_alpha)
                    mixed_source = mixed_batch[:B_source]
                    mixed_target = mixed_batch[B_source:]
                    
                    # Combine original and mixed samples
                    combined_source = torch.cat([source_samples, mixed_source], dim=0)
                    combined_targets = source_targets + source_targets  # Duplicate targets
                    
                    combined_target = torch.cat([target_samples, mixed_target], dim=0)
                else:
                    combined_source = source_samples
                    combined_targets = source_targets
                    combined_target = target_samples
                
                # ==================== Supervised Loss ====================
                student_source_outputs = student_model(combined_source, targets=combined_targets)
                
                # Check for NaN in outputs
                if torch.isnan(student_source_outputs['pred_boxes']).any() or \
                   torch.isinf(student_source_outputs['pred_boxes']).any():
                    print("Warning: NaN/Inf in student outputs")
                    continue
                
                with torch.autocast(device_type=str(device), enabled=False):
                    supervised_loss_dict = criterion(student_source_outputs, combined_targets, **metas)
                
                supervised_loss = sum(supervised_loss_dict.values())
                
                # ==================== Consistency Loss ====================
                # For consistency loss, we need student outputs WITH gradient
                # but WITHOUT denoising training. We can't use eval mode for student
                # because we need gradients. Instead, we pass targets=None which
                # the decoder should handle in training mode by skipping denoising
                # when targets is None.
                
                # Teacher forward on target domain (no gradient, already in eval mode)
                with torch.no_grad():
                    teacher_target_outputs = teacher_model(combined_target)
                
                # Student forward - use a workaround by temporarily disabling denoising
                # We need gradients here, so we can't use eval mode
                # The model should handle targets=None by skipping denoising
                student_target_outputs = student_model(combined_target, targets=None)
                
                consistency_loss = compute_consistency_loss(
                    student_target_outputs, 
                    teacher_target_outputs
                )
                
                # ==================== Total Loss ====================
                total_loss = supervised_loss + current_consistency_weight * consistency_loss
            
            # Backward pass
            scaler.scale(total_loss).backward()
            
            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm)
            
            scaler.step(optimizer)
            scaler.update()
            
        else:
            # Non-AMP training path
            if use_mixstyle and source_samples.size(0) == target_samples.size(0):
                B_source = source_samples.size(0)
                X1 = torch.cat([source_samples, target_samples], dim=0)
                X2 = torch.cat([target_samples, source_samples], dim=0)
                mixed_batch = mixstyle_cross_domain(X1, X2, alpha=mixstyle_alpha)
                mixed_source = mixed_batch[:B_source]
                mixed_target = mixed_batch[B_source:]
                combined_source = torch.cat([source_samples, mixed_source], dim=0)
                combined_targets = source_targets + source_targets
                combined_target = torch.cat([target_samples, mixed_target], dim=0)
            else:
                combined_source = source_samples
                combined_targets = source_targets
                combined_target = target_samples
            
            # Supervised loss
            student_source_outputs = student_model(combined_source, targets=combined_targets)
            supervised_loss_dict = criterion(student_source_outputs, combined_targets, **metas)
            supervised_loss = sum(supervised_loss_dict.values())
            
            # Consistency loss - pass targets=None to skip denoising in decoder
            # Teacher is already in eval mode, use no_grad
            with torch.no_grad():
                teacher_target_outputs = teacher_model(combined_target)
            
            # Student forward on target - need gradients, targets=None skips denoising
            student_target_outputs = student_model(combined_target, targets=None)
            
            consistency_loss = compute_consistency_loss(student_target_outputs, teacher_target_outputs)
            
            # Total loss
            total_loss = supervised_loss + current_consistency_weight * consistency_loss
            
            total_loss.backward()
            
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm)
            
            optimizer.step()
        
        # ==================== Update Teacher (EMA) ====================
        update_teacher_ema(student_model, teacher_model, ema_decay)
        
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
