"""
Mean Teacher Solver for DEIMv2
Implements training with source domain (supervised) and target domain (unsupervised)
"""

import time
import json
import datetime
import copy
from copy import deepcopy

import torch

from ..misc import dist_utils
from ._solver import BaseSolver
from .mean_teacher_engine import train_one_epoch_mean_teacher, evaluate
from ..optim.lr_scheduler import FlatCosineLRScheduler
from ..core import create


def remove_module_prefix(state_dict):
    """Remove 'module.' prefix from state dict keys"""
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    return new_state_dict


class MeanTeacherSolver(BaseSolver):
    """
    Mean Teacher Solver for Domain Adaptation
    
    Training strategy:
    1. Train student on source domain (clear) with supervised loss
    2. Apply MixStyle for domain mixing
    3. Compute consistency loss between student and teacher on target domain (foggy)
    4. Update teacher using EMA of student
    5. Validate on target domain
    """
    
    def _setup(self):
        """Setup models, optimizer, etc."""
        cfg = self.cfg
        
        if cfg.device:
            device = torch.device(cfg.device)
        else:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create student model
        self.student_model = cfg.model
        
        # Load pretrained checkpoint for student
        if self.cfg.tuning:
            print(f'Loading pretrained checkpoint from {self.cfg.tuning}')
            self.load_tuning_state_for_model(self.student_model, self.cfg.tuning)
        
        self.student_model = dist_utils.warp_model(
            self.student_model.to(device), 
            sync_bn=cfg.sync_bn, 
            find_unused_parameters=cfg.find_unused_parameters
        )
        
        # Create teacher model as deep copy of student
        self.teacher_model = deepcopy(dist_utils.de_parallel(self.student_model))
        self.teacher_model = self.teacher_model.to(device)
        
        # Freeze teacher parameters (no gradient required)
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        
        self.criterion = self.to(cfg.criterion, device)
        self.postprocessor = self.to(cfg.postprocessor, device)
        
        self.scaler = cfg.scaler
        
        self.device = device
        self.last_epoch = self.cfg.last_epoch
        
        from pathlib import Path
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.writer = cfg.writer
        
        # Mean Teacher specific config
        mt_cfg = cfg.yaml_cfg.get('mean_teacher', {})
        self.ema_decay = mt_cfg.get('ema_decay', 0.999)
        self.rampup_epochs = mt_cfg.get('rampup_epochs', 20)
        self.consistency_weight = mt_cfg.get('consistency_weight', 1.0)
        self.mixstyle_alpha = mt_cfg.get('mixstyle_alpha', 0.3)
        self.use_mixstyle = mt_cfg.get('use_mixstyle', True)
        
        print(f"Mean Teacher Config:")
        print(f"  EMA Decay: {self.ema_decay}")
        print(f"  Rampup Epochs: {self.rampup_epochs}")
        print(f"  Consistency Weight: {self.consistency_weight}")
        print(f"  MixStyle Alpha: {self.mixstyle_alpha}")
        print(f"  Use MixStyle: {self.use_mixstyle}")
    
    def load_tuning_state_for_model(self, model, path: str):
        """Load pretrained weights for a model"""
        if path.startswith('http'):
            state = torch.hub.load_state_dict_from_url(path, map_location='cpu')
        else:
            state = torch.load(path, map_location='cpu')
        
        module = dist_utils.de_parallel(model)
        
        if 'ema' in state:
            pretrain_state_dict = state['ema']['module']
        elif 'model' in state:
            pretrain_state_dict = state['model']
        else:
            pretrain_state_dict = state
        
        pretrain_state_dict = remove_module_prefix(pretrain_state_dict)
        
        # Handle head parameter adjustment
        try:
            adjusted_state_dict = self._adjust_head_parameters(
                module.state_dict(), pretrain_state_dict
            )
            stat, infos = self._matched_state(module.state_dict(), adjusted_state_dict)
        except Exception:
            stat, infos = self._matched_state(module.state_dict(), pretrain_state_dict)
        
        module.load_state_dict(stat, strict=False)
        print(f'Loaded pretrained weights, {infos}')
    
    def create_optimizer_for_student(self):
        """Create optimizer for student model"""
        from ..core.yaml_config import YAMLConfig
        import re
        
        optimizer_cfg = copy.deepcopy(self.cfg.yaml_cfg.get('optimizer', {}))
        
        # Get optimizer params with regex matching
        model = dist_utils.de_parallel(self.student_model)
        params = YAMLConfig.get_optim_params(optimizer_cfg, model)
        
        # Create optimizer
        opt_type = optimizer_cfg.pop('type', 'AdamW')
        
        if opt_type == 'AdamW':
            import torch.optim as optim
            lr = optimizer_cfg.get('lr', 0.0002)
            betas = tuple(optimizer_cfg.get('betas', [0.9, 0.999]))
            weight_decay = optimizer_cfg.get('weight_decay', 0.0001)
            optimizer = optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer type: {opt_type}")
        
        # Set initial_lr for scheduler
        for param_group in optimizer.param_groups:
            param_group['initial_lr'] = param_group['lr']
        
        return optimizer
    
    def train(self):
        """Setup for training"""
        self._setup()
        
        # Create optimizer specifically for student model
        self.optimizer = self.create_optimizer_for_student()
        self.lr_scheduler = self.cfg.lr_scheduler
        self.lr_warmup_scheduler = self.cfg.lr_warmup_scheduler
        
        # Source domain dataloader (clear - supervised)
        self.source_dataloader = dist_utils.warp_loader(
            self.build_dataloader_from_cfg('source_dataloader'),
            shuffle=True
        )
        
        # Target domain dataloader (foggy - unsupervised)  
        self.target_dataloader = dist_utils.warp_loader(
            self.build_dataloader_from_cfg('target_dataloader'),
            shuffle=True
        )
        
        # Validation dataloader (foggy val)
        self.val_dataloader = dist_utils.warp_loader(
            self.cfg.val_dataloader, 
            shuffle=self.cfg.val_dataloader.shuffle
        )
        
        self.evaluator = self.cfg.evaluator
        
        # Resume if specified
        if self.cfg.resume:
            print(f'Resume checkpoint from {self.cfg.resume}')
            self.load_resume_state(self.cfg.resume)
    
    def build_dataloader_from_cfg(self, loader_name):
        """Build dataloader from yaml config"""
        from ..core import create
        from ..core.yaml_utils import merge_config
        
        loader_cfg = self.cfg.yaml_cfg.get(loader_name)
        if loader_cfg is None:
            raise ValueError(f"No {loader_name} config found in yaml")
        
        # Get batch size
        bs = loader_cfg.get('batch_size', 4)
        
        # Merge config properly without deepcopy of module objects
        # Add loader config to yaml_cfg temporarily
        self.cfg.yaml_cfg[loader_name] = loader_cfg
        global_cfg = merge_config(self.cfg.yaml_cfg, inplace=False, overwrite=False)
        
        print(f'Building {loader_name} with batch_size={bs}...')
        loader = create(loader_name, global_cfg, batch_size=bs)
        loader.shuffle = loader_cfg.get('shuffle', False)
        return loader
    
    def fit(self):
        """Main training loop"""
        self.train()
        args = self.cfg
        
        # Calculate model stats (simplified for mean teacher)
        n_params_trainable = sum([p.numel() for p in self.student_model.parameters() if p.requires_grad])
        n_params_frozen = sum([p.numel() for p in self.student_model.parameters() if not p.requires_grad])
        print(f'Student model - trainable parameters: {n_params_trainable}')
        print(f'Student model - frozen parameters: {n_params_frozen}')
        print("-" * 42 + "Start Mean Teacher Training" + "-" * 43)
        
        # Setup LR scheduler
        self.self_lr_scheduler = False
        if args.lrsheduler is not None:
            iter_per_epoch = len(self.source_dataloader)
            print("     ## Using Self-defined Scheduler-{} ## ".format(args.lrsheduler))
            self.lr_scheduler = FlatCosineLRScheduler(
                self.optimizer, args.lr_gamma, iter_per_epoch, 
                total_epochs=args.epoches, 
                warmup_iter=args.warmup_iter, 
                flat_epochs=args.flat_epoch, 
                no_aug_epochs=args.no_aug_epoch
            )
            self.self_lr_scheduler = True
        
        top1 = 0
        best_stat = {'epoch': -1}
        
        # Evaluate before training if resuming
        if self.last_epoch > 0:
            test_stats, coco_evaluator = evaluate(
                self.teacher_model,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device
            )
            for k in test_stats:
                best_stat['epoch'] = self.last_epoch
                best_stat[k] = test_stats[k][0]
                top1 = test_stats[k][0]
                print(f'best_stat: {best_stat}')
        
        best_stat_print = best_stat.copy()
        start_time = time.time()
        start_epoch = self.last_epoch + 1
        
        for epoch in range(start_epoch, args.epoches):
            # Set epoch for dataloaders
            self.source_dataloader.set_epoch(epoch)
            self.target_dataloader.set_epoch(epoch)
            
            if dist_utils.is_dist_available_and_initialized():
                self.source_dataloader.sampler.set_epoch(epoch)
                self.target_dataloader.sampler.set_epoch(epoch)
            
            # Train one epoch
            train_stats = train_one_epoch_mean_teacher(
                self.self_lr_scheduler,
                self.lr_scheduler,
                self.student_model,
                self.teacher_model,
                self.criterion,
                self.source_dataloader,
                self.target_dataloader,
                self.optimizer,
                self.device,
                epoch,
                max_norm=args.clip_max_norm,
                print_freq=args.print_freq,
                scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer,
                # Mean Teacher specific params
                ema_decay=self.ema_decay,
                rampup_epochs=self.rampup_epochs,
                consistency_weight=self.consistency_weight,
                mixstyle_alpha=self.mixstyle_alpha,
                use_mixstyle=self.use_mixstyle,
            )
            
            # Update LR scheduler
            if not self.self_lr_scheduler:
                if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                    self.lr_scheduler.step()
            
            self.last_epoch += 1
            
            # Save checkpoints
            if self.output_dir:
                checkpoint_paths = [self.output_dir / 'last.pth']
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f'checkpoint{epoch:04}.pth')
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)
            
            # Evaluate on target domain (foggy zurich val)
            print(f"\nEvaluating Teacher on Target Domain (Foggy Zurich)...")
            test_stats, coco_evaluator = evaluate(
                self.teacher_model,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device
            )
            
            # Log and save best model
            for k in test_stats:
                if self.writer and dist_utils.is_main_process():
                    for i, v in enumerate(test_stats[k]):
                        self.writer.add_scalar(f'Test/{k}_{i}', v, epoch)
                
                if k in best_stat:
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]
                
                if best_stat[k] > top1:
                    best_stat_print['epoch'] = epoch
                    top1 = best_stat[k]
                    if self.output_dir:
                        dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best.pth')
                
                best_stat_print[k] = max(best_stat[k], top1)
                print(f'best_stat: {best_stat_print}')
            
            # Log stats
            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                **{f'test_{k}': v for k, v in test_stats.items()},
                'epoch': epoch,
                'n_parameters': n_params_trainable
            }
            
            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")
                
                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(
                                coco_evaluator.coco_eval["bbox"].eval,
                                self.output_dir / "eval" / name
                            )
        
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print(f'Training time {total_time_str}')
    
    def val(self):
        """Validation only"""
        self._setup()
        
        self.val_dataloader = dist_utils.warp_loader(
            self.cfg.val_dataloader, 
            shuffle=self.cfg.val_dataloader.shuffle
        )
        
        self.evaluator = self.cfg.evaluator
        
        if self.cfg.resume:
            print(f'Resume checkpoint from {self.cfg.resume}')
            self.load_resume_state(self.cfg.resume)
        
        # Evaluate teacher model
        test_stats, coco_evaluator = evaluate(
            self.teacher_model, 
            self.criterion, 
            self.postprocessor,
            self.val_dataloader, 
            self.evaluator, 
            self.device
        )
        
        if self.output_dir:
            dist_utils.save_on_master(
                coco_evaluator.coco_eval["bbox"].eval, 
                self.output_dir / "eval.pth"
            )
        
        return test_stats
    
    def state_dict(self):
        """Get state dict for checkpointing"""
        state = {}
        state['date'] = datetime.datetime.now().isoformat()
        state['last_epoch'] = self.last_epoch
        
        # Save student model
        student = dist_utils.de_parallel(self.student_model)
        state['model'] = student.state_dict()
        
        # Save teacher model
        teacher = dist_utils.de_parallel(self.teacher_model)
        state['teacher_model'] = teacher.state_dict()
        
        # Save optimizer
        if hasattr(self, 'optimizer'):
            state['optimizer'] = self.optimizer.state_dict()
        
        # Save scaler
        if hasattr(self, 'scaler') and self.scaler is not None:
            state['scaler'] = self.scaler.state_dict()
        
        return state
    
    def load_state_dict(self, state):
        """Load state dict from checkpoint"""
        if 'last_epoch' in state:
            self.last_epoch = state['last_epoch']
            print('Load last_epoch')
        
        # Load student model
        if 'model' in state:
            student = dist_utils.de_parallel(self.student_model)
            student.load_state_dict(state['model'])
            print('Load student model')
        
        # Load teacher model
        if 'teacher_model' in state:
            teacher = dist_utils.de_parallel(self.teacher_model)
            teacher.load_state_dict(state['teacher_model'])
            print('Load teacher model')
        
        # Load optimizer
        if 'optimizer' in state and hasattr(self, 'optimizer'):
            self.optimizer.load_state_dict(state['optimizer'])
            print('Load optimizer')
        
        # Load scaler
        if 'scaler' in state and hasattr(self, 'scaler') and self.scaler is not None:
            self.scaler.load_state_dict(state['scaler'])
            print('Load scaler')
