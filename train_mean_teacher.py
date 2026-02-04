"""
Mean Teacher Training Script for DEIMv2
Domain Adaptation from Clear (Source) to Foggy (Target) domain

Usage:
    # Training with Mean Teacher
    python train_mean_teacher.py -c configs/mean_teacher/deimv2_dinov3_s_mean_teacher.yml \
        -t ckpts/deimv2_dinov3_s_coco_pretrained.pth
    
    # Resume training
    python train_mean_teacher.py -c configs/mean_teacher/deimv2_dinov3_s_mean_teacher.yml \
        -r outputs/deimv2_dinov3_s_mean_teacher/last.pth
    
    # Test only
    python train_mean_teacher.py -c configs/mean_teacher/deimv2_dinov3_s_mean_teacher.yml \
        -r outputs/deimv2_dinov3_s_mean_teacher/best.pth --test-only
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import argparse

from engine.misc import dist_utils
from engine.core import YAMLConfig, yaml_utils
from engine.solver import TASKS

debug = False

if debug:
    import torch
    def custom_repr(self):
        return f'{{Tensor:{tuple(self.shape)}}} {original_repr(self)}'
    original_repr = torch.Tensor.__repr__
    torch.Tensor.__repr__ = custom_repr


def main(args) -> None:
    """Main training function for Mean Teacher"""
    
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)

    assert not all([args.tuning, args.resume]), \
        'Only support from_scratch or resume or tuning at one time'

    # Parse CLI updates
    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({k: v for k, v in args.__dict__.items() \
        if k not in ['update', ] and v is not None})

    # Load config
    cfg = YAMLConfig(args.config, **update_dict)

    # Disable pretrained backbone when tuning/resuming
    if args.resume or args.tuning:
        if 'HGNetv2' in cfg.yaml_cfg:
            cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        if 'DINOv3STAs' in cfg.yaml_cfg:
            # DINOv3 weights will be loaded from checkpoint
            pass

    print('='*80)
    print('Mean Teacher Training for DEIMv2')
    print('='*80)
    print(f'Config: {args.config}')
    print(f'Task: {cfg.yaml_cfg.get("task", "detection")}')
    print(f'Output Dir: {cfg.yaml_cfg.get("output_dir", "./outputs")}')
    print('='*80)

    # Get solver for task type
    task = cfg.yaml_cfg.get('task', 'detection')
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}. Available: {list(TASKS.keys())}")
    
    solver = TASKS[task](cfg)

    if args.test_only:
        solver.val()
    else:
        solver.fit()

    dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Mean Teacher Training for DEIMv2')

    # Config file
    parser.add_argument('-c', '--config', type=str, 
                        default='configs/mean_teacher/deimv2_dinov3_s_mean_teacher.yml',
                        help='Path to config file')
    
    # Checkpoint loading
    parser.add_argument('-r', '--resume', type=str, 
                        help='Resume from checkpoint')
    parser.add_argument('-t', '--tuning', type=str, 
                        help='Fine-tune from pretrained checkpoint (e.g., ckpts/deimv2_dinov3_s_coco_pretrained.pth)')
    
    # Device and training settings
    parser.add_argument('-d', '--device', type=str, 
                        help='Device to use (e.g., cuda:0)')
    parser.add_argument('--seed', type=int, default=42, 
                        help='Random seed for reproducibility')
    parser.add_argument('--use-amp', action='store_true', 
                        help='Use automatic mixed precision training')
    
    # Output settings
    parser.add_argument('--output-dir', type=str, 
                        help='Output directory for checkpoints and logs')
    parser.add_argument('--summary-dir', type=str, 
                        help='TensorBoard summary directory')
    
    # Evaluation
    parser.add_argument('--test-only', action='store_true', default=False,
                        help='Only run evaluation, no training')
    
    # CLI config updates
    parser.add_argument('-u', '--update', nargs='+', 
                        help='Update yaml config (e.g., epoches=100 mean_teacher.ema_decay=0.999)')
    
    # Distributed training
    parser.add_argument('--print-method', type=str, default='builtin', 
                        help='Print method')
    parser.add_argument('--print-rank', type=int, default=0, 
                        help='Print rank id')
    parser.add_argument('--local-rank', type=int, 
                        help='Local rank id for distributed training')

    args = parser.parse_args()
    main(args)
