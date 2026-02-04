# Mean Teacher Training for DEIMv2

This implementation extends DEIMv2 with Mean Teacher semi-supervised learning framework for domain adaptation from clear (source) to foggy (target) domain.

## Overview

The Mean Teacher framework consists of:

- **Student Model**: Trained with both supervised loss (source domain) and consistency loss (target domain)
- **Teacher Model**: Updated using Exponential Moving Average (EMA) of student weights
- **MixStyle**: Cross-domain style mixing for improved domain generalization

## Architecture

```
Source Domain (Clear)     Target Domain (Foggy)
        │                         │
        ▼                         ▼
   [Student]                 [Student] ────► [Teacher]
        │                         │              │
   Supervised               Consistency      (EMA Update)
      Loss                     Loss
        │                         │
        └─────────┬───────────────┘
                  │
            Total Loss
```

## Installation

Make sure you have all dependencies installed:

```bash
pip install -r requirements.txt
```

## Dataset Structure

```
datasets/
├── clear_cityscapes_COCO/
│   ├── leftImg8bit/
│   │   ├── train/
│   │   └── val/
│   └── annotations/
│       ├── instances_train.json
│       └── instances_val.json
└── foggy_zurich_COCO/
    ├── leftImg8bit/
    │   ├── train/
    │   └── val/
    └── annotations/
        ├── instances_train.json
        └── instances_val.json
```

## Training

### Basic Training

```bash
python train_mean_teacher.py \
    -c configs/mean_teacher/deimv2_dinov3_s_mean_teacher.yml \
    -t ckpts/deimv2_dinov3_s_coco_pretrained.pth
```

### Resume Training

```bash
python train_mean_teacher.py \
    -c configs/mean_teacher/deimv2_dinov3_s_mean_teacher.yml \
    -r outputs/deimv2_dinov3_s_mean_teacher/last.pth
```

### Distributed Training

```bash
torchrun --nproc_per_node=4 train_mean_teacher.py \
    -c configs/mean_teacher/deimv2_dinov3_s_mean_teacher.yml \
    -t ckpts/deimv2_dinov3_s_coco_pretrained.pth
```

### Evaluation Only

```bash
python train_mean_teacher.py \
    -c configs/mean_teacher/deimv2_dinov3_s_mean_teacher.yml \
    -r outputs/deimv2_dinov3_s_mean_teacher/best.pth \
    --test-only
```

## Configuration

Key parameters in `configs/mean_teacher/deimv2_dinov3_s_mean_teacher.yml`:

### Mean Teacher Parameters

```yaml
mean_teacher:
  ema_decay: 0.999 # EMA decay for teacher update
  rampup_epochs: 20 # Rampup length for consistency weight
  consistency_weight: 1.0 # Max consistency weight
  mixstyle_alpha: 0.3 # MixStyle alpha parameter
  use_mixstyle: True # Whether to use MixStyle
```

### Training Parameters

```yaml
epoches: 50
clip_max_norm: 0.1
batch_size: 4 # Per GPU batch size

# Optimizer
optimizer:
  type: AdamW
  lr: 0.0002
  weight_decay: 0.0001
```

## Training Process

1. **Supervised Training (Source Domain)**
   - Load clear images with ground truth labels
   - Apply standard detection loss (classification + bbox regression)

2. **Consistency Training (Target Domain)**
   - Load foggy images (labels not used)
   - Student processes foggy images
   - Teacher processes same images
   - Compute Smooth L1 loss between student and teacher predictions

3. **MixStyle**
   - Mix instance statistics between source and target domains
   - Improves domain generalization

4. **Teacher Update**
   - After each optimization step
   - `teacher = ema_decay * teacher + (1 - ema_decay) * student`

## Loss Functions

- **Supervised Loss**: Standard DEIMv2 detection loss (VFL + L1 + GIoU)
- **Consistency Loss**: Smooth L1 loss on:
  - Classification logits (after sigmoid)
  - Bounding box predictions

## Output

Checkpoints are saved to `outputs/deimv2_dinov3_s_mean_teacher/`:

- `last.pth`: Latest checkpoint
- `best.pth`: Best mAP on target domain
- `checkpoint{epoch}.pth`: Periodic checkpoints

## Tensorboard Logging

```bash
tensorboard --logdir outputs/deimv2_dinov3_s_mean_teacher/summary
```

Logged metrics:

- `Loss/total`: Combined loss
- `Loss/supervised`: Supervised loss on source domain
- `Loss/consistency`: Consistency loss on target domain
- `Loss/consistency_weight`: Current consistency weight (with rampup)
- `Test/coco_eval_bbox`: mAP on target domain validation set

## Tips

1. **Learning Rate**: Use lower LR for fine-tuning (0.0002 vs 0.0005)
2. **EMA Decay**: 0.999 works well; higher values (0.9999) for more stable teacher
3. **Consistency Rampup**: Gradually increase consistency weight to stabilize training
4. **Batch Size**: Keep source and target batch sizes equal for MixStyle
5. **MixStyle Alpha**: 0.3 provides good domain mixing without being too aggressive
