# Hiperparametreler ve Konfigürasyon Detayları

## SSL (DINO) Hiperparametreleri

### Model Architecture

```yaml
model:
  type: vision_transformer
  variant: vit_small_patch16_224
  params:
    image_size: 224
    patch_size: 16
    embed_dim: 384
    depth: 12
    num_heads: 6
    mlp_ratio: 4
    qkv_bias: true
    drop_rate: 0.0
    attn_drop_rate: 0.0
    drop_path_rate: 0.1
```

### DINO Training Config

```yaml
dino:
  # Teacher-Student
  teacher_temp: 0.04  # Başlangıç
  teacher_temp_warmup_epochs: 30
  teacher_temp_final: 0.07
  student_temp: 0.1
  
  # Momentum
  momentum_teacher: 0.996
  momentum_teacher_final: 1.0
  
  # Multi-crop
  global_crops_scale: [0.4, 1.0]
  local_crops_scale: [0.05, 0.4]
  n_global_crops: 2
  n_local_crops: 8
  
  # Centering
  center_momentum: 0.9
  
  # Optimizer
  optimizer:
    type: AdamW
    lr: 0.0005  # base_lr
    weight_decay: 0.04
    betas: [0.9, 0.999]
  
  # Learning rate schedule
  lr_schedule:
    type: cosine
    warmup_epochs: 10
    min_lr: 1e-6
  
  # Training
  batch_size: 64  # per GPU
  epochs: 300
  grad_clip: 3.0
  
  # Data
  num_workers: 10
  pin_memory: true
```

## Intuitor Döngüsü Hiperparametreleri

### Self-Certainty Metrics

```yaml
certainty_metrics:
  # Seçenekler: negative_entropy, kl_divergence, mc_dropout, patch_consistency
  method: mc_dropout
  
  mc_dropout:
    n_samples: 10
    dropout_rate: 0.1
  
  patch_consistency:
    attention_threshold: 0.5
    top_k_patches: 10
```

### Intuitor Training Loop

```yaml
intuitor:
  # Iterasyonlar
  n_iterations: 10
  epochs_per_iteration: 10
  
  # Data mix
  labeled_data_size: 1000  # Sabit küçük set
  unlabeled_data_ratio: 100  # unlabeled / labeled
  
  # Pseudo-labeling
  pseudo_label:
    certainty_threshold: 0.5  # Dinamik olarak ayarlanır
    certainty_percentile: 70  # En belirsiz %30'u filtrele
    use_soft_labels: true
    label_smoothing: 0.1
  
  # Weighted loss
  loss_weights:
    supervised: 1.0
    pseudo: 0.5  # Lambda
  
  # Momentum teacher
  teacher:
    use_momentum_teacher: true
    momentum: 0.996
    update_frequency: 1  # Her iteration
  
  # Optimizer
  optimizer:
    type: AdamW
    lr: 1e-5
    weight_decay: 0.01
  
  # LR schedule
  lr_schedule:
    type: cosine
    warmup_ratio: 0.1
  
  # Training
  batch_size: 32
  gradient_accumulation_steps: 2
  grad_clip: 1.0
  
  # Validation
  eval_frequency: 1  # Her epoch
  early_stopping_patience: 3
```

### Long-tail Strategies

```yaml
long_tail:
  # Class rebalancing
  use_class_weights: true
  class_weight_type: inverse_frequency  # [uniform, inverse_frequency, effective_samples]
  
  # Certainty-aware sampling
  certainty_sampling:
    enabled: true
    focus_low_certainty: true
    temperature: 2.0  # Softmax temperature for sampling
  
  # Progressive debiasing
  progressive:
    enabled: true
    start_epoch: 5  # Başlangıçta balanced, sonra tail-focused
    alpha_schedule: linear  # [linear, exponential]
```

## Fine-tuning Hiperparametreleri

### Linear Probing

```yaml
linear_probing:
  freeze_backbone: true
  classifier:
    type: linear
    hidden_dim: 384  # ViT-Small output dim
    num_classes: 2  # Binary: Benign / Melanoma
    dropout: 0.0
  
  optimizer:
    type: Adam
    lr: 1e-3
    weight_decay: 0.0
  
  training:
    epochs: 50
    batch_size: 128
    early_stopping_patience: 10
```

### Full Fine-tuning

```yaml
fine_tuning:
  # Unfreezing strategy
  strategy: gradual  # [full, gradual, last_n_layers]
  last_n_layers: 4  # Eğer last_n_layers seçilirse
  
  gradual_unfreezing:
    # Epoch 1-5: Sadece classifier
    # Epoch 6-10: Classifier + son 2 layer
    # Epoch 11+: Tüm model
    schedule:
      - {epochs: [1, 5], unfreeze: [classifier]}
      - {epochs: [6, 10], unfreeze: [classifier, encoder.layer.10, encoder.layer.11]}
      - {epochs: [11, 30], unfreeze: all}
  
  # Differential learning rates
  optimizer:
    type: AdamW
    lr_groups:
      encoder: 1e-6
      classifier: 1e-4
    weight_decay: 0.01
  
  # Training
  epochs: 30
  batch_size: 64
  gradient_accumulation_steps: 1
  grad_clip: 1.0
  
  # Regularization
  dropout: 0.1
  drop_path: 0.1
  
  # Data augmentation
  augmentation:
    use_augmentation: true
    mixup_alpha: 0.0  # Tıbbi görüntüde dikkatli!
    cutmix_alpha: 0.0
```

## Kalibrasyon Hiperparametreleri

### Temperature Scaling

```yaml
calibration:
  method: temperature_scaling
  
  temperature_scaling:
    optimizer:
      type: LBFGS
      lr: 0.01
      max_iter: 50
    
    # Val set üzerinde optimize
    validation_set_ratio: 0.2
```

### Ensemble (Opsiyonel)

```yaml
ensemble:
  use_ensemble: false
  n_models: 5
  aggregation: mean_confidence  # [mean_confidence, majority_vote, weighted]
```

## Fairness Hiperparametreleri

### FST Debiasing

```yaml
fairness:
  # Fitzpatrick Skin Type groups
  fst_groups: [I-II, III-IV, V-VI]
  
  # Group-balanced sampling
  balanced_sampling:
    enabled: true
    samples_per_group_ratio: [0.33, 0.33, 0.34]  # Dengeli
  
  # Certainty-guided FST focus
  certainty_guided:
    enabled: true
    monitor_group_certainty: true
    boost_low_certainty_group: true
    boost_factor: 2.0
  
  # Adversarial debiasing
  adversarial:
    enabled: false
    discriminator_lr: 1e-4
    adversarial_weight: 0.1
```

## Veri Augmentation

### SSL Augmentations

```yaml
augmentation_ssl:
  # Global crops (2x)
  global_crop:
    - type: RandomResizedCrop
      size: 224
      scale: [0.4, 1.0]
    - type: HorizontalFlip
      p: 0.5
    - type: VerticalFlip
      p: 0.5
    - type: ColorJitter
      brightness: 0.4
      contrast: 0.4
      saturation: 0.2
      hue: 0.1
      p: 0.8
    - type: GaussianBlur
      kernel_size: [3, 7]
      sigma: [0.1, 2.0]
      p: 0.5
    - type: Solarization
      threshold: 128
      p: 0.2
    - type: Normalize
      mean: [0.485, 0.456, 0.406]
      std: [0.229, 0.224, 0.225]
  
  # Local crops (8x)
  local_crop:
    - type: RandomResizedCrop
      size: 96
      scale: [0.05, 0.4]
    - type: HorizontalFlip
      p: 0.5
    - type: ColorJitter
      brightness: 0.4
      contrast: 0.4
      saturation: 0.2
      hue: 0.1
      p: 0.8
    - type: GaussianBlur
      kernel_size: [3, 7]
      sigma: [0.1, 2.0]
      p: 0.5
    - type: Normalize
      mean: [0.485, 0.456, 0.406]
      std: [0.229, 0.224, 0.225]
```

### Fine-tuning Augmentations

```yaml
augmentation_finetune:
  # Daha konservatif
  train:
    - type: Resize
      size: 256
    - type: RandomCrop
      size: 224
    - type: HorizontalFlip
      p: 0.5
    - type: Rotate
      degrees: 20
      p: 0.3
    - type: ColorJitter
      brightness: 0.2
      contrast: 0.2
      p: 0.5
    - type: Normalize
      mean: [0.485, 0.456, 0.406]
      std: [0.229, 0.224, 0.225]
  
  val:
    - type: Resize
      size: 256
    - type: CenterCrop
      size: 224
    - type: Normalize
      mean: [0.485, 0.456, 0.406]
      std: [0.229, 0.224, 0.225]
```

## Hardware & Distributed Training

### Single-Node (8x A100)

```yaml
distributed:
  backend: nccl
  world_size: 8
  
  # Data parallel
  strategy: DDP  # DistributedDataParallel
  
  # Mixed precision
  use_amp: true
  amp_dtype: bfloat16
  
  # Gradient accumulation
  gradient_accumulation_steps: 4
  effective_batch_size: 2048  # 8 GPU * 64 batch * 4 accum
```

### Multi-Node (4 nodes x 8 GPUs)

```yaml
distributed:
  backend: nccl
  num_nodes: 4
  gpus_per_node: 8
  world_size: 32
  
  # FSDP (Fully Sharded Data Parallel)
  strategy: FSDP
  fsdp_config:
    sharding_strategy: FULL_SHARD
    cpu_offload: false
    backward_prefetch: BACKWARD_PRE
    mixed_precision: true
  
  # Effective batch size
  batch_size_per_gpu: 32
  gradient_accumulation_steps: 2
  effective_batch_size: 2048  # 32 GPU * 32 batch * 2 accum
```

## Monitoring & Logging

### Wandb Config

```yaml
wandb:
  project: skin-cancer-intuitor
  entity: your-team
  
  # Log frequency
  log_interval: 10  # Her 10 step
  log_images: true
  log_images_interval: 100
  
  # Tracked metrics
  metrics:
    - loss/train
    - loss/val
    - accuracy/train
    - accuracy/val
    - certainty/mean
    - certainty/std
    - pseudo_label_accuracy
    - class_performance/benign_f1
    - class_performance/melanoma_f1
    - fairness/fst_I-II_accuracy
    - fairness/fst_III-IV_accuracy
    - fairness/fst_V-VI_accuracy
    - calibration/ece
```

## Hiperparametre Tuning

### Aşama I (SSL)

**Tuning Priority**:
1. 🔴 **Kritik**: Teacher temperature, batch size
2. 🟠 **Orta**: Learning rate, warmup epochs
3. 🟢 **Düşük**: Weight decay, dropout

**Önerilen Grid Search**:
```python
ssl_grid = {
    'teacher_temp': [0.04, 0.05, 0.07],
    'batch_size': [64, 128, 256],
    'lr': [3e-4, 5e-4, 7e-4],
}
```

### Aşama II (Intuitor)

**Tuning Priority**:
1. 🔴 **Kritik**: Certainty metric seçimi, threshold percentile
2. 🟠 **Orta**: Lambda (pseudo loss weight), teacher momentum
3. 🟢 **Düşük**: Learning rate, batch size

**Önerilen Grid Search**:
```python
intuitor_grid = {
    'certainty_metric': ['negative_entropy', 'mc_dropout'],
    'certainty_percentile': [60, 70, 80],
    'lambda_pseudo': [0.3, 0.5, 0.7],
}
```

### Aşama III (Fine-tuning)

**Tuning Priority**:
1. 🔴 **Kritik**: Learning rate (backbone vs head)
2. 🟠 **Orta**: Unfreezing strategy, epochs
3. 🟢 **Düşük**: Dropout, weight decay

**Önerilen Grid Search**:
```python
finetune_grid = {
    'lr_backbone': [1e-6, 5e-6, 1e-5],
    'lr_head': [1e-4, 5e-4, 1e-3],
    'strategy': ['gradual', 'last_4_layers'],
}
```

## Örnek Eğitim Komutları

### SSL Eğitimi

```bash
# Single-node 8xA100
python -m torch.distributed.launch \
    --nproc_per_node=8 \
    training/ssl_train.py \
    --config configs/ssl_config.yaml \
    --data-path data/isic_unlabeled \
    --output-dir outputs/ssl_vit_small \
    --batch-size 64 \
    --epochs 300 \
    --warmup-epochs 10 \
    --lr 0.0005 \
    --teacher-temp 0.04 \
    --wandb-project skin-cancer-ssl
```

### Intuitor Eğitimi

```bash
# VERL-based
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=intuitor \
    data.train_files=data/skin_cancer/unlabeled.parquet \
    data.val_files=data/skin_cancer/val.parquet \
    actor_rollout_ref.model.path=outputs/ssl_vit_small \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    trainer.total_epochs=100 \
    trainer.experiment_name=intuitor_iter1
```

### Fine-tuning

```bash
# Single-node
python training/finetune.py \
    --config configs/finetune_config.yaml \
    --pretrained-model outputs/intuitor_iter10/best.pth \
    --data-path data/isic_labeled \
    --output-dir outputs/finetuned \
    --epochs 30 \
    --lr-backbone 1e-6 \
    --lr-head 1e-4 \
    --batch-size 64 \
    --wandb-project skin-cancer-finetune
```

---

**Not**: Tüm hiperparametreler başlangıç önerileridir. Veri setinize, donanımınıza ve hedeflerinize göre ayarlayın!

