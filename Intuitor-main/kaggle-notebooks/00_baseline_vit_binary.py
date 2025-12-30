"""
KAGGLE NOTEBOOK: Baseline ViT Binary Classification
─────────────────────────────────────────────────────
ISIC Skin Cancer Detection - Binary (Benign vs Malignant)

Bu notebook Kaggle'da çalıştırılacak.

DATASET: all-isic-data-20240629
GPU: T4 veya P100 (Kaggle GPU)
Estimated Time: ~30-45 dk (full training)

HEDEF:
- Quick baseline performans elde et
- Checkpoint sistemi test et
- Pipeline'ı doğrula
"""

# %% [markdown]
# # 🩺 ISIC Skin Cancer Detection - ViT Baseline
# 
# **Goal**: Binary classification (Benign vs Malignant)  
# **Model**: Vision Transformer Small (ViT-S/16)  
# **Data**: 81,722 dermoscopic images

# %% [code]
# ═══════════════════════════════════════════════════════════════
# 1. SETUP & IMPORTS
# ═══════════════════════════════════════════════════════════════

import os
import sys
import time
import json
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

import timm
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix
)

from tqdm.auto import tqdm

warnings.filterwarnings('ignore')


# Kaggle environment check
IS_KAGGLE = os.path.exists('/kaggle')
print(f"🖥️  Environment: {'KAGGLE' if IS_KAGGLE else 'LOCAL'}")

if IS_KAGGLE:
    INPUT_DIR = Path('/kaggle/input/all-isic-data-20240629')
    WORK_DIR = Path('/kaggle/working')
else:
    INPUT_DIR = Path('../all-isic-data')
    WORK_DIR = Path('../outputs')

WORK_DIR.mkdir(exist_ok=True, parents=True)

print(f"📂 Input: {INPUT_DIR}")
print(f"📂 Working: {WORK_DIR}")

# Paths
IMAGES_DIR = INPUT_DIR / 'images'  # JPG images folder
METADATA_PATH = INPUT_DIR / 'metadata.csv'

print(f"\n📦 Data Files:")
print(f"   Images folder: {IMAGES_DIR.exists()}")
print(f"   Metadata: {METADATA_PATH.exists()}")

# Check sample images
if IMAGES_DIR.exists():
    sample_images = list(IMAGES_DIR.glob('*.jpg'))[:3]
    print(f"   Sample images found: {len(sample_images)}")
    for img in sample_images:
        print(f"      - {img.name}")

# Device Detection & GPU Setup
def setup_device():
    """Enhanced GPU detection and setup"""
    print("\n" + "="*60)
    print("🔧 DEVICE DETECTION & SETUP")
    print("="*60)
    
    # Check CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if cuda_available:
        # Get GPU info
        gpu_count = torch.cuda.device_count()
        current_gpu = torch.cuda.current_device()
        gpu_name = torch.cuda.get_device_name(current_gpu)
        gpu_memory = torch.cuda.get_device_properties(current_gpu).total_memory / 1024**3
        
        print(f"GPU Count: {gpu_count}")
        print(f"Current GPU: {current_gpu}")
        print(f"GPU Name: {gpu_name}")
        print(f"GPU Memory: {gpu_memory:.1f} GB")
        
        # Check if GPU is actually usable
        try:
            test_tensor = torch.randn(10, 10).cuda()
            test_result = test_tensor @ test_tensor.T
            print("✅ GPU Test: PASSED")
            device = torch.device('cuda')
        except Exception as e:
            print(f"❌ GPU Test: FAILED - {e}")
            print("🔄 Falling back to CPU")
            device = torch.device('cpu')
    else:
        print("❌ No CUDA GPU available")
        device = torch.device('cpu')
    
    print(f"\n🎯 Selected Device: {device}")
    
    # Set device for all operations
    if device.type == 'cuda':
        torch.cuda.set_device(current_gpu)
    
    return device

device = setup_device()


# %% [code]
# ═══════════════════════════════════════════════════════════════
# GPU DEBUG & TEST
# ═══════════════════════════════════════════════════════════════

def test_gpu_usage():
    """Test GPU usage with a simple operation"""
    print("\n" + "="*60)
    print("🧪 GPU USAGE TEST")
    print("="*60)
    
    if device.type == 'cuda':
        try:
            # Test 1: Simple tensor operations
            print("Test 1: Basic tensor operations...")
            a = torch.randn(1000, 1000).to(device)
            b = torch.randn(1000, 1000).to(device)
            c = torch.matmul(a, b)
            print("✅ Basic operations: PASSED")
            
            # Test 2: Memory allocation
            print("Test 2: Memory allocation...")
            memory_before = torch.cuda.memory_allocated() / 1024**3
            large_tensor = torch.randn(5000, 5000).to(device)
            memory_after = torch.cuda.memory_allocated() / 1024**3
            print(f"✅ Memory allocation: {memory_after - memory_before:.2f} GB allocated")
            
            # Test 3: Model forward pass
            print("Test 3: Model forward pass...")
            test_model = torch.nn.Linear(1000, 100).to(device)
            test_input = torch.randn(32, 1000).to(device)
            test_output = test_model(test_input)
            print(f"✅ Model forward: Output shape {test_output.shape}")
            
            # Cleanup
            del a, b, c, large_tensor, test_model, test_input, test_output
            torch.cuda.empty_cache()
            
            print("🎉 All GPU tests passed!")
            return True
            
        except Exception as e:
            print(f"❌ GPU test failed: {e}")
            return False
    else:
        print("ℹ️  CPU mode - no GPU tests needed")
        return True

# Run GPU test
gpu_test_passed = test_gpu_usage()


# %% [code]
# ═══════════════════════════════════════════════════════════════
# 2. CONFIGURATION
# ═══════════════════════════════════════════════════════════════

class Config:
    # Data
    img_size = 224
    train_batch_size = 64  # GPU için artırıldı
    val_batch_size = 128   # GPU için artırıldı
    num_workers = 2        # Kaggle'da 2 worker kullan
    
    # Model
    model_name = 'vit_small_patch16_224'  # ViT-Small
    pretrained = True
    num_classes = 2
    
    # Training
    epochs = 5  # Quick baseline için az epoch
    learning_rate = 1e-4
    weight_decay = 1e-4
    label_smoothing = 0.1
    
    # GPU Optimization
    use_mixed_precision = True  # GPU hızlandırma
    gradient_accumulation_steps = 1
    
    # Class weights (imbalanced data için)
    use_class_weights = True
    
    # Checkpoint
    save_checkpoint = True
    checkpoint_freq = 1  # Her epoch
    
    # Wandb (opsiyonel)
    use_wandb = False
    
    # Reproducibility
    seed = 42

cfg = Config()

# Set seeds
def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(cfg.seed)


# %% [code]
# ═══════════════════════════════════════════════════════════════
# 3. DATA PREPROCESSING (From preprocess_isic.py)
# ═══════════════════════════════════════════════════════════════

def preprocess_metadata():
    """Metadata preprocessing - binary labels oluştur"""
    
    print("\n" + "="*60)
    print("📊 METADATA PREPROCESSING")
    print("="*60)
    
    df = pd.read_csv(METADATA_PATH)
    
    print(f"✅ Loaded: {len(df):,} records")
    
    # Binary labels
    df['target'] = df['benign_malignant'].map({
        'benign': 0,
        'malignant': 1
    })
    
    # Remove indeterminate
    df = df[df['target'].notna()].copy()
    
    print(f"✅ After filtering: {len(df):,} records")
    print(f"   - Benign: {(df['target']==0).sum():,} ({(df['target']==0).sum()/len(df)*100:.1f}%)")
    print(f"   - Malignant: {(df['target']==1).sum():,} ({(df['target']==1).sum()/len(df)*100:.1f}%)")
    
    # Image paths (JPG)
    df['image_path'] = df['isic_id'].apply(lambda x: str(IMAGES_DIR / f"{x}.jpg"))
    
    # Verify some images exist
    sample_paths = df['image_path'].sample(min(5, len(df)))
    exists = [Path(p).exists() for p in sample_paths]
    print(f"\n✅ Image existence check: {sum(exists)}/{len(exists)} found")
    
    return df


# %% [code]
# ═══════════════════════════════════════════════════════════════
# 4. TRAIN/VAL/TEST SPLIT
# ═══════════════════════════════════════════════════════════════

from sklearn.model_selection import train_test_split

def create_splits(df, val_size=0.15, test_size=0.15, seed=42):
    """Stratified split"""
    
    print("\n" + "="*60)
    print("✂️  CREATING SPLITS")
    print("="*60)
    
    # Test split
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df['target'], random_state=seed
    )
    
    # Val split
    val_size_adj = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=val_size_adj, stratify=train_val['target'], random_state=seed
    )
    
    print(f"TRAIN: {len(train):,} samples")
    print(f"  - Benign: {(train['target']==0).sum():,}")
    print(f"  - Malignant: {(train['target']==1).sum():,}")
    
    print(f"\nVAL: {len(val):,} samples")
    print(f"  - Benign: {(val['target']==0).sum():,}")
    print(f"  - Malignant: {(val['target']==1).sum():,}")
    
    print(f"\nTEST: {len(test):,} samples")
    print(f"  - Benign: {(test['target']==0).sum():,}")
    print(f"  - Malignant: {(test['target']==1).sum():,}")
    
    # Calculate class weights
    class_counts = train['target'].value_counts().sort_index()
    total = len(train)
    weights = total / (len(class_counts) * class_counts)
    
    print(f"\n⚖️  Class Weights:")
    print(f"  - Benign (0): {weights[0]:.4f}")
    print(f"  - Malignant (1): {weights[1]:.4f}")
    
    return train, val, test, weights.values


# %% [code]
# ═══════════════════════════════════════════════════════════════
# 5. DATASET CLASS
# ═══════════════════════════════════════════════════════════════

class ISICDataset(Dataset):
    def __init__(self, df, transform=None):
        """
        Args:
            df: Metadata DataFrame (image_path ve target kolonları olmalı)
            transform: Albumentations transform
        """
        self.df = df.reset_index(drop=True)
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image from JPG
        img_path = row['image_path']
        try:
            image = Image.open(img_path).convert('RGB')
            image = np.array(image)
        except Exception as e:
            # Fallback: siyah görüntü
            print(f"⚠️  Error loading {img_path}: {e}")
            image = np.zeros((cfg.img_size, cfg.img_size, 3), dtype=np.uint8)
        
        # Transform
        if self.transform:
            image = self.transform(image=image)['image']
        
        # Label
        target = int(row['target'])
        
        return image, target


# Transforms
def get_transforms(is_train=True):
    if is_train:
        return A.Compose([
            A.Resize(cfg.img_size, cfg.img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=20, p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(cfg.img_size, cfg.img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])


# %% [code]
# ═══════════════════════════════════════════════════════════════
# 6. MODEL
# ═══════════════════════════════════════════════════════════════

def create_model():
    print(f"\n🏗️  Creating model: {cfg.model_name}")
    model = timm.create_model(
        cfg.model_name, 
        pretrained=cfg.pretrained,
        num_classes=cfg.num_classes
    )
    
    # Move model to device
    model = model.to(device)
    print(f"✅ Model created and moved to {device}")
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    # Test model on device
    try:
        test_input = torch.randn(1, 3, cfg.img_size, cfg.img_size).to(device)
        with torch.no_grad():
            test_output = model(test_input)
        print(f"✅ Model test on {device}: PASSED")
        print(f"   Output shape: {test_output.shape}")
    except Exception as e:
        print(f"❌ Model test on {device}: FAILED - {e}")
    
    return model


# %% [code]
# ═══════════════════════════════════════════════════════════════
# 7. TRAINING LOOP
# ═══════════════════════════════════════════════════════════════

class AverageMeter:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, scaler=None):
    model.train()
    
    loss_meter = AverageMeter()
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{cfg.epochs} [TRAIN]")
    
    # GPU memory info at start
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        initial_memory = torch.cuda.memory_allocated() / 1024**3
        print(f"   GPU Memory at start: {initial_memory:.2f} GB")
    
    for batch_idx, (images, targets) in enumerate(pbar):
        # Move to device
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        # Mixed precision forward
        if scaler:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, targets)
                loss = loss / cfg.gradient_accumulation_steps
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
        
        # Backward
        if scaler:
            scaler.scale(loss).backward()
            if (batch_idx + 1) % cfg.gradient_accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # Update meter
        loss_meter.update(loss.item() * cfg.gradient_accumulation_steps, images.size(0))
        
        # Progress bar update
        if device.type == 'cuda' and batch_idx % 50 == 0:
            current_memory = torch.cuda.memory_allocated() / 1024**3
            max_memory = torch.cuda.max_memory_allocated() / 1024**3
            pbar.set_postfix({
                'loss': f'{loss_meter.avg:.4f}',
                'gpu_mem': f'{current_memory:.1f}GB',
                'max_mem': f'{max_memory:.1f}GB'
            })
        else:
            pbar.set_postfix({'loss': f'{loss_meter.avg:.4f}'})
    
    # Final GPU memory info
    if device.type == 'cuda':
        final_memory = torch.cuda.memory_allocated() / 1024**3
        max_memory = torch.cuda.max_memory_allocated() / 1024**3
        print(f"   GPU Memory - Final: {final_memory:.2f} GB, Max: {max_memory:.2f} GB")
        torch.cuda.empty_cache()
    
    return loss_meter.avg


def validate(model, loader, criterion, device, epoch):
    model.eval()
    
    loss_meter = AverageMeter()
    all_preds = []
    all_targets = []
    all_probs = []
    
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{cfg.epochs} [VAL]")
    
    # GPU memory info at start
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        initial_memory = torch.cuda.memory_allocated() / 1024**3
        print(f"   GPU Memory at validation start: {initial_memory:.2f} GB")
    
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(pbar):
            # Move to device
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            # Metrics
            probs = F.softmax(outputs, dim=1)[:, 1]  # Malignant probability
            preds = outputs.argmax(dim=1)
            
            loss_meter.update(loss.item(), images.size(0))
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            # GPU memory monitoring (every 50 batches)
            if device.type == 'cuda' and batch_idx % 50 == 0:
                current_memory = torch.cuda.memory_allocated() / 1024**3
                pbar.set_postfix({
                    'loss': f'{loss_meter.avg:.4f}',
                    'gpu_mem': f'{current_memory:.1f}GB'
                })
            else:
                pbar.set_postfix({'loss': f'{loss_meter.avg:.4f}'})
    
    # Final GPU memory info
    if device.type == 'cuda':
        final_memory = torch.cuda.memory_allocated() / 1024**3
        print(f"   GPU Memory - Validation final: {final_memory:.2f} GB")
        torch.cuda.empty_cache()
    
    # Calculate metrics
    acc = accuracy_score(all_targets, all_preds)
    precision = precision_score(all_targets, all_preds, zero_division=0)
    recall = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    auc = roc_auc_score(all_targets, all_probs)
    
    return {
        'loss': loss_meter.avg,
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc
    }


# %% [code]
# ═══════════════════════════════════════════════════════════════
# 8. CHECKPOINT MANAGEMENT (KAGGLE-OPTIMIZED)
# ═══════════════════════════════════════════════════════════════

def save_checkpoint(model, optimizer, scheduler, epoch, metrics, filepath, is_best=False):
    """Save checkpoint with comprehensive state"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'metrics': metrics,
        'config': vars(cfg),
        'timestamp': datetime.now().isoformat(),
        'is_best': is_best
    }
    torch.save(checkpoint, filepath)
    print(f"💾 Checkpoint saved: {filepath}")
    
    # Kaggle'da kalıcı backup için
    if IS_KAGGLE:
        backup_path = WORK_DIR / f"backup_{filepath.name}"
        torch.save(checkpoint, backup_path)
        print(f"📦 Backup saved: {backup_path}")


def load_checkpoint(model, optimizer, scheduler, filepath):
    """Load checkpoint with error handling"""
    try:
        checkpoint = torch.load(filepath, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and checkpoint['scheduler_state_dict']:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        print(f"📂 Checkpoint loaded: {filepath}")
        print(f"   Epoch: {checkpoint['epoch']}")
        print(f"   Timestamp: {checkpoint.get('timestamp', 'Unknown')}")
        return checkpoint['epoch'], checkpoint['metrics']
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        return 0, {}


def find_latest_checkpoint(checkpoint_dir):
    """Find the latest checkpoint file"""
    if not checkpoint_dir.exists():
        return None
    
    # Look for checkpoint files
    checkpoint_files = list(checkpoint_dir.glob('checkpoint_epoch_*.pth'))
    if not checkpoint_files:
        return None
    
    # Sort by epoch number
    checkpoint_files.sort(key=lambda x: int(x.stem.split('_')[-1]))
    return checkpoint_files[-1]


def auto_resume_training():
    """Auto-detect and resume from latest checkpoint"""
    print("\n" + "="*60)
    print("🔍 CHECKING FOR EXISTING CHECKPOINTS")
    print("="*60)
    
    # Check for best model first
    best_model_path = WORK_DIR / 'best_model.pth'
    if best_model_path.exists():
        print(f"🏆 Found best model: {best_model_path}")
        return best_model_path, "best"
    
    # Check for latest checkpoint
    latest_checkpoint = find_latest_checkpoint(WORK_DIR)
    if latest_checkpoint:
        print(f"📂 Found latest checkpoint: {latest_checkpoint}")
        return latest_checkpoint, "latest"
    
    print("🆕 No existing checkpoints found - starting fresh")
    return None, None


def kaggle_checkpoint_management():
    """Kaggle-specific checkpoint management and backup"""
    print("\n" + "="*60)
    print("📦 KAGGLE CHECKPOINT MANAGEMENT")
    print("="*60)
    
    if not IS_KAGGLE:
        print("ℹ️  Not in Kaggle environment - using local paths")
        return
    
    # Create checkpoint directory
    checkpoint_dir = WORK_DIR / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    
    # List existing checkpoints
    existing_checkpoints = list(WORK_DIR.glob('*.pth'))
    if existing_checkpoints:
        print(f"📂 Found {len(existing_checkpoints)} checkpoint files:")
        for cp in existing_checkpoints:
            size_mb = cp.stat().st_size / (1024 * 1024)
            print(f"   - {cp.name} ({size_mb:.1f} MB)")
    else:
        print("📂 No existing checkpoints found")
    
    # Check available disk space
    import shutil
    total, used, free = shutil.disk_usage(WORK_DIR)
    free_gb = free / (1024**3)
    print(f"💾 Available disk space: {free_gb:.1f} GB")
    
    if free_gb < 1.0:
        print("⚠️  WARNING: Low disk space! Consider cleaning old checkpoints")
    
    return checkpoint_dir


def cleanup_old_checkpoints(keep_last=3):
    """Clean up old checkpoints to save space"""
    if not IS_KAGGLE:
        return
    
    print(f"\n🧹 Cleaning up old checkpoints (keeping last {keep_last})")
    
    # Find all checkpoint files
    checkpoint_files = list(WORK_DIR.glob('checkpoint_epoch_*.pth'))
    if len(checkpoint_files) <= keep_last:
        print("✅ No cleanup needed")
        return
    
    # Sort by epoch number
    checkpoint_files.sort(key=lambda x: int(x.stem.split('_')[-1]))
    
    # Remove old ones
    files_to_remove = checkpoint_files[:-keep_last]
    for file_path in files_to_remove:
        try:
            file_path.unlink()
            print(f"🗑️  Removed: {file_path.name}")
        except Exception as e:
            print(f"❌ Error removing {file_path.name}: {e}")
    
    print(f"✅ Cleanup complete - kept {keep_last} most recent checkpoints")


# %% [code]
# ═══════════════════════════════════════════════════════════════
# 9. MAIN TRAINING
# ═══════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*60)
    print("🚀 BASELINE TRAINING START")
    print("="*60)
    
    # 1. Kaggle checkpoint management
    kaggle_checkpoint_management()
    
    # 2. Check for existing checkpoints (AUTO-RESUME)
    checkpoint_path, checkpoint_type = auto_resume_training()
    
    # 3. Preprocess metadata
    df = preprocess_metadata()
    
    # 4. Create splits
    train_df, val_df, test_df, class_weights = create_splits(df)
    
    # 5. Datasets (JPG images)
    train_dataset = ISICDataset(train_df, transform=get_transforms(True))
    val_dataset = ISICDataset(val_df, transform=get_transforms(False))
    
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.train_batch_size, 
        shuffle=True, num_workers=cfg.num_workers, 
        pin_memory=True, persistent_workers=True if cfg.num_workers > 0 else False,
        prefetch_factor=2 if cfg.num_workers > 0 else None
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.val_batch_size, 
        shuffle=False, num_workers=cfg.num_workers, 
        pin_memory=True, persistent_workers=True if cfg.num_workers > 0 else False,
        prefetch_factor=2 if cfg.num_workers > 0 else None
    )
    
    print(f"\n📦 Dataloaders ready:")
    print(f"   Train: {len(train_loader)} batches")
    print(f"   Val: {len(val_loader)} batches")
    
    # 6. Model
    model = create_model()  # Already moved to device in create_model()
    
    # 7. Loss & Optimizer
    if cfg.use_class_weights:
        weight = torch.tensor(class_weights, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    
    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if cfg.use_mixed_precision and device.type == 'cuda' else None
    if scaler:
        print("🚀 Mixed Precision Training: ENABLED")
    else:
        print("ℹ️  Mixed Precision Training: DISABLED")
    
    # 8. Resume from checkpoint if exists
    start_epoch = 0
    best_f1 = 0.0
    history = []
    
    if checkpoint_path and checkpoint_path.exists():
        print(f"\n🔄 RESUMING FROM CHECKPOINT: {checkpoint_type}")
        start_epoch, checkpoint_metrics = load_checkpoint(model, optimizer, scheduler, checkpoint_path)
        
        if checkpoint_metrics:
            best_f1 = checkpoint_metrics.get('f1', 0.0)
            print(f"   Resuming from epoch: {start_epoch + 1}")
            print(f"   Previous best F1: {best_f1:.4f}")
        
        # Load existing history if available
        history_path = WORK_DIR / 'training_history.csv'
        if history_path.exists():
            history_df = pd.read_csv(history_path)
            history = history_df.to_dict('records')
            print(f"   Loaded {len(history)} previous epochs")
    
    # 9. Training loop (resume from start_epoch)
    for epoch in range(start_epoch, cfg.epochs):
        print(f"\n{'='*60}")
        print(f"EPOCH {epoch+1}/{cfg.epochs}")
        print(f"{'='*60}")
        
        # Train
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, scaler)
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device, epoch)
        
        # Scheduler
        scheduler.step()
        
        # Log
        print(f"\n📊 Epoch {epoch+1} Results:")
        print(f"   Train Loss: {train_loss:.4f}")
        print(f"   Val Loss: {val_metrics['loss']:.4f}")
        print(f"   Val Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"   Val Precision: {val_metrics['precision']:.4f}")
        print(f"   Val Recall: {val_metrics['recall']:.4f}")
        print(f"   Val F1: {val_metrics['f1']:.4f}")
        print(f"   Val AUC: {val_metrics['auc']:.4f}")
        
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            **val_metrics
        })
        
        # Save best model
        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            best_checkpoint = WORK_DIR / 'best_model.pth'
            save_checkpoint(model, optimizer, scheduler, epoch, val_metrics, best_checkpoint, is_best=True)
            print(f"🏆 New best F1: {best_f1:.4f}")
        
        # Save regular checkpoint
        if cfg.save_checkpoint and (epoch + 1) % cfg.checkpoint_freq == 0:
            checkpoint_path = WORK_DIR / f'checkpoint_epoch_{epoch+1}.pth'
            save_checkpoint(model, optimizer, scheduler, epoch, val_metrics, checkpoint_path)
            
            # Cleanup old checkpoints to save space
            if IS_KAGGLE and (epoch + 1) % 3 == 0:  # Every 3 epochs
                cleanup_old_checkpoints(keep_last=2)
        
        # Save history after each epoch (in case of interruption)
        history_df = pd.DataFrame(history)
        history_df.to_csv(WORK_DIR / 'training_history.csv', index=False)
    
    # Final save
    history_df = pd.DataFrame(history)
    history_df.to_csv(WORK_DIR / 'training_history.csv', index=False)
    print(f"\n💾 Training history saved")
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print(f"🏆 Best Val F1: {best_f1:.4f}")
    print("="*60)
    
    return model, history


# %% [code]
# ═══════════════════════════════════════════════════════════════
# 10. KAGGLE CHECKPOINT KULLANIM KILAVUZU
# ═══════════════════════════════════════════════════════════════

"""
🔄 KAGGLE'DA CHECKPOINT İLE DEVAM ETME KILAVUZU
═══════════════════════════════════════════════════════════════

1. İLK ÇALIŞTIRMA:
   - Notebook'u çalıştır
   - Model eğitimi başlar
   - Her epoch'ta checkpoint kaydedilir

2. SESSION DURDUĞUNDA:
   - Notebook'u yeniden başlat
   - Kod otomatik olarak son checkpoint'i bulur
   - Kaldığın epoch'tan devam eder

3. CHECKPOINT DOSYALARI:
   - best_model.pth: En iyi performanslı model
   - checkpoint_epoch_X.pth: Her epoch'taki model
   - training_history.csv: Eğitim geçmişi

4. MANUEL RESUME:
   - Belirli bir checkpoint'ten başlamak istersen:
   - WORK_DIR / 'checkpoint_epoch_X.pth' dosyasını kullan

5. KAGGLE TİPLERİ:
   - T4 GPU: ~30-45 dk (5 epoch)
   - P100 GPU: ~20-30 dk (5 epoch)
   - TPU: ~15-25 dk (5 epoch)

6. ÖNEMLİ NOTLAR:
   - Checkpoint'ler /kaggle/working/ altına kaydedilir
   - Session kapanınca kaybolur (Save & Commit yap!)
   - Disk alanı sınırlı - eski checkpoint'ler otomatik temizlenir
"""

# %% [code]
# ═══════════════════════════════════════════════════════════════
# 11. RUN
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    start_time = time.time()
    
    model, history = main()
    
    elapsed = time.time() - start_time
    print(f"\n⏱️  Total Time: {elapsed/60:.1f} minutes")
    
    # Final checkpoint info
    if IS_KAGGLE:
        print(f"\n📦 Final Checkpoints:")
        checkpoints = list(WORK_DIR.glob('*.pth'))
        for cp in checkpoints:
            size_mb = cp.stat().st_size / (1024 * 1024)
            print(f"   - {cp.name} ({size_mb:.1f} MB)")
        
        print(f"\n💡 TIP: Save & Commit Notebook to preserve checkpoints!")

