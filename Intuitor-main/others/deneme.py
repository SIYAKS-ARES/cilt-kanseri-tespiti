"""
KAGGLE NOTEBOOK: Baseline ViT Binary Classification
─────────────────────────────────────────────────────
ISIC Skin Cancer Detection - Binary (Benign vs Malignant)

DATASET: all-isic-data-20240629
GPU: T4
Estimated Time: ~30-45 dk (full training)

HEDEF:
- Quick baseline performans elde et
- Checkpoint sistemi test et
- Pipeline'ı doğrula
"""
# # 🩺 ISIC Skin Cancer Detection - ViT Baseline
# 
# **Goal**: Binary classification (Benign vs Malignant)  
# **Model**: Vision Transformer Small (ViT-S/16)  
# **Data**: 81,722 dermoscopic images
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
    INPUT_DIR = Path('/kaggle/input/all-isic-data-20240629/all-isic-data')
    WORK_DIR = Path('/kaggle/working')
else:
    INPUT_DIR = Path('../all-isic-data')
    WORK_DIR = Path('../outputs')

WORK_DIR.mkdir(exist_ok=True, parents=True)

print(f"📂 Input: {INPUT_DIR}")
print(f"📂 Working: {WORK_DIR}")

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔧 Device: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# ═══════════════════════════════════════════════════════════════
# 2. CONFIGURATION
# ═══════════════════════════════════════════════════════════════

class Config:
    # Data
    img_size = 224
    train_batch_size = 32
    val_batch_size = 64
    num_workers = 2
    
    # Model
    model_name = 'vit_small_patch16_224'  # ViT-Small
    pretrained = True
    num_classes = 2
    
    # Training
    epochs = 5  # Quick baseline için az epoch
    learning_rate = 1e-4
    weight_decay = 1e-4
    label_smoothing = 0.1
    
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

# ═══════════════════════════════════════════════════════════════
# 3. DATA PREPROCESSING (From preprocess_isic.py)
# ═══════════════════════════════════════════════════════════════

def preprocess_metadata():
    """Metadata preprocessing - binary labels oluştur"""
    
    print("\n" + "="*60)
    print("📊 METADATA PREPROCESSING")
    print("="*60)
    
    metadata_path = INPUT_DIR / 'metadata.csv'
    df = pd.read_csv(metadata_path)
    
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
    
    # Image paths
    df['image_path'] = df['isic_id'].apply(lambda x: str(INPUT_DIR / f"{x}.JPG"))
    
    # Verify some images exist
    sample_paths = df['image_path'].sample(min(5, len(df)))
    exists = [Path(p).exists() for p in sample_paths]
    print(f"\n✅ Image existence check: {sum(exists)}/{len(exists)} found")
    
    return df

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

# ═══════════════════════════════════════════════════════════════
# 5. DATASET CLASS
# ═══════════════════════════════════════════════════════════════

class ISICDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        img_path = row['image_path']
        try:
            image = Image.open(img_path).convert('RGB')
            image = np.array(image)
        except Exception as e:
            # Fallback: black image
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
    print(f"✅ Model created")
    return model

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


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    
    loss_meter = AverageMeter()
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{cfg.epochs} [TRAIN]")
    
    for images, targets in pbar:
        images = images.to(device)
        targets = targets.to(device)
        
        # Forward
        outputs = model(images)
        loss = criterion(outputs, targets)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update meter
        loss_meter.update(loss.item(), images.size(0))
        pbar.set_postfix({'loss': f'{loss_meter.avg:.4f}'})
    
    return loss_meter.avg


def validate(model, loader, criterion, device, epoch):
    model.eval()
    
    loss_meter = AverageMeter()
    all_preds = []
    all_targets = []
    all_probs = []
    
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{cfg.epochs} [VAL]")
    
    with torch.no_grad():
        for images, targets in pbar:
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            # Metrics
            probs = F.softmax(outputs, dim=1)[:, 1]  # Malignant probability
            preds = outputs.argmax(dim=1)
            
            loss_meter.update(loss.item(), images.size(0))
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            pbar.set_postfix({'loss': f'{loss_meter.avg:.4f}'})
    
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

# ═══════════════════════════════════════════════════════════════
# 8. CHECKPOINT MANAGEMENT
# ═══════════════════════════════════════════════════════════════

def save_checkpoint(model, optimizer, scheduler, epoch, metrics, filepath):
    """Save checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'metrics': metrics,
        'config': vars(cfg)
    }
    torch.save(checkpoint, filepath)
    print(f"💾 Checkpoint saved: {filepath}")


def load_checkpoint(model, optimizer, scheduler, filepath):
    """Load checkpoint"""
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    print(f"📂 Checkpoint loaded: {filepath}")
    return checkpoint['epoch'], checkpoint['metrics']

# ═══════════════════════════════════════════════════════════════
# 9. MAIN TRAINING
# ═══════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*60)
    print("🚀 BASELINE TRAINING START")
    print("="*60)
    
    # 1. Preprocess metadata
    df = preprocess_metadata()
    
    # 2. Create splits
    train_df, val_df, test_df, class_weights = create_splits(df)
    
    # 3. Datasets
    train_dataset = ISICDataset(train_df, transform=get_transforms(True))
    val_dataset = ISICDataset(val_df, transform=get_transforms(False))
    
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.train_batch_size, 
        shuffle=True, num_workers=cfg.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.val_batch_size, 
        shuffle=False, num_workers=cfg.num_workers, pin_memory=True
    )
    
    print(f"\n📦 Dataloaders ready:")
    print(f"   Train: {len(train_loader)} batches")
    print(f"   Val: {len(val_loader)} batches")
    
    # 4. Model
    model = create_model().to(device)
    
    # 5. Loss & Optimizer
    if cfg.use_class_weights:
        weight = torch.tensor(class_weights, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    
    # 6. Training loop
    best_f1 = 0.0
    history = []
    
    for epoch in range(cfg.epochs):
        print(f"\n{'='*60}")
        print(f"EPOCH {epoch+1}/{cfg.epochs}")
        print(f"{'='*60}")
        
        # Train
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        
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
            save_checkpoint(model, optimizer, scheduler, epoch, val_metrics, best_checkpoint)
            print(f"🏆 New best F1: {best_f1:.4f}")
        
        # Save regular checkpoint
        if cfg.save_checkpoint and (epoch + 1) % cfg.checkpoint_freq == 0:
            checkpoint_path = WORK_DIR / f'checkpoint_epoch_{epoch+1}.pth'
            save_checkpoint(model, optimizer, scheduler, epoch, val_metrics, checkpoint_path)
    
    # Save history
    history_df = pd.DataFrame(history)
    history_df.to_csv(WORK_DIR / 'training_history.csv', index=False)
    print(f"\n💾 Training history saved")
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print(f"🏆 Best Val F1: {best_f1:.4f}")
    print("="*60)
    
    return model, history

# ═══════════════════════════════════════════════════════════════
# 10. RUN
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    start_time = time.time()
    
    model, history = main()
    
    elapsed = time.time() - start_time
    print(f"\n⏱️  Total Time: {elapsed/60:.1f} minutes")
