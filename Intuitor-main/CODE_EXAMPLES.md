# Kod Örnekleri - Cilt Kanseri Intuitor Projesi

Bu dokümanda, projenin temel bileşenlerine yönelik kod örnekleri bulunmaktadır.

## 1. Veri Pipeline

### Dataset Loader (ISIC)

```python
# data/skin_cancer_dataset.py

import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2

class ISICDataset(Dataset):
    """ISIC Skin Cancer Dataset"""
    
    def __init__(
        self, 
        data_dir: str, 
        metadata_file: str, 
        mode: str = 'train',
        transform=None,
        labeled: bool = False
    ):
        """
        Args:
            data_dir: Görüntülerin bulunduğu klasör
            metadata_file: CSV metadata dosyası
            mode: 'train', 'val', veya 'test'
            transform: Albumentations transform
            labeled: Etiketli veri mi?
        """
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.labeled = labeled
        self.transform = transform
        
        # Metadata yükle
        self.df = pd.read_csv(metadata_file)
        
        # Eğer labeled ise, label sütunu olmalı
        if self.labeled:
            assert 'target' in self.df.columns, "Labeled dataset needs 'target' column"
        
        # Fitzpatrick skin type varsa ekle
        self.has_fst = 'fitzpatrick' in self.df.columns
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Görüntü yükle
        img_path = self.data_dir / f"{row['isic_id']}.jpg"
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)
        
        # Transform uygula
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        # Output dict
        output = {
            'image': image,
            'image_id': row['isic_id']
        }
        
        # Eğer labeled ise label ekle
        if self.labeled:
            output['label'] = torch.tensor(row['target'], dtype=torch.long)
        
        # FST varsa ekle
        if self.has_fst:
            output['fst'] = row['fitzpatrick']
        
        return output


def get_ssl_transforms(image_size=224):
    """SSL (DINO) için augmentation"""
    
    # Global crop transform
    global_transform = A.Compose([
        A.RandomResizedCrop(image_size, image_size, scale=(0.4, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8),
        A.GaussianBlur(blur_limit=(3, 7), p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    # Local crop transform
    local_transform = A.Compose([
        A.RandomResizedCrop(96, 96, scale=(0.05, 0.4)),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8),
        A.GaussianBlur(blur_limit=(3, 7), p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    return global_transform, local_transform


def get_finetune_transforms(image_size=224):
    """Fine-tuning için augmentation"""
    
    train_transform = A.Compose([
        A.Resize(256, 256),
        A.RandomCrop(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=20, p=0.3),
        A.ColorJitter(brightness=0.2, contrast=0.2, p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    val_transform = A.Compose([
        A.Resize(256, 256),
        A.CenterCrop(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    return train_transform, val_transform
```

## 2. Model Definition

### Vision Transformer

```python
# models/vit.py

import torch
import torch.nn as nn
import timm

class VisionTransformer(nn.Module):
    """Vision Transformer for Skin Cancer Classification"""
    
    def __init__(
        self,
        model_name='vit_small_patch16_224',
        num_classes=2,
        pretrained=False,
        freeze_backbone=False
    ):
        super().__init__()
        
        # Load ViT from timm
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0  # Remove classification head
        )
        
        # Hidden dimension
        self.hidden_dim = self.backbone.embed_dim
        
        # Freeze backbone if needed
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Classification head
        self.classifier = nn.Linear(self.hidden_dim, num_classes)
    
    def extract_features(self, x):
        """Extract features from backbone"""
        return self.backbone(x)
    
    def forward(self, x):
        """Forward pass"""
        features = self.extract_features(x)
        logits = self.classifier(features)
        return logits
    
    def get_patch_embeddings(self, x):
        """
        Get patch-level embeddings (ViT-specific)
        Returns: [B, N_patches, hidden_dim]
        """
        # Patch embedding
        x = self.backbone.patch_embed(x)
        
        # Add cls token
        cls_tokens = self.backbone.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # Add positional encoding
        x = x + self.backbone.pos_embed
        
        # Pass through transformer blocks
        x = self.backbone.blocks(x)
        x = self.backbone.norm(x)
        
        # Return patch embeddings (without CLS token)
        return x[:, 1:, :]  # [B, N_patches, D]
    
    def get_attention_weights(self, x, layer_idx=-1):
        """
        Get attention weights from a specific layer
        Args:
            x: Input image [B, 3, H, W]
            layer_idx: Transformer layer index (-1 = last layer)
        Returns:
            Attention weights [B, num_heads, N_patches+1, N_patches+1]
        """
        # Patch embedding
        x = self.backbone.patch_embed(x)
        cls_tokens = self.backbone.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.backbone.pos_embed
        
        # Pass through blocks up to layer_idx
        target_layer = self.backbone.blocks[layer_idx]
        
        for i, block in enumerate(self.backbone.blocks):
            if i == layer_idx:
                # Get attention from this layer
                attn_output, attn_weights = block.attn(
                    block.norm1(x), 
                    return_attention=True
                )
                return attn_weights
            x = block(x)
        
        return None
```

## 3. Self-Certainty Metrikleri

### Self-Certainty Module

```python
# metrics/self_certainty.py

import torch
import torch.nn.functional as F
import numpy as np

class SelfCertaintyMetric:
    """Self-certainty computation for vision models"""
    
    def __init__(self, method='negative_entropy', **kwargs):
        """
        Args:
            method: 'negative_entropy', 'kl_divergence', 'mc_dropout', 'patch_consistency'
            kwargs: Method-specific parameters
        """
        self.method = method
        self.kwargs = kwargs
    
    def compute(self, model, images, logits=None):
        """
        Compute self-certainty scores
        Args:
            model: Neural network model
            images: Input images [B, C, H, W]
            logits: Pre-computed logits (optional) [B, num_classes]
        Returns:
            certainty_scores: [B]
        """
        if self.method == 'negative_entropy':
            return self._negative_entropy(logits)
        elif self.method == 'kl_divergence':
            return self._kl_divergence(logits)
        elif self.method == 'mc_dropout':
            return self._mc_dropout(model, images)
        elif self.method == 'patch_consistency':
            return self._patch_consistency(model, images)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _negative_entropy(self, logits):
        """
        Negative entropy of output distribution
        Lower entropy = higher certainty
        """
        probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)
        
        # Negatif çünkü düşük entropi = yüksek kesinlik
        certainty = -entropy
        
        # Normalize to [0, 1]
        certainty = (certainty - certainty.min()) / (certainty.max() - certainty.min() + 1e-10)
        
        return certainty
    
    def _kl_divergence(self, logits):
        """
        KL divergence from uniform distribution
        Higher KL = more peaked = higher certainty
        """
        probs = F.softmax(logits, dim=-1)
        num_classes = probs.shape[-1]
        uniform = torch.ones_like(probs) / num_classes
        
        # KL(probs || uniform)
        kl = torch.sum(probs * torch.log(probs / uniform + 1e-10), dim=-1)
        
        # Normalize
        certainty = (kl - kl.min()) / (kl.max() - kl.min() + 1e-10)
        
        return certainty
    
    def _mc_dropout(self, model, images):
        """
        Monte Carlo Dropout for epistemic uncertainty
        Lower variance = higher certainty
        """
        n_samples = self.kwargs.get('n_samples', 10)
        
        model.train()  # Enable dropout
        predictions = []
        
        with torch.no_grad():
            for _ in range(n_samples):
                logits = model(images)
                probs = F.softmax(logits, dim=-1)
                predictions.append(probs)
        
        predictions = torch.stack(predictions)  # [N_samples, B, num_classes]
        
        # Variance across samples
        variance = torch.var(predictions, dim=0).sum(dim=-1)  # [B]
        
        # Certainty = 1 / (1 + variance)
        certainty = 1 / (1 + variance)
        
        model.eval()  # Back to eval mode
        
        return certainty
    
    def _patch_consistency(self, model, images):
        """
        ViT-specific: Patch embedding consistency
        More consistent patches = higher certainty
        """
        # Get patch embeddings [B, N_patches, D]
        patch_embeds = model.get_patch_embeddings(images)
        
        # Get attention weights [B, num_heads, N_patches+1, N_patches+1]
        attn_weights = model.get_attention_weights(images, layer_idx=-1)
        
        # Focus on CLS token attention to patches
        # attn_weights[:, :, 0, 1:] → [B, num_heads, N_patches]
        cls_attn = attn_weights[:, :, 0, 1:].mean(dim=1)  # Average over heads → [B, N_patches]
        
        # Select top-k patches based on attention
        top_k = self.kwargs.get('top_k_patches', 10)
        topk_indices = torch.topk(cls_attn, k=top_k, dim=1).indices  # [B, top_k]
        
        # Get top-k patch embeddings
        batch_size = patch_embeds.shape[0]
        topk_patches = []
        for i in range(batch_size):
            selected = patch_embeds[i, topk_indices[i], :]  # [top_k, D]
            topk_patches.append(selected)
        topk_patches = torch.stack(topk_patches)  # [B, top_k, D]
        
        # Compute pairwise cosine similarity
        # Normalize embeddings
        topk_patches_norm = F.normalize(topk_patches, dim=-1)
        
        # Similarity matrix [B, top_k, top_k]
        similarity = torch.bmm(topk_patches_norm, topk_patches_norm.transpose(1, 2))
        
        # Average similarity (excluding diagonal)
        mask = ~torch.eye(top_k, dtype=torch.bool, device=similarity.device)
        avg_similarity = []
        for i in range(batch_size):
            sim_matrix = similarity[i]
            avg_sim = sim_matrix[mask].mean()
            avg_similarity.append(avg_sim)
        
        certainty = torch.tensor(avg_similarity, device=images.device)
        
        # Normalize to [0, 1]
        certainty = (certainty - certainty.min()) / (certainty.max() - certainty.min() + 1e-10)
        
        return certainty


# Example usage
if __name__ == "__main__":
    from models.vit import VisionTransformer
    
    model = VisionTransformer(num_classes=2)
    model.eval()
    
    images = torch.randn(8, 3, 224, 224)
    logits = model(images)
    
    # Test different metrics
    metrics = {
        'negative_entropy': SelfCertaintyMetric('negative_entropy'),
        'kl_divergence': SelfCertaintyMetric('kl_divergence'),
        'mc_dropout': SelfCertaintyMetric('mc_dropout', n_samples=10),
        'patch_consistency': SelfCertaintyMetric('patch_consistency', top_k_patches=10),
    }
    
    for name, metric in metrics.items():
        certainty = metric.compute(model, images, logits)
        print(f"{name}: {certainty}")
```

## 4. Intuitor Training Loop

### Intuitor Trainer

```python
# training/intuitor_trainer.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb

from metrics.self_certainty import SelfCertaintyMetric

class IntuitiorTrainer:
    """Intuitor-style self-training for skin cancer detection"""
    
    def __init__(
        self,
        model,
        labeled_loader,
        unlabeled_loader,
        val_loader,
        certainty_metric,
        config,
        device='cuda'
    ):
        self.model = model.to(device)
        self.labeled_loader = labeled_loader
        self.unlabeled_loader = unlabeled_loader
        self.val_loader = val_loader
        self.certainty_metric = certainty_metric
        self.config = config
        self.device = device
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['lr'],
            weight_decay=config['weight_decay']
        )
        
        # LR scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config['n_iterations'] * config['epochs_per_iteration']
        )
        
        # Momentum teacher
        if config.get('use_momentum_teacher', True):
            self.teacher = self._create_teacher()
        else:
            self.teacher = None
        
        # Loss
        self.criterion = nn.CrossEntropyLoss()
        
        # Wandb
        wandb.init(project=config['wandb_project'], config=config)
    
    def _create_teacher(self):
        """Create momentum teacher model"""
        import copy
        teacher = copy.deepcopy(self.model)
        for param in teacher.parameters():
            param.requires_grad = False
        return teacher
    
    def _update_teacher(self, momentum=0.996):
        """Update teacher with momentum"""
        if self.teacher is None:
            return
        
        for teacher_param, student_param in zip(
            self.teacher.parameters(),
            self.model.parameters()
        ):
            teacher_param.data = (
                momentum * teacher_param.data +
                (1 - momentum) * student_param.data
            )
    
    def generate_pseudo_labels(self):
        """Generate pseudo-labels for unlabeled data"""
        self.model.eval()
        use_teacher = self.teacher is not None
        active_model = self.teacher if use_teacher else self.model
        
        pseudo_data = []
        
        with torch.no_grad():
            for batch in tqdm(self.unlabeled_loader, desc="Generating pseudo-labels"):
                images = batch['image'].to(self.device)
                
                # Tahmin
                logits = active_model(images)
                probs = F.softmax(logits, dim=-1)
                
                # Pseudo-label (argmax)
                pseudo_labels = probs.argmax(dim=-1)
                
                # Self-certainty
                certainty_scores = self.certainty_metric.compute(
                    active_model, images, logits
                )
                
                # Store
                for i in range(len(images)):
                    pseudo_data.append({
                        'image_id': batch['image_id'][i],
                        'pseudo_label': pseudo_labels[i].item(),
                        'certainty': certainty_scores[i].item(),
                        'soft_probs': probs[i].cpu()
                    })
        
        return pseudo_data
    
    def filter_by_certainty(self, pseudo_data, percentile=70):
        """Filter pseudo-labels by certainty threshold"""
        certainties = [d['certainty'] for d in pseudo_data]
        threshold = np.percentile(certainties, percentile)
        
        filtered = [d for d in pseudo_data if d['certainty'] >= threshold]
        
        print(f"Filtered {len(filtered)}/{len(pseudo_data)} samples (threshold={threshold:.3f})")
        
        return filtered
    
    def train_iteration(self, iteration_idx, pseudo_data):
        """Train one iteration with labeled + pseudo-labeled data"""
        self.model.train()
        
        # Combine labeled and pseudo-labeled data
        # (Simplification: assume both use same DataLoader structure)
        
        for epoch in range(self.config['epochs_per_iteration']):
            total_loss = 0
            correct = 0
            total = 0
            
            # Train on labeled data
            for batch in tqdm(self.labeled_loader, desc=f"Iter {iteration_idx}, Epoch {epoch}"):
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Forward
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                
                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                
                total_loss += loss.item()
                preds = logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
            
            # Train on pseudo-labeled data
            lambda_pseudo = self.config.get('lambda_pseudo', 0.5)
            
            for batch in tqdm(self.unlabeled_loader, desc=f"Pseudo-label training"):
                images = batch['image'].to(self.device)
                
                # Get corresponding pseudo-labels
                image_ids = batch['image_id']
                pseudo_labels = []
                certainties = []
                for img_id in image_ids:
                    # Find in pseudo_data
                    matched = next((d for d in pseudo_data if d['image_id'] == img_id), None)
                    if matched:
                        pseudo_labels.append(matched['pseudo_label'])
                        certainties.append(matched['certainty'])
                
                if len(pseudo_labels) == 0:
                    continue
                
                pseudo_labels = torch.tensor(pseudo_labels, device=self.device)
                certainties = torch.tensor(certainties, device=self.device)
                
                # Forward
                logits = self.model(images[:len(pseudo_labels)])
                
                # Certainty-weighted loss
                losses = F.cross_entropy(logits, pseudo_labels, reduction='none')
                weighted_loss = (certainties * losses).mean()
                
                # Backward
                self.optimizer.zero_grad()
                (lambda_pseudo * weighted_loss).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
            
            # Update teacher
            self._update_teacher(momentum=self.config.get('teacher_momentum', 0.996))
            
            # Scheduler step
            self.scheduler.step()
            
            # Validation
            val_acc, val_loss = self.validate()
            
            # Log
            wandb.log({
                'iteration': iteration_idx,
                'epoch': epoch,
                'train_loss': total_loss / len(self.labeled_loader),
                'train_acc': correct / total,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'lr': self.scheduler.get_last_lr()[0]
            })
    
    def validate(self):
        """Validate on validation set"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                
                total_loss += loss.item()
                preds = logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        
        return correct / total, total_loss / len(self.val_loader)
    
    def train(self):
        """Full Intuitor training loop"""
        for iteration in range(self.config['n_iterations']):
            print(f"\n========== Iteration {iteration + 1}/{self.config['n_iterations']} ==========")
            
            # Generate pseudo-labels
            pseudo_data = self.generate_pseudo_labels()
            
            # Filter by certainty
            percentile = self.config.get('certainty_percentile', 70)
            filtered_pseudo = self.filter_by_certainty(pseudo_data, percentile)
            
            # Log certainty statistics
            certainties = [d['certainty'] for d in pseudo_data]
            wandb.log({
                'iteration': iteration,
                'certainty_mean': np.mean(certainties),
                'certainty_std': np.std(certainties),
                'pseudo_samples': len(filtered_pseudo)
            })
            
            # Train with filtered pseudo-labels
            self.train_iteration(iteration, filtered_pseudo)
            
            # Save checkpoint
            torch.save(self.model.state_dict(), f"outputs/intuitor_iter{iteration}.pth")
        
        wandb.finish()
```

## 5. Kalibrasyon

### Temperature Scaling

```python
# evaluation/calibration.py

import torch
import torch.nn as nn
import torch.optim as optim

class TemperatureScaling(nn.Module):
    """
    Temperature scaling for model calibration
    Reference: Guo et al. "On Calibration of Modern Neural Networks" (ICML 2017)
    """
    
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))
    
    def forward(self, logits):
        """Scale logits by temperature"""
        return logits / self.temperature
    
    def fit(self, model, val_loader, device='cuda'):
        """
        Optimize temperature on validation set
        Args:
            model: Trained model
            val_loader: Validation data loader
            device: Device
        """
        model.eval()
        
        # Collect all logits and labels
        all_logits = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device)
                labels = batch['label'].to(device)
                
                logits = model(images)
                all_logits.append(logits)
                all_labels.append(labels)
        
        all_logits = torch.cat(all_logits).to(device)
        all_labels = torch.cat(all_labels).to(device)
        
        # Optimize temperature
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.LBFGS([self.temperature], lr=0.01, max_iter=50)
        
        def eval():
            optimizer.zero_grad()
            scaled_logits = self.forward(all_logits)
            loss = criterion(scaled_logits, all_labels)
            loss.backward()
            return loss
        
        optimizer.step(eval)
        
        print(f"Optimal temperature: {self.temperature.item():.4f}")
        
        return self.temperature.item()


def compute_ece(predictions, labels, n_bins=10):
    """
    Compute Expected Calibration Error
    Args:
        predictions: [N, num_classes] probabilities
        labels: [N] ground truth labels
        n_bins: Number of bins
    Returns:
        ECE score (lower is better)
    """
    confidences, predicted_labels = predictions.max(dim=1)
    accuracies = (predicted_labels == labels).float()
    
    ece = 0.0
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    
    for i in range(n_bins):
        lower = bin_boundaries[i]
        upper = bin_boundaries[i + 1]
        
        # Samples in this bin
        in_bin = (confidences > lower) & (confidences <= upper)
        
        if in_bin.sum() > 0:
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            bin_weight = in_bin.float().mean()
            
            ece += bin_weight * (avg_confidence - avg_accuracy).abs()
    
    return ece.item()


# Example usage
if __name__ == "__main__":
    from models.vit import VisionTransformer
    from torch.utils.data import DataLoader
    
    model = VisionTransformer(num_classes=2)
    model.load_state_dict(torch.load("outputs/finetuned/best.pth"))
    model.eval()
    
    # Assume val_loader is defined
    val_loader = ...
    
    # Temperature scaling
    temp_scaler = TemperatureScaling()
    optimal_temp = temp_scaler.fit(model, val_loader)
    
    # Evaluate ECE before and after
    all_preds_before = []
    all_preds_after = []
    all_labels = []
    
    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].cuda()
            labels = batch['label'].cuda()
            
            logits = model(images)
            
            # Before temperature scaling
            probs_before = F.softmax(logits, dim=-1)
            all_preds_before.append(probs_before)
            
            # After temperature scaling
            scaled_logits = temp_scaler(logits)
            probs_after = F.softmax(scaled_logits, dim=-1)
            all_preds_after.append(probs_after)
            
            all_labels.append(labels)
    
    all_preds_before = torch.cat(all_preds_before)
    all_preds_after = torch.cat(all_preds_after)
    all_labels = torch.cat(all_labels)
    
    ece_before = compute_ece(all_preds_before, all_labels)
    ece_after = compute_ece(all_preds_after, all_labels)
    
    print(f"ECE before: {ece_before:.4f}")
    print(f"ECE after: {ece_after:.4f}")
    print(f"Improvement: {(ece_before - ece_after):.4f}")
```

---

Bu kod örnekleri projenin temel yapı taşlarını göstermektedir. Gerçek implementasyonda daha fazla detay ve optimizasyon gerekebilir.

