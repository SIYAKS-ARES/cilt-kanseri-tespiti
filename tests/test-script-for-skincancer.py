# %%
"""
MELANOMA BINARY CLASSIFICATION - TEST SCRIPT
Kaggle Single-Cell Inference & Evaluation
Model: ResNet50 (benign vs melanoma)
"""

import os
import gc
import cv2
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from tqdm.auto import tqdm

from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score,
    precision_recall_curve,
    accuracy_score,
    f1_score,
    recall_score,
    precision_score
)

warnings.filterwarnings('ignore')

# %%
# ============================================================================
# 1. KONFIGÜRASYON
# ============================================================================
print("="*80)
print("MELANOMA MODEL TEST - CONFIGURATION")
print("="*80)

# Model path
MODEL_PATH = '/kaggle/input/fold.v.01/pytorch/default/1/best_model_fold_1.pth'

# Data paths
DATA_DIR = '/kaggle/input/all-isic-data-20240629'
METADATA_CSV = os.path.join(DATA_DIR, 'metadata.csv')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')

# Test config
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"✓ Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    print(f"✓ Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print(f"✓ Image Size: {IMG_SIZE}x{IMG_SIZE}")
print(f"✓ Batch Size: {BATCH_SIZE}")
print("="*80 + "\n")

# %%
# ============================================================================
# 2. VERİ HAZIRLIĞI
# ============================================================================
print("="*80)
print("LOADING & PREPARING DATA")
print("="*80)

# Metadata yükle
print(f"Loading metadata from: {METADATA_CSV}")
df = pd.read_csv(METADATA_CSV)
print(f"✓ Total records: {len(df):,}")

# Sadece benign ve melanoma olanları filtrele
print("\nFiltering benign and melanoma cases...")
melanoma_keywords = ['melanoma', 'malignant melanoma']

if 'diagnosis' in df.columns:
    # Diagnosis kolonundan filtrele
    df['label'] = df['diagnosis'].str.lower().apply(
        lambda x: 1 if any(kw in str(x).lower() for kw in melanoma_keywords) else 0
    )
    # Sadece benign (nevus vb) ve melanoma olanları al
    benign_diagnoses = ['nevus', 'seborrheic keratosis', 'pigmented benign keratosis', 
                       'solar lentigo', 'dermatofibroma', 'vascular lesion', 
                       'lichenoid keratosis', 'acrochordon', 'lentigo nos']
    
    df_filtered = df[
        (df['diagnosis'].str.lower().isin(benign_diagnoses)) | 
        (df['label'] == 1)
    ].copy()
    
elif 'benign_malignant' in df.columns:
    # Benign/Malignant kolonundan filtrele
    df_filtered = df[df['benign_malignant'].isin(['benign', 'malignant'])].copy()
    df_filtered['label'] = (df_filtered['benign_malignant'] == 'malignant').astype(int)
else:
    raise ValueError("❌ No diagnosis or benign_malignant column found!")

# Image path oluştur
if 'isic_id' in df_filtered.columns:
    df_filtered['image_path'] = df_filtered['isic_id'].apply(
        lambda x: os.path.join(IMAGES_DIR, f'{x}.jpg')
    )
elif 'image_name' in df_filtered.columns:
    df_filtered['image_path'] = df_filtered['image_name'].apply(
        lambda x: os.path.join(IMAGES_DIR, f'{x}.jpg')
    )
else:
    raise ValueError("❌ No image ID column found!")

# Sadece var olan dosyaları al
print("Checking image file existence...")
df_filtered['exists'] = df_filtered['image_path'].apply(os.path.exists)
df_test = df_filtered[df_filtered['exists']].copy()
df_test = df_test.reset_index(drop=True)

print(f"\n✓ Test Dataset Ready:")
print(f"  Total: {len(df_test):,} images")
print(f"  Benign: {(df_test['label']==0).sum():,} ({(df_test['label']==0).mean()*100:.1f}%)")
print(f"  Melanoma: {(df_test['label']==1).sum():,} ({(df_test['label']==1).mean()*100:.1f}%)")
print("="*80 + "\n")


# %%
# ============================================================================
# 3. DATASET & DATALOADER
# ============================================================================
print("="*80)
print("CREATING DATASET & DATALOADER")
print("="*80)

class MelanomaTestDataset(Dataset):
    def __init__(self, df, transform=None, img_size=224):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.img_size = img_size
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        img_path = self.df.loc[idx, 'image_path']
        label = self.df.loc[idx, 'label']
        
        # Read & resize image
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        
        if self.transform:
            img = self.transform(img)
        
        return img, label, idx

# Transform (ImageNet normalization)
test_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Dataset & DataLoader
test_dataset = MelanomaTestDataset(df_test, transform=test_transform, img_size=IMG_SIZE)
test_loader = DataLoader(
    test_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=False,
    num_workers=NUM_WORKERS, 
    pin_memory=True if torch.cuda.is_available() else False
)

print(f"✓ Dataset size: {len(test_dataset):,}")
print(f"✓ Batches: {len(test_loader)}")
print(f"✓ Transform: ImageNet normalization")
print("="*80 + "\n")


# %%
# ============================================================================
# 4. MODEL YÜKLEME
# ============================================================================
print("="*80)
print("LOADING MODEL")
print("="*80)

print(f"Model path: {MODEL_PATH}")

# Model architecture
model = models.resnet50(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 2)

# Load checkpoint
if os.path.exists(MODEL_PATH):
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Loaded from checkpoint")
        if 'epoch' in checkpoint:
            print(f"  Epoch: {checkpoint['epoch']+1}")
        if 'val_acc' in checkpoint:
            print(f"  Validation Acc: {checkpoint['val_acc']:.2f}%")
        if 'val_auc' in checkpoint:
            print(f"  Validation AUC: {checkpoint['val_auc']:.4f}")
    else:
        model.load_state_dict(checkpoint)
        print(f"✓ Loaded state dict directly")
else:
    raise FileNotFoundError(f"❌ Model not found: {MODEL_PATH}")

model = model.to(DEVICE)
model.eval()

print(f"✓ Model on: {next(model.parameters()).device}")
print(f"✓ Parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"✓ Mode: eval()")
print("="*80 + "\n")


# %%
# ============================================================================
# 5. INFERENCE
# ============================================================================
print("="*80)
print("RUNNING INFERENCE")
print("="*80)

all_preds = []
all_labels = []
all_probs = []
all_indices = []

with torch.no_grad():
    pbar = tqdm(test_loader, desc='Testing', ncols=100, colour='cyan')
    for inputs, labels, indices in pbar:
        inputs = inputs.to(DEVICE, non_blocking=True)
        
        # Forward pass
        with torch.cuda.amp.autocast():
            outputs = model(inputs)
        
        # Get predictions & probabilities
        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
        
        # Store results
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())  # Melanoma probability
        all_indices.extend(indices.numpy())

# Convert to arrays
all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)
all_indices = np.array(all_indices)

print(f"\n✓ Inference complete: {len(all_preds):,} predictions")
print("="*80 + "\n")


# %%
# ============================================================================
# 6. METRICS CALCULATION
# ============================================================================
print("="*80)
print("CALCULATING METRICS")
print("="*80)

# Basic metrics
accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds)
recall = recall_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)

# AUC
try:
    auc = roc_auc_score(all_labels, all_probs)
except:
    auc = 0.0

# Confusion matrix
cm = confusion_matrix(all_labels, all_preds)
tn, fp, fn, tp = cm.ravel()

# Specificity & Sensitivity
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0

# Print metrics
print(f"\n📊 OVERALL METRICS:")
print(f"{'='*80}")
print(f"Accuracy:    {accuracy*100:.2f}%")
print(f"Precision:   {precision*100:.2f}%")
print(f"Recall:      {recall*100:.2f}%")
print(f"F1-Score:    {f1*100:.2f}%")
print(f"AUC:         {auc:.4f}")
print(f"Sensitivity: {sensitivity*100:.2f}% (Melanoma detection rate)")
print(f"Specificity: {specificity*100:.2f}% (Benign detection rate)")
print(f"{'='*80}\n")

print(f"📊 CONFUSION MATRIX:")
print(f"{'='*80}")
print(f"                Predicted")
print(f"              Benign  Melanoma")
print(f"Actual Benign   {tn:6d}  {fp:6d}")
print(f"     Melanoma   {fn:6d}  {tp:6d}")
print(f"{'='*80}\n")

# Classification report
print(f"📊 DETAILED CLASSIFICATION REPORT:")
print(f"{'='*80}")
report = classification_report(
    all_labels, 
    all_preds, 
    target_names=['Benign', 'Melanoma'],
    digits=4
)
print(report)
print(f"{'='*80}\n")


# %%
# ============================================================================
# 7. SAVE RESULTS
# ============================================================================
print("="*80)
print("SAVING RESULTS")
print("="*80)

output_dir = '/kaggle/working/'
os.makedirs(output_dir, exist_ok=True)

# 1. Predictions CSV
predictions_df = df_test.iloc[all_indices].copy()
predictions_df['predicted_label'] = all_preds
predictions_df['predicted_class'] = predictions_df['predicted_label'].map({0: 'benign', 1: 'melanoma'})
predictions_df['true_label'] = all_labels
predictions_df['true_class'] = predictions_df['true_label'].map({0: 'benign', 1: 'melanoma'})
predictions_df['melanoma_probability'] = all_probs
predictions_df['benign_probability'] = 1 - all_probs
predictions_df['correct'] = (predictions_df['predicted_label'] == predictions_df['true_label'])

# Select important columns
output_cols = ['isic_id', 'true_class', 'predicted_class', 'melanoma_probability', 
               'benign_probability', 'correct']
if 'isic_id' not in predictions_df.columns and 'image_name' in predictions_df.columns:
    predictions_df['isic_id'] = predictions_df['image_name']

predictions_file = os.path.join(output_dir, 'test_predictions.csv')
predictions_df[output_cols].to_csv(predictions_file, index=False)
print(f"✓ Predictions saved: {predictions_file}")

# 2. Metrics CSV
metrics_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC', 'Sensitivity', 'Specificity'],
    'Value': [accuracy, precision, recall, f1, auc, sensitivity, specificity],
    'Percentage': [f"{accuracy*100:.2f}%", f"{precision*100:.2f}%", f"{recall*100:.2f}%", 
                   f"{f1*100:.2f}%", f"{auc*100:.2f}%", f"{sensitivity*100:.2f}%", f"{specificity*100:.2f}%"]
})
metrics_file = os.path.join(output_dir, 'test_metrics.csv')
metrics_df.to_csv(metrics_file, index=False)
print(f"✓ Metrics saved: {metrics_file}")

# 3. Confusion Matrix CSV
cm_df = pd.DataFrame(cm, 
                     columns=['Predicted_Benign', 'Predicted_Melanoma'],
                     index=['True_Benign', 'True_Melanoma'])
cm_file = os.path.join(output_dir, 'confusion_matrix.csv')
cm_df.to_csv(cm_file)
print(f"✓ Confusion matrix saved: {cm_file}")

# 4. Summary report
summary_file = os.path.join(output_dir, 'test_summary.txt')
with open(summary_file, 'w') as f:
    f.write("="*80 + "\n")
    f.write("MELANOMA MODEL TEST - SUMMARY REPORT\n")
    f.write("="*80 + "\n\n")
    f.write(f"Model: {MODEL_PATH}\n")
    f.write(f"Test Size: {len(all_preds):,} images\n")
    f.write(f"Benign: {(all_labels==0).sum():,} | Melanoma: {(all_labels==1).sum():,}\n\n")
    f.write("METRICS:\n")
    f.write(f"  Accuracy:    {accuracy*100:.2f}%\n")
    f.write(f"  Precision:   {precision*100:.2f}%\n")
    f.write(f"  Recall:      {recall*100:.2f}%\n")
    f.write(f"  F1-Score:    {f1*100:.2f}%\n")
    f.write(f"  AUC:         {auc:.4f}\n")
    f.write(f"  Sensitivity: {sensitivity*100:.2f}%\n")
    f.write(f"  Specificity: {specificity*100:.2f}%\n\n")
    f.write("CONFUSION MATRIX:\n")
    f.write(f"  True Negatives:  {tn:,}\n")
    f.write(f"  False Positives: {fp:,}\n")
    f.write(f"  False Negatives: {fn:,}\n")
    f.write(f"  True Positives:  {tp:,}\n\n")
    f.write("CLASSIFICATION REPORT:\n")
    f.write(report)
    f.write("\n" + "="*80 + "\n")

print(f"✓ Summary saved: {summary_file}")
print("="*80 + "\n")


# %%
# ============================================================================
# 8. VISUALIZATIONS
# ============================================================================
print("="*80)
print("CREATING VISUALIZATIONS")
print("="*80)

# 1. Confusion Matrix Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['Benign', 'Melanoma'],
            yticklabels=['Benign', 'Melanoma'],
            annot_kws={'size': 16})
plt.title(f'Confusion Matrix - Test Accuracy: {accuracy*100:.2f}%\n'
          f'Sensitivity: {sensitivity*100:.1f}% | Specificity: {specificity*100:.1f}%',
          fontsize=14, pad=20)
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
cm_plot = os.path.join(output_dir, 'confusion_matrix.png')
plt.savefig(cm_plot, dpi=150, bbox_inches='tight')
print(f"✓ Confusion matrix plot: {cm_plot}")
plt.show()

# 2. ROC Curve
from sklearn.metrics import roc_curve
fpr, tpr, thresholds = roc_curve(all_labels, all_probs)

plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc:.4f})')
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve - Melanoma Detection', fontsize=14, pad=20)
plt.legend(loc='lower right', fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
roc_plot = os.path.join(output_dir, 'roc_curve.png')
plt.savefig(roc_plot, dpi=150, bbox_inches='tight')
print(f"✓ ROC curve plot: {roc_plot}")
plt.show()

# 3. Precision-Recall Curve
precision_curve, recall_curve, _ = precision_recall_curve(all_labels, all_probs)

plt.figure(figsize=(10, 8))
plt.plot(recall_curve, precision_curve, linewidth=2, label=f'PR Curve')
plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curve', fontsize=14, pad=20)
plt.legend(loc='lower left', fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
pr_plot = os.path.join(output_dir, 'precision_recall_curve.png')
plt.savefig(pr_plot, dpi=150, bbox_inches='tight')
print(f"✓ Precision-Recall curve: {pr_plot}")
plt.show()

# 4. Metrics Bar Chart
fig, ax = plt.subplots(figsize=(12, 6))
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Sensitivity', 'Specificity']
metrics_values = [accuracy, precision, recall, f1, sensitivity, specificity]
colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']

bars = ax.bar(metrics_names, metrics_values, color=colors, alpha=0.8, edgecolor='black')
ax.set_ylabel('Score', fontsize=12)
ax.set_title(f'Test Metrics Overview - AUC: {auc:.4f}', fontsize=14, pad=20)
ax.set_ylim([0, 1.1])
ax.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar, value in zip(bars, metrics_values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{value*100:.1f}%',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
metrics_plot = os.path.join(output_dir, 'metrics_overview.png')
plt.savefig(metrics_plot, dpi=150, bbox_inches='tight')
print(f"✓ Metrics overview plot: {metrics_plot}")
plt.show()

# 5. Probability Distribution
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Benign samples
benign_probs = all_probs[all_labels == 0]
axes[0].hist(benign_probs, bins=50, color='green', alpha=0.7, edgecolor='black')
axes[0].axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Decision Threshold')
axes[0].set_xlabel('Melanoma Probability', fontsize=12)
axes[0].set_ylabel('Count', fontsize=12)
axes[0].set_title(f'Benign Cases (n={len(benign_probs):,})', fontsize=13)
axes[0].legend()
axes[0].grid(alpha=0.3)

# Melanoma samples
melanoma_probs = all_probs[all_labels == 1]
axes[1].hist(melanoma_probs, bins=50, color='red', alpha=0.7, edgecolor='black')
axes[1].axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Decision Threshold')
axes[1].set_xlabel('Melanoma Probability', fontsize=12)
axes[1].set_ylabel('Count', fontsize=12)
axes[1].set_title(f'Melanoma Cases (n={len(melanoma_probs):,})', fontsize=13)
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.suptitle('Prediction Probability Distributions', fontsize=14, y=1.02)
plt.tight_layout()
prob_plot = os.path.join(output_dir, 'probability_distributions.png')
plt.savefig(prob_plot, dpi=150, bbox_inches='tight')
print(f"✓ Probability distributions plot: {prob_plot}")
plt.show()

print("="*80 + "\n")


# %%
# ============================================================================
# 9. FINAL SUMMARY
# ============================================================================
print("="*80)
print("TEST COMPLETED - FINAL SUMMARY")
print("="*80)
print(f"\n📊 MODEL PERFORMANCE:")
print(f"  Accuracy:    {accuracy*100:.2f}%")
print(f"  AUC:         {auc:.4f}")
print(f"  F1-Score:    {f1*100:.2f}%")
print(f"  Sensitivity: {sensitivity*100:.2f}% (Melanoma detected)")
print(f"  Specificity: {specificity*100:.2f}% (Benign detected)")

print(f"\n📁 OUTPUT FILES:")
print(f"  ✓ test_predictions.csv - All predictions with probabilities")
print(f"  ✓ test_metrics.csv - All metrics in tabular format")
print(f"  ✓ confusion_matrix.csv - Confusion matrix data")
print(f"  ✓ test_summary.txt - Complete text report")
print(f"  ✓ confusion_matrix.png - Confusion matrix visualization")
print(f"  ✓ roc_curve.png - ROC curve")
print(f"  ✓ precision_recall_curve.png - PR curve")
print(f"  ✓ metrics_overview.png - Metrics bar chart")
print(f"  ✓ probability_distributions.png - Probability histograms")

print(f"\n📍 All files saved to: {output_dir}")
print("="*80)
print("\n✅ TEST SCRIPT COMPLETED SUCCESSFULLY!")
print("="*80)

# Memory cleanup
torch.cuda.empty_cache()
gc.collect()


