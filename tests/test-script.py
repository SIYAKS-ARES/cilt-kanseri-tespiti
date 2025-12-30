#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Kaggle inference/test script for melanoma binary model (ResNet50).
Usage example on Kaggle:
  python kaggle_test_inference.py \
    --model-path /kaggle/working/checkpoints/best_model.pth \
    --metadata /kaggle/input/all-isic-data-20240629/metadata.csv \
    --hdf5 /kaggle/input/all-isic-data-20240629/image.hdf5 \
    --hdf5-256 /kaggle/input/all-isic-data-20240629/image_256sq.hdf5 \
    --outdir /kaggle/working/inference_results \
    --batch-size 64
"""

import os
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve, auc
)

# ---------------------------
# Utilities for HDF5 reading
# ---------------------------
def inspect_hdf5(h5path):
    """Return a summary dict about top-level structure of the HDF5 file."""
    info = {}
    try:
        with h5py.File(h5path, 'r') as f:
            info['keys'] = list(f.keys())
            # try detect arrays sizes and dtypes for a few keys
            info['datasets'] = {}
            for k in info['keys']:
                try:
                    ds = f[k]
                    info['datasets'][k] = {
                        'shape': ds.shape if hasattr(ds, 'shape') else None,
                        'dtype': str(ds.dtype) if hasattr(ds, 'dtype') else None
                    }
                except Exception:
                    info['datasets'][k] = 'unreadable'
    except Exception as e:
        info['error'] = str(e)
    return info

class HDF5ImageHelper:
    """
    Flexible helper to read images from HDF5 file.
    Tries multiple common layouts:
      - dataset 'images' or 'image' with shape (N,H,W,3) and 'isic_id' or 'ids' array of strings.
      - groups keyed by 'isic_id' (rare).
      - dataset names equal to isic_id (very rare).
    """
    def __init__(self, h5path):
        self.h5path = h5path
        self.f = None
        self.mode = None
        self.index_map = {}  # isic_id -> index or path in file
        # lazy open
        try:
            self.f = h5py.File(h5path, 'r')
        except Exception as e:
            raise RuntimeError(f"Cannot open HDF5 {h5path}: {e}")
        self._analyse()

    def _analyse(self):
        keys = list(self.f.keys())
        # common: 'images' and 'isic_id' arrays
        if 'isic_id' in self.f and ('images' in self.f or 'image' in self.f):
            ids = [v.decode('utf-8') if isinstance(v, (bytes, np.bytes_)) else str(v) for v in self.f['isic_id'][()]]
            images_key = 'images' if 'images' in self.f else 'image'
            for i, _id in enumerate(ids):
                self.index_map[_id] = ('array', images_key, i)
            self.mode = 'array_with_ids'
            return

        # alt: integer-index images in dataset 'images' and separate 'ids' or 'isic_id'
        for candidate_id_key in ['ids', 'image_ids', 'isic_ids', 'isic_id']:
            if candidate_id_key in self.f and ('images' in self.f or 'image' in self.f):
                ids = [v.decode('utf-8') if isinstance(v, (bytes, np.bytes_)) else str(v) for v in self.f[candidate_id_key][()]]
                images_key = 'images' if 'images' in self.f else 'image'
                for i, _id in enumerate(ids):
                    self.index_map[_id] = ('array', images_key, i)
                self.mode = 'array_with_ids'
                return

        # alt: datasets named by isic ids OR groups named by isic ids
        # iterate top-level keys and check dtype/shape
        for k in keys:
            try:
                ds = self.f[k]
                # if ds is array with image-shaped data
                if hasattr(ds, 'shape') and len(ds.shape) >= 3 and ds.shape[-1] in (1,3):
                    # treat key as a single image (rare)
                    self.index_map[k] = ('single', k)
                elif isinstance(ds, h5py.Group):
                    # group may contain 'image' dataset
                    if 'image' in ds:
                        # map group name to image dataset inside
                        self.index_map[k] = ('group', k, 'image')
            except Exception:
                continue

        if len(self.index_map) > 0:
            self.mode = 'per_key'
            return

        # fallback: try to find first dataset which looks like images
        for k in keys:
            ds = self.f[k]
            if hasattr(ds, 'shape') and len(ds.shape) >= 3 and ds.shape[-1] in (1,3):
                # assume dataset length corresponds to order of metadata (dangerous)
                # create index_map with numeric indices as strings
                for i in range(ds.shape[0]):
                    self.index_map[str(i)] = ('array', k, i)
                self.mode = 'array_no_ids'
                return

        # else: empty / unknown
        self.mode = 'unknown'

    def get_image_by_id(self, isic_id):
        """Return PIL.Image or None if not found."""
        if isic_id in self.index_map:
            entry = self.index_map[isic_id]
            try:
                if entry[0] == 'array':
                    _, images_key, idx = entry
                    arr = self.f[images_key][idx]
                elif entry[0] == 'single':
                    _, key = entry
                    arr = self.f[key][()]
                elif entry[0] == 'group':
                    _, group_key, dsname = entry
                    arr = self.f[group_key][dsname][()]
                else:
                    return None
                # Ensure numpy array uint8 and channel-last
                arr = np.array(arr)
                if arr.ndim == 2:
                    arr = np.stack([arr]*3, axis=-1)
                if arr.shape[-1] == 1:
                    arr = np.concatenate([arr]*3, axis=-1)
                # handle values in [0,1] or [0,255]
                if arr.max() <= 1.0:
                    arr = (arr * 255).astype(np.uint8)
                else:
                    arr = arr.astype(np.uint8)
                return Image.fromarray(arr)
            except Exception:
                return None
        else:
            # try numeric fallback mapping (if mode array_no_ids)
            if self.mode == 'array_no_ids':
                try:
                    idx = int(isic_id)  # probably fails
                    # find any array dataset
                    for k, v in self.index_map.items():
                        if v[0] == 'array':
                            _, images_key, _ = v
                            arr = self.f[images_key][idx]
                            arr = np.array(arr)
                            if arr.ndim == 2:
                                arr = np.stack([arr]*3, axis=-1)
                            if arr.shape[-1] == 1:
                                arr = np.concatenate([arr]*3, axis=-1)
                            if arr.max() <= 1.0:
                                arr = (arr * 255).astype(np.uint8)
                            else:
                                arr = arr.astype(np.uint8)
                            return Image.fromarray(arr)
                except Exception:
                    return None
        return None

    def close(self):
        try:
            if self.f is not None:
                self.f.close()
        except Exception:
            pass

# ---------------------------
# Dataset for inference
# ---------------------------
class MetadataImageDataset(Dataset):
    def __init__(self, df, hdf5_helpers, transform=None, fallback_image_folder=None):
        """
        df: pandas DataFrame with at least 'isic_id' column
        hdf5_helpers: list of HDF5ImageHelper objects (order matters; will try each)
        transform: torchvision transforms to apply
        fallback_image_folder: optional path with individual image files named <isic_id>.jpg
        """
        self.df = df.reset_index(drop=True)
        self.hdf5_helpers = hdf5_helpers
        self.transform = transform
        self.fallback_image_folder = fallback_image_folder

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.loc[idx]
        isic_id = str(row['isic_id'])
        label = int(row['label']) if 'label' in row.index and not pd.isna(row['label']) else -1

        img = None
        # try helpers in order
        for helper in self.hdf5_helpers:
            try:
                img = helper.get_image_by_id(isic_id)
            except Exception:
                img = None
            if img is not None:
                break

        # fallback to direct file in folder: <isic_id>.jpg or .png
        if img is None and self.fallback_image_folder:
            for ext in ('.jpg', '.jpeg', '.png', '.tif'):
                p = Path(self.fallback_image_folder) / f"{isic_id}{ext}"
                if p.exists():
                    try:
                        img = Image.open(str(p)).convert('RGB')
                        break
                    except Exception:
                        img = None

        # last resort: blank image
        if img is None:
            img = Image.new('RGB', (224,224), (0,0,0))

        if self.transform:
            img = self.transform(img)

        return img, label, isic_id

# ---------------------------
# Main inference routine
# ---------------------------
def build_model(device):
    model = models.resnet50(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)
    return model

'''def load_checkpoint(model, path, device):
    checkpoint = torch.load(path, map_location=device)
    # support both state_dict directly or dict with 'model_state_dict'
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state = checkpoint['model_state_dict']
    elif isinstance(checkpoint, dict) and any(k.startswith('module') for k in checkpoint.keys()):
        # possible state dict
        state = checkpoint
    else:
        # assume full state dict
        state = checkpoint
    # fix key mismatch if saved with DataParallel (module.)
    new_state = {}
    for k,v in state.items():
        if k.startswith('module.'):
            new_state[k[len('module.'):]] = v
        else:
            new_state[k] = v
    model.load_state_dict(new_state, strict=False)
    model.eval()
    return model'''


def load_checkpoint(model, path, device):
    """
    Robust checkpoint loader:
      - First tries torch.load(path, map_location=device) (weights_only default).
      - If UnpicklingError (weights-only restriction) occurs, retries with weights_only=False.
      - Handles common checkpoint shapes: {'model_state_dict': ...} or plain state_dict.
      - Removes 'module.' prefix if present (DataParallel).
    NOTE: Using weights_only=False can execute arbitrary code embedded in the file.
    Only do this if you TRUST the checkpoint source (e.g. your own training run).
    """
    import torch
    from torch.serialization import pickle_load
    from torch.serialization import UnpicklingError

    try:
        checkpoint = torch.load(path, map_location=device)  # default may be weights_only=True in some PyTorch builds
    except Exception as e:
        # If it's an UnpicklingError pointing to weights-only restrictions, retry with weights_only=False
        err_msg = str(e)
        if 'Weights only load failed' in err_msg or isinstance(e, (UnpicklingError,)):
            print("⚠️ torch.load raised UnpicklingError / weights-only restriction. Retrying with weights_only=False (trusted file).")
            try:
                # WARNING: this can execute arbitrary code. Only use for trusted checkpoints.
                checkpoint = torch.load(path, map_location=device, weights_only=False)
            except Exception as e2:
                raise RuntimeError(f"Failed to load checkpoint even with weights_only=False: {e2}") from e2
        else:
            # other error: re-raise
            raise

    # Now resolve possible checkpoint formats
    if isinstance(checkpoint, dict):
        # common patterns:
        # 1) {'model_state_dict': state_dict, ...}
        # 2) plain state_dict (keys -> tensors)
        # 3) nested checkpoint produced by higher-level trainer libs
        if 'model_state_dict' in checkpoint:
            state = checkpoint['model_state_dict']
        else:
            # Heuristic: decide whether this dict *looks like* a state_dict
            # state_dict keys are strings like 'layer1.0.conv1.weight'
            sample_keys = list(checkpoint.keys())[:5]
            if all(isinstance(k, str) and ('.' in k or k.startswith('module')) for k in sample_keys):
                state = checkpoint
            else:
                # try common alternative keys
                for key_candidate in ['state_dict', 'model']:
                    if key_candidate in checkpoint and isinstance(checkpoint[key_candidate], dict):
                        state = checkpoint[key_candidate]
                        break
                else:
                    # fallback: try to find nested dict that looks like state_dict
                    found = False
                    for v in checkpoint.values():
                        if isinstance(v, dict):
                            ksample = list(v.keys())[:5]
                            if len(ksample)>0 and all(isinstance(k2, str) for k2 in ksample):
                                state = v
                                found = True
                                break
                    if not found:
                        # give up and try using the whole checkpoint as state
                        state = checkpoint
    else:
        # unlikely: checkpoint is not a dict -> assume it's a state_dict-like object
        state = checkpoint

    # Clean 'module.' prefix if present
    new_state = {}
    for k, v in state.items():
        new_k = k
        if k.startswith('module.'):
            new_k = k[len('module.'):]
        new_state[new_k] = v

    # Load into model (non-strict to allow small mismatches)
    missing_keys, unexpected_keys = model.load_state_dict(new_state, strict=False)
    if missing_keys or unexpected_keys:
        print(f"⚠️ load_state_dict returned missing_keys={missing_keys} unexpected_keys={unexpected_keys}")
    else:
        print("✓ Model state_dict loaded successfully.")

    model.to(device)
    model.eval()
    return model


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    os.makedirs(args.outdir, exist_ok=True)

    # read metadata
    df_meta = pd.read_csv(args.metadata, dtype=str)
    # ensure isic_id column exists
    if 'isic_id' not in df_meta.columns:
        raise ValueError("metadata.csv must contain 'isic_id' column")

    # If binary label present, create 'label' column (0 benign, 1 melanoma).
    # Use diagnosis or benign_malignant heuristics if user didn't include label column.
    if 'label' not in df_meta.columns:
        df_meta['label'] = -1  # unknown
        if 'diagnosis' in df_meta.columns:
            # treat 'melanoma' variants as 1, others as 0 (best-effort)
            df_meta['label'] = df_meta['diagnosis'].fillna('').str.lower().apply(
                lambda x: 1 if 'melanoma' in x else (0 if x != '' else -1)
            ).astype(int)
        elif 'benign_malignant' in df_meta.columns:
            df_meta['label'] = df_meta['benign_malignant'].fillna('').str.lower().apply(
                lambda x: 1 if x == 'malignant' else (0 if x == 'benign' else -1)
            ).astype(int)
    else:
        df_meta['label'] = df_meta['label'].astype(int)

    # filter to known labels only (optional) - we will predict for all rows though
    # Build HDF5 helpers
    hdf5_helpers = []
    for p in [args.hdf5, args.hdf5_256]:
        if p and os.path.exists(p):
            try:
                helper = HDF5ImageHelper(p)
                print(f"Loaded HDF5: {p} - mode: {helper.mode} - keys: {list(helper.index_map.keys())[:5]}...")
                hdf5_helpers.append(helper)
            except Exception as e:
                print(f"Warning: couldn't open {p}: {e}")

    if len(hdf5_helpers) == 0:
        print("⚠️ No usable HDF5 images found. Script will try fallback image folder if provided.")
    else:
        print(f"Using {len(hdf5_helpers)} HDF5 helpers.")

    # transforms (ImageNet 224)
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    dataset = MetadataImageDataset(df_meta, hdf5_helpers, transform=transform, fallback_image_folder=args.image_folder)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # load model
    model = build_model(device)
    print("Loading model from:", args.model_path)
    model = load_checkpoint(model, args.model_path, device)
    model = model.to(device)
    model.eval()

    all_ids = []
    all_pred_labels = []
    all_probs = []
    all_true_labels = []

    softmax = torch.nn.Softmax(dim=1)

    with torch.no_grad():
        pbar = tqdm(dataloader, total=len(dataloader), desc="Predicting")
        for imgs, labels, ids in pbar:
            imgs = imgs.to(device, non_blocking=True)
            outputs = model(imgs)
            probs = softmax(outputs)[:, 1].detach().cpu().numpy()  # melanoma prob
            preds = (probs >= args.threshold).astype(int).tolist()

            all_ids.extend([str(x) for x in ids])
            all_pred_labels.extend(preds)
            all_probs.extend(probs.tolist())
            all_true_labels.extend([int(l) if int(l) >= 0 else -1 for l in labels.tolist()])

    # create DataFrame
    df_out = pd.DataFrame({
        'isic_id': all_ids,
        'pred_label': all_pred_labels,
        'pred_prob': all_probs
    })
    pred_csv_path = os.path.join(args.outdir, 'predictions.csv')
    df_out.to_csv(pred_csv_path, index=False)
    print("Predictions saved to:", pred_csv_path)

    # Metrics: we compute metrics only where true label known (label >=0)
    mask_known = [l >= 0 for l in all_true_labels]
    if sum(mask_known) == 0:
        print("Warning: no ground-truth labels available in metadata to compute metrics.")
        metrics = {'note': 'no ground-truth labels available in metadata'}
    else:
        y_true = np.array([l for l,m in zip(all_true_labels, mask_known) if m])
        y_pred = np.array([p for p,m in zip(all_pred_labels, mask_known) if m])
        y_prob = np.array([p for p,m in zip(all_probs, mask_known) if m])

        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        try:
            auc_score = float(roc_auc_score(y_true, y_prob))
        except Exception:
            auc_score = None

        cm = confusion_matrix(y_true, y_pred).tolist()
        class_report = classification_report(y_true, y_pred, target_names=['benign','melanoma'], output_dict=True)

        metrics = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'roc_auc': auc_score,
            'confusion_matrix': cm,
            'classification_report': class_report,
            'num_samples_eval': int(len(y_true))
        }

        # save confusion matrix plot
        try:
            import seaborn as sns
            plt.figure(figsize=(5,4))
            sns.heatmap(np.array(cm), annot=True, fmt='d', cmap='Blues',
                        xticklabels=['benign','melanoma'], yticklabels=['benign','melanoma'])
            plt.xlabel('Predicted')
            plt.ylabel('True')
            plt.title(f'Confusion Matrix (acc={acc:.4f})')
            cm_path = os.path.join(args.outdir, 'confusion_matrix.png')
            plt.tight_layout()
            plt.savefig(cm_path, dpi=150)
            plt.close()
            metrics['confusion_matrix_image'] = cm_path
        except Exception:
            pass

        # save ROC curve
        if auc_score is not None:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc_val = auc(fpr, tpr)
            plt.figure(figsize=(6,5))
            plt.plot(fpr, tpr, lw=2, label=f'ROC curve (AUC = {roc_auc_val:.4f})')
            plt.plot([0,1],[0,1], linestyle='--', lw=1)
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curve')
            plt.legend(loc='lower right')
            roc_path = os.path.join(args.outdir, 'roc_curve.png')
            plt.tight_layout()
            plt.savefig(roc_path, dpi=150)
            plt.close()
            metrics['roc_curve_image'] = roc_path

    # save metrics json
    metrics_path = os.path.join(args.outdir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print("Metrics saved to:", metrics_path)

    # Save per-sample csv also with true label (if available)
    df_final = df_out.copy()
    df_final['true_label'] = all_true_labels
    df_final.to_csv(os.path.join(args.outdir, 'predictions_with_true.csv'), index=False)

    # close hdf5 files
    for helper in hdf5_helpers:
        try:
            helper.close()
        except:
            pass

    print("All done. Outputs in:", args.outdir)


'''if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kaggle ISIC inference script for ResNet50 binary melanoma model")
    parser.add_argument('--model-path', type=str, required=True, help='/kaggle/input/skin-cancer-detection/pytorch/default/1/best_model.pth')
    parser.add_argument('--metadata', type=str, default='/kaggle/input/all-isic-data-20240629/metadata.csv', help='Path to metadata.csv')
    parser.add_argument('--hdf5', type=str, default='/kaggle/input/all-isic-data-20240629/image.hdf5', help='Primary HDF5 with images')
    parser.add_argument('--hdf5-256', type=str, default='/kaggle/input/all-isic-data-20240629/image_256sq.hdf5', help='Secondary HDF5 with images (optional)')
    parser.add_argument('--image-folder', type=str, default='/kaggle/input/all-isic-data-20240629/images', help='Fallback folder with images named <isic_id>.jpg (optional)')
    parser.add_argument('--outdir', type=str, default='/kaggle/working/inference_results', help='Output directory')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size for inference')
    parser.add_argument('--num-workers', type=int, default=4, help='Dataloader num_workers')
    parser.add_argument('--threshold', type=float, default=0.5, help='Probability threshold to convert to binary prediction')
    args = parser.parse_args()
    main(args)'''

if __name__ == "__main__":
    import sys
    parser = argparse.ArgumentParser(description="Kaggle ISIC inference script for ResNet50 binary melanoma model")
    parser.add_argument('--model-path', type=str, required=True, help='/kaggle/input/skin-cancer-detection/pytorch/default/1/best_model.pthx')
    parser.add_argument('--metadata', type=str, default='/kaggle/input/all-isic-data-20240629/metadata.csv', help='/kaggle/input/all-isic-data-20240629/metadata.csv')
    parser.add_argument('--hdf5', type=str, default='/kaggle/input/all-isic-data-20240629/image.hdf5', help='Primary HDF5 with images')
    parser.add_argument('--hdf5-256', type=str, default='/kaggle/input/all-isic-data-20240629/image_256sq.hdf5', help='Secondary HDF5 with images (optional)')
    parser.add_argument('--image-folder', type=str, default='/kaggle/input/all-isic-data-20240629/images', help='Fallback folder with images named <isic_id>.jpg (optional)')
    parser.add_argument('--outdir', type=str, default='/kaggle/working/inference_results', help='Output directory')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size for inference')
    parser.add_argument('--num-workers', type=int, default=4, help='Dataloader num_workers')
    parser.add_argument('--threshold', type=float, default=0.5, help='Probability threshold to convert to binary prediction')

    # Eğer interaktif ortamdaysak (Jupyter), argparse'in notebook argümanlarını yutmasını engelle
    if 'ipykernel' in sys.modules:
        # Notebook: required argümanları burada default olarak ayarla veya boş bırakma hatasını yakala
        # Eğer model-path'i zorunlu bırakmak istiyorsanız, buraya bir default koyun ya da raise edin.
        # Örnek: environment variable ile model path verilebilir, yoksa belirt:
        default_model = os.getenv('MODEL_PATH', '/kaggle/input/skin-cancer-detection/pytorch/default/1/best_model.pth')
        cli_args = [
            '--model-path', default_model,
            '--metadata', '/kaggle/input/all-isic-data-20240629/metadata.csv',
            '--hdf5', '/kaggle/input/all-isic-data-20240629/image.hdf5',
            '--hdf5-256', '/kaggle/input/all-isic-data-20240629/image_256sq.hdf5',
            '--outdir', '/kaggle/working/inference_results',
            '--batch-size', '64',
            '--num-workers', '4',
            '--threshold', '0.5'
        ]
        args = parser.parse_args(cli_args)
    else:
        # normal CLI
        args = parser.parse_args()
    main(args)
