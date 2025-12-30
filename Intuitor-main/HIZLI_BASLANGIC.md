# 🚀 Hızlı Başlangıç Rehberi - Cilt Kanseri Intuitor Projesi

Bu dokümanda, projeye nasıl hızlıca başlayabileceğinizi adım adım bulacaksınız.

## ⚡ İlk 4 Hafta - Minimum Viable Product (MVP)

### Hafta 1: Environment Setup (Ortam Hazırlığı)

#### 1.1 GPU Instance Kiralama

**Lambda Labs (Önerilen - En Ucuz)**
```bash
# https://lambdalabs.com/service/gpu-cloud
# 8x A100 instance: ~$10/saat

# SSH ile bağlan
ssh ubuntu@<instance-ip>
```

**Google Cloud Platform (Alternatif)**
```bash
# a3-highgpu-8g (8x A100)
gcloud compute instances create intuitor-vm \
  --machine-type=a3-highgpu-8g \
  --zone=us-central1-a \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release
```

#### 1.2 Docker Environment Kurulumu

```bash
# Clone the repo
git clone https://github.com/your-repo/skin-cancer-intuitor.git
cd skin-cancer-intuitor

# Build Docker image
docker build -t intuitor:latest -f docker/Dockerfile .

# Run container
docker run --gpus all -it --rm \
  -v $(pwd):/workspace \
  -v /data:/data \
  --name intuitor-dev \
  intuitor:latest /bin/bash
```

**Docker olmadan (Manuel kurulum)**:
```bash
# Python environment
conda create -n intuitor python=3.11 -y
conda activate intuitor

# PyTorch (CUDA 12.4)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# Dependencies
pip install -r requirements.txt
```

#### 1.3 Intuitor Repo Test

```bash
# VERL clone
cd /workspace
git clone https://github.com/volcengine/verl.git
cd verl
pip install -e .

# Test installation
python -c "import verl; print(verl.__version__)"

# Hello-world GRPO training (5 dakika)
bash examples/grpo_trainer/run_qwen2.5-0.5b.sh
```

#### 1.4 Wandb Setup

```bash
# Wandb hesabı oluştur: https://wandb.ai/signup
# API key al: https://wandb.ai/authorize

wandb login
# API key'i gir

# Test log
python -c "import wandb; wandb.init(project='test'); wandb.log({'metric': 1})"
```

---

### Hafta 2: Veri Pipeline

#### 2.1 ISIC Archive İndirme

```bash
# ISIC 2024 full archive
mkdir -p /data/isic
cd /data/isic

# Official ISIC API kullan
pip install isic-cli

# Login (hesap gerekli: https://www.isic-archive.com/)
isic login

# 2024 challenge data indir (~50GB)
isic download-all --tag challenge-2024 --output isic_2024/

# Alternatif: Kaggle API
pip install kaggle
kaggle competitions download -c isic-2024-challenge
unzip isic-2024-challenge.zip -d isic_2024/
```

#### 2.2 HAM10000 & Fitzpatrick17k

```bash
# HAM10000
cd /data
wget https://dataverse.harvard.edu/api/access/datafile/:persistentId?persistentId=doi:10.7910/DVN/DBW86T/HU2Y1E
unzip HAM10000_images.zip -d ham10000/

# Fitzpatrick17k (GitHub)
git clone https://github.com/mattgroh/fitzpatrick17k.git
cd fitzpatrick17k
python download_images.py  # İmages indirilir
```

#### 2.3 Veri Preprocessing

```python
# data/preprocess_isic.py

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Metadata yükle
metadata = pd.read_csv('/data/isic/isic_2024/metadata.csv')

# Sınıfları map et
label_map = {
    'melanoma': 1,
    'nevus': 0,
    'basal cell carcinoma': 0,
    # ... diğer sınıflar
}
metadata['binary_target'] = metadata['diagnosis'].map(label_map)

# Train/Val/Test split (70/15/15)
train_df, temp_df = train_test_split(metadata, test_size=0.3, stratify=metadata['binary_target'], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['binary_target'], random_state=42)

# Save
train_df.to_csv('/data/isic/train_metadata.csv', index=False)
val_df.to_csv('/data/isic/val_metadata.csv', index=False)
test_df.to_csv('/data/isic/test_metadata.csv', index=False)

print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
```

Çalıştır:
```bash
python data/preprocess_isic.py
```

#### 2.4 DVC Setup (Veri Versiyonlama)

```bash
# DVC install
pip install dvc[s3]

# Initialize
cd /workspace/skin-cancer-intuitor
dvc init

# Add data
dvc add /data/isic/isic_2024
dvc add /data/ham10000
dvc add /data/fitzpatrick17k

# Remote storage (S3 örneği)
dvc remote add -d myremote s3://my-skin-cancer-data/datasets
dvc remote modify myremote profile default

# Push to remote
dvc push

# Git commit
git add .dvc data/*.dvc .dvcignore
git commit -m "Add datasets with DVC"
```

---

### Hafta 3: ViT Baseline

#### 3.1 ViT Model Test

```python
# scripts/test_vit.py

import torch
from models.vit import VisionTransformer

# Load ViT-Small
model = VisionTransformer(model_name='vit_small_patch16_224', num_classes=2, pretrained=True)
model.eval()

# Test input
x = torch.randn(2, 3, 224, 224)
logits = model(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {logits.shape}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

# Test feature extraction
features = model.extract_features(x)
print(f"Feature shape: {features.shape}")
```

Çalıştır:
```bash
python scripts/test_vit.py
```

#### 3.2 Supervised Baseline (1000 Görüntü)

```bash
# Küçük bir subset ile hızlı baseline
python training/baseline_supervised.py \
  --data-dir /data/isic/isic_2024 \
  --metadata-file /data/isic/train_metadata.csv \
  --num-samples 1000 \
  --model vit_small_patch16_224 \
  --pretrained imagenet \
  --epochs 20 \
  --batch-size 32 \
  --lr 1e-4 \
  --output-dir outputs/baseline_vit_small_1k \
  --wandb-project skin-cancer-baseline
```

**Beklenen Sonuçlar** (~2 saat, 1x A100):
- Train Accuracy: ~85%
- Val Accuracy: ~75-80%
- AUC: ~0.85-0.90

#### 3.3 ImageNet vs Random Init Karşılaştırma

```bash
# Random initialization
python training/baseline_supervised.py \
  --pretrained none \
  --output-dir outputs/baseline_random_init

# ImageNet pre-trained
python training/baseline_supervised.py \
  --pretrained imagenet \
  --output-dir outputs/baseline_imagenet

# Compare results
python scripts/compare_baselines.py \
  --models outputs/baseline_random_init outputs/baseline_imagenet
```

---

### Hafta 4: SSL Pilot

#### 4.1 DINO Fork ve Adaptation

```bash
# DINO codebase
cd /workspace
git clone https://github.com/facebookresearch/dino.git
cd dino

# Skin cancer için config oluştur
cat > configs/skin_cancer_pilot.yaml << EOF
# Model
arch: vit_small
patch_size: 16

# Data
data_path: /data/isic/isic_2024
batch_size_per_gpu: 64
num_workers: 10

# SSL
out_dim: 65536
local_crops_number: 8
global_crops_scale: [0.4, 1.0]
local_crops_scale: [0.05, 0.4]

# Optimizer
lr: 0.0005
warmup_epochs: 10
epochs: 10  # Pilot için kısa

# Teacher
teacher_temp: 0.04
teacher_temp_warmup_epochs: 5
EOF
```

#### 4.2 Pilot Training (1000 Görüntü, 10 Epoch)

```bash
# Create pilot dataset (1000 images)
python scripts/create_pilot_dataset.py \
  --source /data/isic/isic_2024 \
  --output /data/isic/pilot_1k \
  --num-samples 1000

# Run DINO pilot
cd /workspace/dino
python -m torch.distributed.launch \
  --nproc_per_node=1 \
  main_dino.py \
  --config configs/skin_cancer_pilot.yaml \
  --output_dir outputs/pilot_dino_1k
```

**Beklenen Süre**: ~1 saat (1x A100, 10 epoch)

#### 4.3 Loss Convergence Kontrolü

```python
# scripts/analyze_dino_logs.py

import wandb
import matplotlib.pyplot as plt

# Wandb'den logları çek
api = wandb.Api()
runs = api.runs("your-project/dino-pilot")

for run in runs:
    # Loss history
    loss_history = run.history(keys=["loss"])
    
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history["loss"])
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(f"DINO Pilot Loss - {run.name}")
    plt.grid(True)
    plt.savefig(f"outputs/pilot_loss_{run.name}.png")
    
print("✅ Loss converging?" if loss_decreasing else "❌ Loss NOT converging")
```

#### 4.4 Attention Map Visualization

```python
# scripts/visualize_attention.py

import torch
from PIL import Image
import matplotlib.pyplot as plt

# Load DINO model
model = torch.hub.load('facebookresearch/dino:main', 'dino_vits16')
model.eval()

# Load and preprocess image
img_path = '/data/isic/pilot_1k/sample_001.jpg'
img = Image.open(img_path).convert('RGB')
transform = ... # Standard ImageNet transform

# Get attention
with torch.no_grad():
    attn = model.get_last_selfattention(transform(img).unsqueeze(0))

# Visualize
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].imshow(img)
axes[0].set_title("Original Image")
axes[1].imshow(attn[0, :, 0, 1:].reshape(14, 14), cmap='jet')
axes[1].set_title("Attention Map")
plt.savefig("outputs/pilot_attention.png")
```

---

## 🎯 Hafta 4 Sonrası: Değerlendirme ve Karar

### Başarı Kriterleri

✅ **Environment**: Docker/conda çalışıyor, GPU erişimi var  
✅ **Data**: ISIC (~100k görüntü) ve HAM10000 indirildi  
✅ **Baseline**: ViT-Small supervised baseline ~75-80% accuracy  
✅ **SSL Pilot**: DINO loss converges, attention maps lezyonları gösteriyor

### Karar Noktası

**Eğer pilot başarılıysa** → Aşama I'e (Full SSL) geç  
**Eğer sorunlar varsa** → Debug ve hiperparametre tuning

---

## 📦 Kurulum Checklist

### Sistem Gereksinimleri
- [ ] GPU: Minimum 1x A100 (40GB) veya V100 (32GB)
- [ ] RAM: 64 GB
- [ ] Disk: 500 GB SSD (pilot için), 2 TB (full proje için)

### Yazılım
- [ ] Python 3.11
- [ ] PyTorch 2.6.0 + CUDA 12.4
- [ ] VERL install edildi
- [ ] DINO repo fork edildi
- [ ] Wandb account ve API key

### Veri
- [ ] ISIC 2024 dataset (~50 GB)
- [ ] HAM10000 dataset (~2 GB)
- [ ] Fitzpatrick17k (opsiyonel, fairness için)
- [ ] DVC remote storage ayarlandı

### Testing
- [ ] ViT model yükleme testi OK
- [ ] DINO hello-world training OK
- [ ] Wandb logging çalışıyor
- [ ] GPU utilization >90% (nvidia-smi ile kontrol)

---

## 🐛 Sık Karşılaşılan Sorunlar

### 1. CUDA Out of Memory (OOM)

**Çözüm**:
```python
# Batch size düşür
--batch-size 32 → 16 → 8

# Gradient accumulation kullan
--gradient-accumulation-steps 4

# Mixed precision
--use-amp true
```

### 2. DINO Loss Patlaması

**Çözüm**:
```yaml
# Teacher temperature çok düşükse artır
teacher_temp: 0.04 → 0.07

# Learning rate düşür
lr: 0.0005 → 0.0003

# Gradient clipping ekle
clip_grad: 3.0
```

### 3. Veri İndirme Sorunları

**ISIC API limiti**:
```bash
# Kaggle alternatif
kaggle datasets download -d wanderdust/isic-2024-challenge

# Manuel indirme
wget https://isic-archive.com/api/v2/collections/... # Collection ID gerekli
```

### 4. Wandb Sync Hatası

**Çözüm**:
```bash
# Offline mode
export WANDB_MODE=offline

# Sonra manuel sync
wandb sync wandb/latest-run
```

---

## 📊 İlk Baseline Sonuçları (Beklenen)

### ViT-Small + ImageNet Pre-trained (1000 görüntü, 20 epoch)

| Metrik | Değer |
|--------|-------|
| Train Accuracy | 85% |
| Val Accuracy | 75-80% |
| AUC | 0.85-0.90 |
| Training Time | ~2 saat (1x A100) |

**Eğer bu sonuçları görüyorsanız** → ✅ Ready for SSL!

---

## 🚦 Sonraki Adımlar

### Hafta 5+: Aşama I - Full SSL Pre-training

1. **Full ISIC dataset** (~100k görüntü)
2. **DINO 100-300 epoch** eğitimi
3. **Multi-GPU distributed training** (8x A100)
4. **Linear probing evaluation**

**Tahmini Süre**: 4-6 hafta  
**Compute**: ~500 GPU-saatleri (~$5,000)

---

## 💡 Pro Tips

1. **Start small**: 1000 görüntü ile pilot her zaman
2. **Monitor GPU**: `nvidia-smi -l 1` ile sürekli kontrol
3. **Save checkpoints**: Her 10 epoch'ta checkpoint kaydet
4. **Wandb logging**: Her metric'i logla, sonra analiz kolay
5. **DVC discipline**: Her veri değişikliğinde `dvc add` yap

---

## 📞 Destek

**Sorun mu yaşıyorsunuz?**

1. GitHub Issues: [project-repo/issues]
2. Email: [your-email]
3. Wandb community: https://wandb.ai/community

---

**Happy Training! 🚀**

**Made with ❤️ for advancing medical AI**

