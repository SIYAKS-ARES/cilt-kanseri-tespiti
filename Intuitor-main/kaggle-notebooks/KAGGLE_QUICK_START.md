# 🚀 Kaggle Notebook - Hızlı Başlangıç Kılavuzu

## ✅ Güncellenmiş Kod - HDF5 Desteği Eklendi!

Kod artık Kaggle'daki **HDF5 formatındaki görüntüleri** okuyacak şekilde güncellendi.

---

## 📋 Adım Adım Setup

### 1️⃣ Kaggle'da Yeni Notebook Oluştur

1. [https://www.kaggle.com/code](https://www.kaggle.com/code) → **"New Notebook"**
2. **Script** seçeneğini seç (Notebook değil)
3. Başlık: `ISIC Skin Cancer - ViT Baseline`

### 2️⃣ Dataset Ekle

1. Sağ panelde **"+ Add Data"**
2. Ara: `all-isic-data-20240629`
3. **"tomooinubushi/all-isic-data-20240629"** ekle
4. ✅ Kontrol et:
   ```
   /kaggle/input/all-isic-data-20240629/
   ├── image.hdf5            ← Orijinal görüntüler
   ├── image_256sq.hdf5      ← 256x256 resize edilmiş (BU KULLANILACAK)
   └── metadata.csv          ← Etiketler ve metadata
   ```

### 3️⃣ GPU Aktif Et

1. Sağ panel → **"Accelerator"**
2. Seç: **GPU T4 x2** veya **GPU P100**
3. ⚠️ **GPU zorunlu!** CPU ile çalışmaz.

### 4️⃣ Kodu Kopyala & Yapıştır

1. `kaggle-notebooks/00_baseline_vit_binary.py` dosyasını aç
2. **Tüm içeriği kopyala** (Ctrl+A → Ctrl+C)
3. Kaggle notebook'a **yapıştır** (Ctrl+V)

### 5️⃣ Settings

1. **Internet**: ON (h5py için gerekebilir)
2. **Persistence**: ON

### 6️⃣ Çalıştır!

1. **"Save & Run All"** (Ctrl+S)
2. ⏱️ **Tahmini Süre**: 
   - Veri loading: ~2-3 dk
   - Training (5 epoch): ~25-35 dk
   - **Toplam**: ~30-40 dk

---

## 📊 Beklenen Çıktılar

### Console Output (Başlangıç)

```
🖥️  Environment: KAGGLE
📂 Input: /kaggle/input/all-isic-data-20240629
📂 Working: /kaggle/working

📦 Data Files:
   HDF5 (original): True
   HDF5 (256x256): True
   Metadata: True

🔧 Device: cuda
   GPU: Tesla T4
   VRAM: 15.0 GB

============================================================
📊 METADATA PREPROCESSING
============================================================
✅ Loaded: 81,722 records
✅ After filtering: 73,286 records
   - Benign: 64,047 (87.4%)
   - Malignant: 9,239 (12.6%)

✅ Images will be loaded from HDF5: image_256sq.hdf5

============================================================
✂️  CREATING SPLITS
============================================================
TRAIN: 51,300 samples
  - Benign: 44,833
  - Malignant: 6,467

VAL: 10,993 samples
  - Benign: 9,607
  - Malignant: 1,386

TEST: 10,993 samples
  - Benign: 9,607
  - Malignant: 1,386

⚖️  Class Weights:
  - Benign (0): 0.5718
  - Malignant (1): 3.9648
```

### Training Progress

```
🏗️  Creating model: vit_small_patch16_224
✅ Model created

📦 Dataloaders ready:
   Train: 1603 batches
   Val: 172 batches

============================================================
EPOCH 1/5
============================================================
Epoch 1/5 [TRAIN]: 100%|██████████| 1603/1603 [08:32<00:00, loss: 0.3245]
Epoch 1/5 [VAL]: 100%|██████████| 172/172 [01:12<00:00, loss: 0.2891]

📊 Epoch 1 Results:
   Train Loss: 0.3245
   Val Loss: 0.2891
   Val Accuracy: 0.8234
   Val Precision: 0.5412
   Val Recall: 0.8234
   Val F1: 0.6521
   Val AUC: 0.8923

💾 Checkpoint saved: /kaggle/working/best_model.pth
🏆 New best F1: 0.6521

...

============================================================
✅ TRAINING COMPLETE!
🏆 Best Val F1: 0.6923
============================================================

⏱️  Total Time: 32.4 minutes
```

### Oluşacak Dosyalar

```
/kaggle/working/
├── best_model.pth              (~85 MB)
├── checkpoint_epoch_5.pth      (~85 MB)
└── training_history.csv        (~1 KB)
```

---

## 🎯 Beklenen Performans (5 Epoch)

| Metric | Target | Neden |
|--------|--------|-------|
| **Accuracy** | 82-85% | Class imbalance var |
| **Precision** | 50-60% | Malignant sınıfı az |
| **Recall** | 80-85% | Melanoma kaçırmamalı |
| **F1** | 60-70% | Balanced metrik |
| **AUC** | 0.88-0.92 | Genel performans |

### Mevcut Sisteminizle Karşılaştırma

| Metric | Mevcut CNN | ViT Baseline (Hedef) |
|--------|------------|----------------------|
| Accuracy | 82.31% | 82-85% |
| Precision | **47.51%** | **50-60%** ⬆️ |
| Recall | 85.95% | 80-85% |
| F1 | 61.19% | 60-70% |
| AUC | 0.9233 | 0.88-0.92 |

**Not**: Baseline düşük olabilir, SSL + Intuitor ile iyileştirilecek!

---

## 🐛 Troubleshooting

### ❌ "CUDA out of memory"

**Çözüm**: Batch size'ı azalt

```python
class Config:
    train_batch_size = 16  # 32 yerine
    val_batch_size = 32    # 64 yerine
```

### ❌ "KeyError: 'ISIC_XXXXXXX'"

Bazı isic_id'ler HDF5'te olmayabilir. Kod zaten fallback ile hallediyor (siyah görüntü). 

**Kontrol**: Console'da `⚠️  Error loading` mesajı görürsen normal.

### ❌ "OSError: Unable to open file (file signature not found)"

HDF5 dosyası bozuk veya yüklenememiş.

**Çözüm**:
1. Kaggle'da dataset'i yeniden ekle
2. Notebook'u restart et

### ⚠️ "Training çok yavaş"

**Hızlandırma**:
1. Epoch sayısını azalt: `epochs = 2`
2. Daha küçük model: `model_name = 'vit_tiny_patch16_224'`
3. num_workers = 0 (multiprocessing bazen yavaşlatabilir)

---

## 🔍 Checkpoint Kullanımı

### Checkpoint'ten Devam Etme

Eğer session timeout olursa:

```python
# main() fonksiyonunda model oluşturduktan sonra
checkpoint_path = WORK_DIR / 'checkpoint_epoch_3.pth'
if checkpoint_path.exists():
    start_epoch, metrics = load_checkpoint(model, optimizer, scheduler, checkpoint_path)
    print(f"📂 Resuming from epoch {start_epoch+1}")
    
    # Training loop'u start_epoch'tan başlat
    for epoch in range(start_epoch, cfg.epochs):
        ...
```

### Checkpoint İndirme

1. Notebook tamamlandığında
2. Sağ panel → **"Output"**
3. `best_model.pth` → **Download**
4. Lokal'e kaydet → Flask uygulamasında kullan

---

## 📈 Sonraki Adımlar

### ✅ Baseline Başarılıysa

1. **Hyperparameter tuning**:
   - Learning rate: 1e-4 → 5e-5, 2e-4
   - Epochs: 5 → 10 veya 20
   - Model: ViT-Small → ViT-Base

2. **Data augmentation iyileştirme**:
   - Daha fazla rotation
   - Color jittering ayarları
   - MixUp / CutMix

3. **Class imbalance stratejileri**:
   - Focal Loss
   - Oversampling malignant sınıfı

### 🎯 Ana Hedef: Intuitor

Baseline iyi çalıştıktan sonra:

```
✅ Phase 0: Baseline (ŞİMDİ)
    ↓
⏳ Phase 1: SSL Pre-training (DINO)
    ↓
⏳ Phase 2: Intuitor Pilot
    ↓
⏳ Phase 3: Full Intuitor
```

---

## 💡 İpuçları

### 1. İlk Çalıştırma

Quick test için:
```python
class Config:
    epochs = 1  # Sadece 1 epoch
    # Dataset'i küçült (main fonksiyonunda)
    train_df = train_df.sample(n=5000, random_state=42)
    val_df = val_df.sample(n=1000, random_state=42)
```

~10 dakikada pipeline'ın çalışıp çalışmadığını görürsün.

### 2. Wandb Logging (Opsiyonel)

Eğer Wandb kullanmak istersen:

```python
class Config:
    use_wandb = True
    
# Main başında
if cfg.use_wandb:
    import wandb
    wandb.init(project='isic-skin-cancer', name='baseline-vit-small')
```

### 3. Mixed Precision (Hızlandırma)

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

# Training loop'ta
with autocast():
    outputs = model(images)
    loss = criterion(outputs, targets)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

---

## ✅ Başarı Kontrol Listesi

Training tamamlandığında:

- [ ] Console'da hata yok
- [ ] All epochs completed (5/5)
- [ ] Val F1 > 0.60
- [ ] `best_model.pth` oluştu
- [ ] `training_history.csv` oluştu
- [ ] Output dosyalarını indirebildim

**Hepsi ✅ ise: Baseline başarılı! 🎉**

---

## 📞 Yardım

Sorun mu var?

1. **Console output'u kontrol et** (hangi satırda hata?)
2. **Session info** → Memory/GPU kullanımı
3. **Dataset görünüyor mu?** Input files check

---

**Hazırsın! Git ve çalıştır! 🚀**

```bash
Kaggle → New Notebook → Add Dataset → GPU On → Paste Code → Run All
```

**Başarılar! 💪**

