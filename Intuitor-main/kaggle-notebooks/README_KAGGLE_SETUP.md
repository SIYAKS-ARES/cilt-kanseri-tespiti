# 🎯 Kaggle Notebook Setup - Adım Adım Kılavuz

## 📋 Hazırladığımız Dosyalar

1. **Lokal Preprocessing Script**: `local-dev/data/preprocess_isic.py`
2. **Kaggle Baseline Notebook**: `kaggle-notebooks/00_baseline_vit_binary.py`

---

## 🚀 Kaggle'da Çalıştırma Adımları

### Adım 1: Yeni Notebook Oluştur

1. Kaggle'da [https://www.kaggle.com/code](https://www.kaggle.com/code) adresine git
2. **"New Notebook"** butonuna tıkla
3. **"Python"** seçeneğini seç (Notebook değil, Script)

### Adım 2: Dataset Ekle

1. Sağ panelde **"Add Data"** butonuna tıkla
2. Arama kutusuna `all-isic-data-20240629` yaz
3. **"tomooinubushi/all-isic-data-20240629"** dataset'ini ekle
4. ✅ Sağ panelde "Input Data" altında göreceksin

### Adım 3: GPU Aktif Et

1. Sağ panelde **"Accelerator"** bölümüne git
2. **"GPU T4 x2"** veya **"GPU P100"** seç (hangisi müsaitse)
3. ⚠️ **Önemli**: GPU olmadan çalışmaz, mutlaka aktif et!

### Adım 4: Kodu Yapıştır

1. `kaggle-notebooks/00_baseline_vit_binary.py` dosyasını aç (bu repo'da)
2. **Tüm içeriği kopyala** (Ctrl+A → Ctrl+C)
3. Kaggle notebook'a **yapıştır** (Ctrl+V)

### Adım 5: Notebook Ayarları

1. **Session Options** → **Internet**: AÇIK (pip install için gerekebilir)
2. **Persistence**: ON (checkpoint'ler kaybolmasın)

### Adım 6: Çalıştır!

1. Sağ üstte **"Save & Run All"** butonuna tıkla
2. ⏱️ **Tahmini Süre**: 30-45 dakika
3. 🎯 **Beklenen Çıktı**:
   - Train/Val/Test split sonuçları
   - Her epoch için metrics (Accuracy, F1, AUC, vb.)
   - En iyi model checkpoint'i: `best_model.pth`
   - Training history: `training_history.csv`

---

## 📊 Beklenen Sonuçlar

### Quick Baseline (5 Epoch)

Mevcut sisteminizle karşılaştırma için beklenen metrikler:

| Metrik | Baseline (Beklenen) | Mevcut Sistem | Hedef |
|--------|---------------------|---------------|-------|
| Accuracy | ~80-85% | 82.31% | >85% |
| Precision | ~50-60% | 47.51% | >60% |
| Recall | ~80-85% | 85.95% | >85% |
| F1 | ~60-70% | 61.19% | >70% |
| AUC | ~0.88-0.92 | 0.9233 | >0.93 |

### Class Distribution (İşlenmiş Veri)

```
✅ After filtering: ~73,286 records
   - Benign: ~64,047 (87%)
   - Malignant: ~9,239 (13%)

TRAIN: ~51,300 samples
VAL: ~11,000 samples  
TEST: ~11,000 samples

⚖️  Class Weights:
   - Benign (0): ~0.5718
   - Malignant (1): ~3.9167
```

---

## 🔍 Çıktıları Kontrol Etme

### 1. Training Logs

Notebook çalışırken şunları göreceksin:

```
🖥️  Environment: KAGGLE
📂 Input: /kaggle/input/all-isic-data-20240629/all-isic-data
📂 Working: /kaggle/working
🔧 Device: cuda
   GPU: Tesla T4
   VRAM: 15.0 GB

...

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
```

### 2. Output Files

Notebook tamamlandığında sağ panelde "Output" altında:

```
/kaggle/working/
├── best_model.pth              (~85 MB) ← En iyi model
├── checkpoint_epoch_5.pth      (~85 MB)
└── training_history.csv        ← Metrics
```

### 3. Checkpoint'leri İndirme

1. Sağ panelde **"Output"** sekmesine git
2. **"best_model.pth"** dosyasına tıkla
3. **"Download"** butonuna tıkla
4. Lokal'e indir → Flask uygulamasında kullan

---

## 🐛 Troubleshooting

### Hata: "CUDA out of memory"

**Çözüm**: `Config` class'ında batch size'ı azalt:

```python
class Config:
    train_batch_size = 16  # 32 yerine
    val_batch_size = 32    # 64 yerine
```

### Hata: "Image not found"

**Çözüm**: Dataset doğru eklenmiş mi kontrol et:
- Input path: `/kaggle/input/all-isic-data-20240629/all-isic-data/`
- `metadata.csv` ve image folder'ları görünüyor mu?

### Hata: "Session timeout"

Kaggle 9 saatlik limit var. Eğer zaman aşımı olursa:

1. Notebook'u **"Save Version"** ile kaydet
2. Yeni bir session başlat
3. Checkpoint'ten devam et (kod içinde checkpoint loading var)

---

## ⚡ Hızlandırma İpuçları

### 1. Daha Az Epoch

Quick test için:

```python
class Config:
    epochs = 2  # 5 yerine
```

### 2. Küçük Subset

Pilot test için sadece küçük bir subset kullan:

```python
# create_splits() fonksiyonundan sonra
train_df = train_df.sample(n=5000, random_state=42)
val_df = val_df.sample(n=1000, random_state=42)
```

### 3. Smaller Model

Daha hızlı training:

```python
class Config:
    model_name = 'vit_tiny_patch16_224'  # ViT-Small yerine
```

---

## 📈 Sonraki Adımlar

### Baseline Başarılı Olduysa ✅

1. ✅ **Preprocessing script'i test et** (ayrı notebook)
2. ✅ **SSL pre-training** başlat (DINO)
3. ✅ **Intuitor metrics** implement et
4. ✅ **Intuitor warm-up** (1k labeled + 10k unlabeled)

### Baseline'den Sonra

```
Phase 0: Baseline ✅ (ŞİMDİ)
    ↓
Phase 1: SSL Pre-training (50k unlabeled)
    ↓
Phase 2: Intuitor Pilot (1k + 10k)
    ↓
Phase 3: Full Intuitor (tüm 81k data)
```

---

## 💾 Checkpoint Kullanımı

Checkpoint'ten devam etmek için:

```python
# Model oluşturduktan sonra
checkpoint_path = WORK_DIR / 'checkpoint_epoch_3.pth'
if checkpoint_path.exists():
    start_epoch, metrics = load_checkpoint(model, optimizer, scheduler, checkpoint_path)
    print(f"Resuming from epoch {start_epoch}")
```

---

## 🎯 Başarı Kriterleri

Bu baseline ile şunları görmek istiyoruz:

1. ✅ **Pipeline çalışıyor mu?** (Veri loading, training, validation)
2. ✅ **Checkpoint sistemi çalışıyor mu?** (Model kaydediliyor mu?)
3. ✅ **Metrics makul mı?** (Random guess'ten iyi mi? ~50% accuracy üstü)
4. ✅ **Class imbalance handle ediliyor mu?** (Weighted loss çalışıyor)

**Target**: Baseline F1 > 0.60 → ✅ İlk hedef başarılı!

---

## 📞 Destek

Sorun yaşarsan:

1. Kaggle notebook çıktılarını incele (hangi satırda hata veriyor?)
2. GPU/Memory kullanımını kontrol et (sağ panelde "Session Info")
3. Dataset'in doğru yüklendiğinden emin ol

---

**Hazırsın! Kaggle'a git ve çalıştır! 🚀**

