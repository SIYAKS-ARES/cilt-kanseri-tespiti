# 🧪 Ultra-Hybrid Model Test Sistemi

Bu klasör, Ultra-Hybrid Melanoma modelinin test edilmesi için gerekli tüm dosyaları içerir.

## 📁 Dosya Yapısı

```
test/
├── create_test_dataset_kaggle.py      # Test veri seti oluşturucu
├── test_ultra_hybrid_model.py         # Model test script'i ⭐
├── KAGGLE_TEST_KILAVUZU.md           # Detaylı test kılavuzu
├── KAGGLE_KULLANIM_KILAVUZU.md       # Dataset oluşturma kılavuzu
├── README_TEST.md                     # Bu dosya
└── test-isic-id/
    ├── train.csv                      # ISIC 2020 train metadata
    ├── HAM10000_metadata.csv          # HAM10000 metadata
    └── metadata.csv                   # All ISIC metadata
```

## 🎯 İki Ana Süreç

### 1️⃣ Test Veri Seti Oluşturma

**Script:** `create_test_dataset_kaggle.py`

```bash
# Kaggle'da çalıştırın
python create_test_dataset_kaggle.py
```

**Çıktılar:**
- `/kaggle/working/test_dataset/` - Test görselleri
- `/kaggle/working/test_dataset_detailed_metadata.csv` - Metadata

**Detaylar:** [KAGGLE_KULLANIM_KILAVUZU.md](KAGGLE_KULLANIM_KILAVUZU.md)

---

### 2️⃣ Model Test Etme

**Script:** `test_ultra_hybrid_model.py`

```bash
# Kaggle'da çalıştırın
python test_ultra_hybrid_model.py
```

**Çıktılar:**
- `test_predictions.csv` - Tahminler
- `test_metrics.csv` - Metrikler
- `confusion_matrix.csv` - Confusion matrix
- `test_summary.txt` - Özet rapor
- 5 adet görselleştirme (PNG)

**Detaylar:** [KAGGLE_TEST_KILAVUZU.md](KAGGLE_TEST_KILAVUZU.md)

## 🚀 Hızlı Başlangıç

### Kaggle'da Tam Süreç

```python
# 1. Test veri seti oluştur
!python create_test_dataset_kaggle.py

# 2. Modeli test et
!python test_ultra_hybrid_model.py

# 3. Sonuçları görüntüle
import pandas as pd
results = pd.read_csv('/kaggle/working/test_results/test_metrics.csv')
print(results)
```

## 🏗️ Model Bilgileri

### Architecture
**Ultra-Hybrid Model** (3-Backbone Ensemble)
- `tf_efficientnet_b4_ns`
- `swin_base_patch4_window7_224_in22k`
- `convnext_base_in22k`

### Parametreler
- **Total Parameters:** ~200M
- **Image Size:** 224x224
- **Classes:** 2 (Benign vs Melanoma)
- **Dropout:** 0.5
- **Normalization:** ImageNet

### Eğitim Detayları
- **Folds:** 5-fold Cross-Validation
- **Loss:** Combined Loss (Focal + BCE)
- **Optimizer:** AdamW
- **Scheduler:** CosineAnnealingLR

## 📊 Beklenen Performans

### Test Metrikleri
| Metric | Expected Range |
|--------|---------------|
| Accuracy | 90-95% |
| AUC | 0.93-0.98 |
| Sensitivity | 88-95% |
| Specificity | 90-96% |
| F1-Score | 88-93% |

## 📋 Gereksinimler

### Kaggle Dataset'leri

**Zorunlu:**
1. ✅ `model-fold1` - Model dosyası (best_model_fold_1.pth)
2. ✅ `cilt-kanseri-egitim` - Eğitim ID'leri
3. ✅ `all-isic-data-20240629` - ISIC 2024 data

**Önerilen:**
4. ✅ `isic-2019-skin-lesion-images-for-classification`
5. ✅ `isic-challenge-dataset-2020`
6. ✅ `skin-cancer-mnist-ham10000`

### Python Kütüphaneleri

```python
# Core
torch >= 1.12.0
torchvision >= 0.13.0
timm >= 0.9.0

# Data & ML
pandas
numpy
scikit-learn
opencv-python
pillow

# Visualization
matplotlib
seaborn
tqdm
```

## 🔧 Konfigürasyon

### Test Veri Seti Boyutu

```python
# create_test_dataset_kaggle.py
config = {
    'test_size': 1000,  # Değiştirin: 100-10000
    'random_seed': 42
}
```

### Batch Size

```python
# test_ultra_hybrid_model.py
BATCH_SIZE = 32  # GPU memory'ye göre: 8, 16, 32, 64
```

## 📈 İş Akışı Diyagramı

```
┌─────────────────────────────────────────────────────────┐
│          1. VERİ SETİ HAZIRLAMA                         │
├─────────────────────────────────────────────────────────┤
│  create_test_dataset_kaggle.py                          │
│  ├─ Platform tespiti (Kaggle/Local)                     │
│  ├─ Eğitim ID'lerini yükle                             │
│  ├─ Metadata kaynaklarını yükle                        │
│  ├─ Test görsellerini bul                              │
│  ├─ Eğitim verilerini filtrele                         │
│  ├─ Rastgele seçim yap                                 │
│  └─ Metadata topla & kaydet                            │
│                                                          │
│  Output: test_dataset/ + metadata.csv                   │
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│          2. MODEL TEST                                   │
├─────────────────────────────────────────────────────────┤
│  test_ultra_hybrid_model.py                             │
│  ├─ Model architecture oluştur                         │
│  ├─ Trained weights yükle                              │
│  ├─ Test dataset oluştur                               │
│  ├─ Inference yap                                       │
│  ├─ Metrikleri hesapla                                 │
│  ├─ Görselleştirmeler oluştur                          │
│  └─ Sonuçları kaydet                                    │
│                                                          │
│  Output: CSV + TXT + PNG files                          │
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│          3. SONUÇ ANALİZİ                               │
├─────────────────────────────────────────────────────────┤
│  ├─ test_predictions.csv                                │
│  ├─ test_metrics.csv                                    │
│  ├─ confusion_matrix.csv                                │
│  ├─ test_summary.txt                                    │
│  └─ Visualizations (5 PNG)                              │
└─────────────────────────────────────────────────────────┘
```

## 🛠️ Sorun Giderme

### Hata: Model bulunamadı
```python
# Model dataset'ini kontrol edin
!ls /kaggle/input/model-fold1/
```

### Hata: Test veri seti bulunamadı
```python
# Önce test veri seti oluşturun
!python create_test_dataset_kaggle.py
```

### Hata: CUDA out of memory
```python
# Batch size'ı azaltın
BATCH_SIZE = 16  # veya 8
```

### Hata: timm modülü bulunamadı
```python
!pip install timm
```

## 📊 Örnek Çıktı

```
================================================================================
TEST COMPLETED - FINAL SUMMARY
================================================================================

🤖 MODEL INFO:
  Architecture: Ultra-Hybrid (3-backbone ensemble)
  Backbones: tf_efficientnet_b4_ns, swin_base_patch4_window7_224_in22k, ...
  Model Path: /kaggle/input/model-fold1/best_model_fold_1.pth

📊 MODEL PERFORMANCE:
  Accuracy:    93.45%
  AUC:         0.9612
  F1-Score:    91.23%
  Sensitivity: 92.34% (Melanoma detected)
  Specificity: 93.89% (Benign detected)

📁 OUTPUT FILES:
  ✓ test_predictions.csv
  ✓ test_metrics.csv
  ✓ confusion_matrix.csv
  ✓ test_summary.txt
  ✓ 5 visualization files

📍 All files saved to: /kaggle/working/test_results
================================================================================
✅ TEST SCRIPT COMPLETED SUCCESSFULLY!
================================================================================
```

## 💡 İpuçları

### 1. Test Veri Seti Boyutu
- **Hızlı test:** 100-500 görsel (~2-5 dakika)
- **Standart test:** 1000 görsel (~10 dakika)
- **Kapsamlı test:** 5000+ görsel (~40+ dakika)

### 2. GPU Optimizasyonu
- P100: BATCH_SIZE = 32
- T4: BATCH_SIZE = 24
- V100: BATCH_SIZE = 64

### 3. Sonuçları İndirme
```python
from IPython.display import FileLink
FileLink('/kaggle/working/test_results/test_predictions.csv')
```

## 📚 Dokümantasyon

| Dosya | Açıklama |
|-------|----------|
| [KAGGLE_TEST_KILAVUZU.md](KAGGLE_TEST_KILAVUZU.md) | Model test detayları |
| [KAGGLE_KULLANIM_KILAVUZU.md](KAGGLE_KULLANIM_KILAVUZU.md) | Dataset oluşturma |
| [README_KAGGLE.md](README_KAGGLE.md) | Kaggle genel bilgiler |

## 🎓 Kullanım Senaryoları

### Senaryo 1: Hızlı Performans Testi
```python
# 100 görsel ile hızlı test
config['test_size'] = 100
!python create_test_dataset_kaggle.py
!python test_ultra_hybrid_model.py
```

### Senaryo 2: Detaylı Benchmark
```python
# 5000 görsel ile kapsamlı test
config['test_size'] = 5000
!python create_test_dataset_kaggle.py
!python test_ultra_hybrid_model.py
```

### Senaryo 3: Farklı Seed'lerle Test
```python
# Farklı rastgele setler
for seed in [42, 123, 456, 789, 999]:
    config['random_seed'] = seed
    !python create_test_dataset_kaggle.py
    !python test_ultra_hybrid_model.py
```

## 🏆 Başarı Kriterleri

### ✅ Minimum Kabul Edilebilir
- Accuracy > 85%
- AUC > 0.90
- Sensitivity > 85%

### ⭐ Hedef Performans
- Accuracy > 92%
- AUC > 0.95
- Sensitivity > 90%

### 🏆 Mükemmel Performans
- Accuracy > 95%
- AUC > 0.97
- Sensitivity > 93%

## 📞 Destek

Sorun yaşarsanız:
1. Logları kontrol edin
2. Dataset path'lerini doğrulayın
3. GPU/Memory kullanımını kontrol edin

---

**Proje:** TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri  
**Versiyon:** 1.0  
**Son Güncelleme:** Ekim 2025  
**Platform:** Kaggle + Local

