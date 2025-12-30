# 🧪 Ultra-Hybrid Melanoma Model - Test Sistemi

Bu klasör, Ultra-Hybrid Melanoma modelinin Kaggle'da test edilmesi için gerekli tüm dosyaları içerir.

## 🚀 Hızlı Başlangıç

### Tek Komutla Test (Önerilen)

```bash
!python KAGGLE_FULL_PIPELINE.py
```

Bu komut her şeyi otomatik yapar:
1. Test veri seti oluşturur
2. Modeli test eder
3. Sonuçları kaydeder

⏱️ **Süre:** 20-30 dakika

---

## 📁 Dosyalar

| Dosya | Açıklama | Kullanım |
|-------|----------|----------|
| `son-kaggle.py` | Test veri seti oluşturucu | `!python son-kaggle.py` |
| `test_ultra_hybrid_model.py` | Model test script'i | `!python test_ultra_hybrid_model.py` |
| `KAGGLE_FULL_PIPELINE.py` | Tam pipeline (tek komut) | `!python KAGGLE_FULL_PIPELINE.py` |
| `KAGGLE_HIZLI_BASLANGIC.md` | Hızlı başlangıç kılavuzu | Okuma |
| `KAGGLE_TEST_KILAVUZU.md` | Detaylı test kılavuzu | Okuma |
| `README_TEST.md` | Teknik dokümantasyon | Okuma |

---

## 🎯 Test Süreci

### Yöntem 1: Tek Komut (Basit)

```python
# Kaggle notebook'unda
!python KAGGLE_FULL_PIPELINE.py
```

### Yöntem 2: Adım Adım (Kontrollü)

```python
# Adım 1: Test veri seti oluştur
!python son-kaggle.py

# Adım 2: Modeli test et
!python test_ultra_hybrid_model.py
```

---

## 📦 Gereksinimler

### Kaggle Dataset'leri

**Zorunlu:**
1. ✅ `model-fold1` - Model dosyası
2. ✅ `cilt-kanseri-egitim` - Eğitim ID'leri
3. ✅ `all-isic-data-20240629` - ISIC 2024

**Önerilen:**
4. ✅ `isic-2019-skin-lesion-images-for-classification`
5. ✅ `isic-challenge-dataset-2020`
6. ✅ `skin-cancer-mnist-ham10000`

### Python Kütüphaneleri

```python
torch >= 1.12.0
timm >= 0.9.0
pandas, numpy, scikit-learn
opencv-python, pillow
matplotlib, seaborn, tqdm
```

---

## 📊 Çıktılar

### Test Veri Seti

```
/kaggle/working/
├── test_dataset/
│   ├── ISIC_xxxxxxx.jpg  (100,000 görsel)
│   └── ...
└── test_dataset_detailed_metadata.csv
```

### Test Sonuçları

```
/kaggle/working/test_results/
├── test_predictions.csv          # Her görsel için tahmin
├── test_metrics.csv               # Tüm metrikler
├── confusion_matrix.csv           # Confusion matrix
├── test_summary.txt               # Detaylı rapor
├── confusion_matrix.png           # Heatmap
├── roc_curve.png                  # ROC eğrisi
├── precision_recall_curve.png     # PR eğrisi
├── metrics_overview.png           # Metrikler bar chart
└── probability_distributions.png  # Olasılık dağılımları
```

---

## 📈 Model Bilgileri

### Architecture
**Ultra-Hybrid Model** (3-Backbone Ensemble)

```
Backbone Models:
├── tf_efficientnet_b4_ns
├── swin_base_patch4_window7_224_in22k
└── convnext_base_in22k

Fusion:
Total Features → 1024 → 512 → 2 classes [Benign, Melanoma]
```

### Parametreler
- **Total Parameters:** ~200M
- **Image Size:** 224x224
- **Dropout:** 0.5
- **Normalization:** ImageNet

---

## 📊 Beklenen Performans

| Metric | Expected | Minimum | Target | Excellent |
|--------|----------|---------|--------|-----------|
| Accuracy | 90-95% | >85% | >92% | >95% |
| AUC | 0.93-0.98 | >0.90 | >0.95 | >0.97 |
| Sensitivity | 88-95% | >85% | >90% | >93% |
| Specificity | 90-96% | >85% | >92% | >95% |
| F1-Score | 88-93% | >85% | >90% | >93% |

---

## 🛠️ Sorun Giderme

### Problem: Test veri seti bulunamadı

```python
# Çözüm: Önce test veri setini oluşturun
!python son-kaggle.py
```

### Problem: Model dosyası bulunamadı

```python
# Dataset'i kontrol edin
!ls /kaggle/input/model-fold1/
```

### Problem: CUDA out of memory

```python
# Batch size'ı küçültün
# test_ultra_hybrid_model.py içinde:
BATCH_SIZE = 16  # veya 8
```

### Problem: timm modülü bulunamadı

```python
!pip install timm
```

---

## 💡 İpuçları

### Test Veri Seti Boyutu

`son-kaggle.py` içinde ayarlayın:

```python
config = {
    'test_size': 10000,  # İstediğiniz sayı
    'random_seed': 42
}
```

**Öneriler:**
- **Hızlı test:** 1,000 görsel (~7 dakika)
- **Standart test:** 10,000 görsel (~20 dakika)
- **Kapsamlı test:** 50,000 görsel (~60 dakika)

### GPU Optimizasyonu

| GPU | Batch Size |
|-----|------------|
| P100 | 32 |
| T4 | 24 |
| V100 | 64 |

---

## 📚 Dokümantasyon

| Dosya | İçerik |
|-------|---------|
| [KAGGLE_HIZLI_BASLANGIC.md](KAGGLE_HIZLI_BASLANGIC.md) | Hızlı başlangıç rehberi |
| [KAGGLE_TEST_KILAVUZU.md](KAGGLE_TEST_KILAVUZU.md) | Detaylı test kılavuzu |
| [README_TEST.md](README_TEST.md) | Teknik dokümantasyon |
| [KAGGLE_KULLANIM_KILAVUZU.md](KAGGLE_KULLANIM_KILAVUZU.md) | Dataset oluşturma |

---

## 🎓 Örnek Kullanım

### Tam Kaggle Notebook

```python
# ===== SETUP =====
import sys
import torch
print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")

# Gerekli kütüphaneleri kur
!pip install timm -q

# ===== TEST =====
# TEK KOMUT (Önerilen)
!python KAGGLE_FULL_PIPELINE.py

# ===== SONUÇLAR =====
import pandas as pd
from IPython.display import Image

# Metrikleri göster
metrics = pd.read_csv('/kaggle/working/test_results/test_metrics.csv')
print("📊 METRIKLER:")
print(metrics)

# Confusion matrix
Image('/kaggle/working/test_results/confusion_matrix.png')

# ROC curve
Image('/kaggle/working/test_results/roc_curve.png')

# İlk tahminler
predictions = pd.read_csv('/kaggle/working/test_results/test_predictions.csv')
print("\n📋 İLK 10 TAHMİN:")
print(predictions.head(10))
```

---

## ⏱️ Süre Tahminleri

### Test Veri Seti Oluşturma

| Görsel Sayısı | Süre |
|---------------|------|
| 1,000 | ~2 dakika |
| 10,000 | ~5 dakika |
| 50,000 | ~12 dakika |
| 100,000 | ~15 dakika |

### Model Test

| Görsel Sayısı | Süre (GPU) |
|---------------|------------|
| 1,000 | ~5 dakika |
| 10,000 | ~15 dakika |
| 50,000 | ~35 dakika |
| 100,000 | ~40 dakika |

---

## 🎉 Başarı Kriterleri

### Minimum (Kabul Edilebilir)
- ✅ Accuracy > 85%
- ✅ AUC > 0.90
- ✅ Sensitivity > 85%
- ✅ Specificity > 85%

### Hedef
- ⭐ Accuracy > 92%
- ⭐ AUC > 0.95
- ⭐ Sensitivity > 90%
- ⭐ Specificity > 92%

### Mükemmel
- 🏆 Accuracy > 95%
- 🏆 AUC > 0.97
- 🏆 Sensitivity > 93%
- 🏆 Specificity > 95%

---

## 🤝 Destek

### Hata Durumunda

1. **Logları kontrol edin:** Script çıktılarını okuyun
2. **Dataset'leri doğrulayın:** Gerekli dataset'lerin yüklendiğinden emin olun
3. **Memory'yi kontrol edin:** GPU/CPU memory kullanımını izleyin
4. **Dosya yollarını kontrol edin:** Path'lerin doğru olduğundan emin olun

### Yararlı Komutlar

```python
# Dataset'leri kontrol et
!ls /kaggle/input/

# Model dosyasını kontrol et
!ls /kaggle/input/model-fold1/

# Çıktıları kontrol et
!ls -lh /kaggle/working/

# GPU memory'yi kontrol et
!nvidia-smi
```

---

## 📝 Notlar

- Bu test sistemi, `son-kaggle.py` ile oluşturulan test veri setiyle çalışmak üzere optimize edilmiştir
- Model, 95.py script'i ile eğitilen Ultra-Hybrid architecture kullanır
- Test veri seti, eğitim verilerinde olmayan görsellerden oluşturulur
- Tüm metadata bilgileri otomatik olarak toplanır ve birleştirilir

---

**Proje:** TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri  
**Model:** Ultra-Hybrid (3-Backbone Ensemble)  
**Versiyon:** 1.0  
**Platform:** Kaggle  
**Son Güncelleme:** Ekim 2025

