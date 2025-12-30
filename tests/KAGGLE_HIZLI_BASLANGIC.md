# 🚀 Kaggle Hızlı Başlangıç Kılavuzu

Ultra-Hybrid Melanoma modelini Kaggle'da test etmek için hızlı başlangıç kılavuzu.

## ⚡ En Hızlı Yol (Tek Komut)

```python
# Kaggle notebook'unda
!python KAGGLE_FULL_PIPELINE.py
```

Bu komut:
1. ✅ Test veri seti oluşturur
2. ✅ Modeli test eder
3. ✅ Sonuçları kaydeder

**Süre:** ~20-30 dakika

---

## 📝 Adım Adım Yol

### Adım 1: Test Veri Seti Oluştur

```python
!python son-kaggle.py
```

**Çıktılar:**
- `/kaggle/working/test_dataset/` - 100,000 test görseli (veya mevcut olan kadar)
- `/kaggle/working/test_dataset_detailed_metadata.csv` - Detaylı metadata

**Süre:** ~10-15 dakika

---

### Adım 2: Modeli Test Et

```python
!python test_ultra_hybrid_model.py
```

**Çıktılar:**
- `/kaggle/working/test_results/test_predictions.csv`
- `/kaggle/working/test_results/test_metrics.csv`
- `/kaggle/working/test_results/confusion_matrix.csv`
- `/kaggle/working/test_results/test_summary.txt`
- `/kaggle/working/test_results/*.png` (5 görselleştirme)

**Süre:** ~10-15 dakika

---

## 📦 Gerekli Dosyalar

Kaggle notebook'unuza yükleyin:

1. ✅ `son-kaggle.py` - Test veri seti oluşturucu
2. ✅ `test_ultra_hybrid_model.py` - Model test script'i
3. ✅ `KAGGLE_FULL_PIPELINE.py` - (Opsiyonel) Tek komutla her şey

---

## 🗂️ Gerekli Dataset'ler

Kaggle notebook'a "Add Data" ile ekleyin:

### Zorunlu
1. ✅ `model-fold1` - Model dosyası (best_model_fold_1.pth)
2. ✅ `cilt-kanseri-egitim` - Eğitim ID'leri (train-isic-id.csv)
3. ✅ `all-isic-data-20240629` - ISIC 2024 data

### Önerilen
4. ✅ `isic-2019-skin-lesion-images-for-classification`
5. ✅ `isic-challenge-dataset-2020`
6. ✅ `skin-cancer-mnist-ham10000`

---

## 📊 Sonuçları Görüntüleme

```python
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image

# Metrikleri göster
metrics = pd.read_csv('/kaggle/working/test_results/test_metrics.csv')
print(metrics)

# Tahminleri göster
predictions = pd.read_csv('/kaggle/working/test_results/test_predictions.csv')
print(predictions.head())

# Confusion matrix'i göster
Image('/kaggle/working/test_results/confusion_matrix.png')

# ROC curve'ü göster
Image('/kaggle/working/test_results/roc_curve.png')
```

---

## 🛠️ Sorun Giderme

### Hata: "FileNotFoundError: test_dataset_detailed_metadata.csv"

**Çözüm:**
```python
# Önce test veri setini oluşturun
!python son-kaggle.py

# Sonra test edin
!python test_ultra_hybrid_model.py
```

---

### Hata: "FileNotFoundError: best_model_fold_1.pth"

**Çözüm:**
1. Model dataset'ini kontrol edin:
```python
!ls /kaggle/input/model-fold1/
```

2. Dataset adının tam olarak `model-fold1` olduğundan emin olun

---

### Hata: "CUDA out of memory"

**Çözüm:**
`test_ultra_hybrid_model.py` dosyasında batch size'ı küçültün:

```python
BATCH_SIZE = 16  # veya 8
```

---

### Hata: "No module named 'timm'"

**Çözüm:**
```python
!pip install timm
```

---

## 💡 İpuçları

### 1. Test Veri Seti Boyutu

`son-kaggle.py` dosyasında değiştirin:

```python
config = {
    'test_size': 100000,  # İstediğiniz sayı
    'random_seed': 42
}
```

**Önerilen boyutlar:**
- Hızlı test: 1,000
- Standart test: 10,000
- Kapsamlı test: 50,000
- Maksimum: 100,000

### 2. Batch Size Optimizasyonu

| GPU | Önerilen Batch Size |
|-----|---------------------|
| P100 | 32 |
| T4 | 24 |
| V100 | 64 |

### 3. Sonuçları İndirme

```python
from IPython.display import FileLink

# CSV dosyalarını indir
FileLink('/kaggle/working/test_results/test_predictions.csv')
FileLink('/kaggle/working/test_results/test_metrics.csv')

# Görselleri indir
FileLink('/kaggle/working/test_results/confusion_matrix.png')
```

---

## 📈 Beklenen Performans

| Metric | Expected Range |
|--------|----------------|
| Accuracy | 90-95% |
| AUC | 0.93-0.98 |
| Sensitivity | 88-95% |
| Specificity | 90-96% |
| F1-Score | 88-93% |

---

## 🎯 Tam Kaggle Notebook Örneği

```python
# ============================================================================
# KAGGLE NOTEBOOK - ULTRA-HYBRID MODEL TEST
# ============================================================================

# 1. Kütüphaneleri kontrol et
import sys
print(f"Python: {sys.version}")

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")

# 2. timm'i kur (gerekirse)
!pip install timm -q

# 3. Script dosyalarını kontrol et
!ls -lh *.py

# 4. Dataset'leri kontrol et
!ls /kaggle/input/

# 5. TEK KOMUTLA TEST ET (Önerilen)
!python KAGGLE_FULL_PIPELINE.py

# VEYA

# 5a. Adım adım test et
!python son-kaggle.py
!python test_ultra_hybrid_model.py

# 6. Sonuçları görüntüle
import pandas as pd
metrics = pd.read_csv('/kaggle/working/test_results/test_metrics.csv')
print("\n📊 TEST SONUÇLARI:")
print(metrics)

# 7. Confusion matrix'i göster
from IPython.display import Image
Image('/kaggle/working/test_results/confusion_matrix.png')

# 8. ROC curve'ü göster
Image('/kaggle/working/test_results/roc_curve.png')

# 9. İlk 10 tahmini göster
predictions = pd.read_csv('/kaggle/working/test_results/test_predictions.csv')
print("\n📋 İLK 10 TAHMİN:")
print(predictions.head(10))

# 10. Yanlış tahminleri analiz et
wrong = predictions[~predictions['correct']]
print(f"\n❌ Yanlış tahmin sayısı: {len(wrong)} / {len(predictions)}")
print(f"📊 Yanlış tahmin oranı: {len(wrong)/len(predictions)*100:.2f}%")
```

---

## 📚 Detaylı Dokümantasyon

- [KAGGLE_TEST_KILAVUZU.md](KAGGLE_TEST_KILAVUZU.md) - Model test detayları
- [README_TEST.md](README_TEST.md) - Genel bakış ve iş akışı

---

## ⏱️ Süre Tahminleri

| İşlem | Süre |
|-------|------|
| Test veri seti oluşturma (1K görsel) | ~2 dakika |
| Test veri seti oluşturma (10K görsel) | ~5 dakika |
| Test veri seti oluşturma (100K görsel) | ~15 dakika |
| Model test (1K görsel) | ~5 dakika |
| Model test (10K görsel) | ~15 dakika |
| Model test (100K görsel) | ~40 dakika |

---

## 🎉 Başarı Kontrolü

Test tamamlandıktan sonra şunları kontrol edin:

```python
import os

# Dosyaların oluşturulduğunu kontrol et
files_to_check = [
    '/kaggle/working/test_dataset_detailed_metadata.csv',
    '/kaggle/working/test_results/test_predictions.csv',
    '/kaggle/working/test_results/test_metrics.csv',
    '/kaggle/working/test_results/confusion_matrix.png',
    '/kaggle/working/test_results/roc_curve.png'
]

print("📋 DOSYA KONTROLÜ:")
for file in files_to_check:
    exists = "✅" if os.path.exists(file) else "❌"
    print(f"{exists} {file}")
```

---

**Son Güncelleme:** Ekim 2025  
**Platform:** Kaggle  
**Python:** 3.8+

