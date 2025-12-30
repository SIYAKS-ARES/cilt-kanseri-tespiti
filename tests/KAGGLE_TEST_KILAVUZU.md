# 🧪 Ultra-Hybrid Model Test Kılavuzu (Kaggle)

Bu kılavuz, Kaggle'da Ultra-Hybrid Melanoma modeli için test sürecini açıklar.

## 📋 Gerekli Dosyalar

### 1. **Model Dosyası**
- **Dosya:** `best_model_fold_1.pth`
- **Konum:** `/kaggle/input/model-fold1/best_model_fold_1.pth`
- **Boyut:** ~1.5 GB
- **Dataset Adı:** `model-fold1` (Kaggle'a yüklemeniz gerekir)

### 2. **Test Veri Seti**
`create_test_dataset_kaggle.py` ile oluşturulmuş:
- **Test Görselleri:** `/kaggle/working/test_dataset/`
- **Metadata:** `/kaggle/working/test_dataset_detailed_metadata.csv`

### 3. **Test Script'i**
- **Dosya:** `test_ultra_hybrid_model.py`
- **Konum:** Kaggle notebook'a yükleyin

## 🏗️ Model Architecture

### Ultra-Hybrid Model (3-Backbone Ensemble)

```python
Backbone Models:
├── tf_efficientnet_b4_ns
├── swin_base_patch4_window7_224_in22k
└── convnext_base_in22k

Feature Fusion:
├── Total Features → Linear(1024) → BatchNorm → ReLU → Dropout(0.5)
├── Linear(512) → BatchNorm → ReLU → Dropout(0.35)
└── Linear(2) → Softmax [Benign, Melanoma]
```

**Parametreler:** ~200M
**Image Size:** 224x224
**Normalization:** ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

## 🚀 Adım Adım Kullanım

### Adım 1: Model Dataset'ini Oluşturun

1. Kaggle'a gidin ve yeni dataset oluşturun
2. `best_model_fold_1.pth` dosyasını yükleyin
3. Dataset adını `model-fold1` yapın
4. Publish edin

### Adım 2: Test Veri Setini Oluşturun

```python
# Kaggle notebook'unda
!python create_test_dataset_kaggle.py
```

Bu komut şunları oluşturur:
- `/kaggle/working/test_dataset/` (görsel dosyaları)
- `/kaggle/working/test_dataset_detailed_metadata.csv` (metadata)

### Adım 3: Gerekli Dataset'leri Ekleyin

Kaggle notebook'unda "Add Data" ile ekleyin:

1. ✅ `model-fold1` (model dosyanız)
2. ✅ `cilt-kanseri-egitim` (train-isic-id.csv)
3. ✅ `all-isic-data-20240629`
4. ✅ `isic-2019-skin-lesion-images-for-classification`
5. ✅ `isic-challenge-dataset-2020`
6. ✅ `skin-cancer-mnist-ham10000`

### Adım 4: Test Script'ini Çalıştırın

```python
# Kaggle notebook'unda
!python test_ultra_hybrid_model.py
```

## 📊 Beklenen Çıktılar

### 1. CSV Dosyaları

#### `test_predictions.csv`
```csv
isic_id,filename,true_class,predicted_class,melanoma_probability,benign_probability,correct
ISIC_0000001,ISIC_0000001.jpg,benign,benign,0.0234,0.9766,True
ISIC_0000002,ISIC_0000002.jpg,melanoma,melanoma,0.8923,0.1077,True
...
```

#### `test_metrics.csv`
```csv
Metric,Value,Percentage
Accuracy,0.9234,92.34%
Precision,0.8756,87.56%
Recall,0.9012,90.12%
F1-Score,0.8882,88.82%
AUC,0.9456,94.56%
Sensitivity,0.9012,90.12%
Specificity,0.9234,92.34%
```

#### `confusion_matrix.csv`
```csv
,Predicted_Benign,Predicted_Melanoma
True_Benign,450,35
True_Melanoma,42,473
```

### 2. Text Dosyası

#### `test_summary.txt`
Detaylı test raporu içerir.

### 3. Görselleştirmeler

- ✅ `confusion_matrix.png` - Confusion matrix heatmap
- ✅ `roc_curve.png` - ROC eğrisi
- ✅ `precision_recall_curve.png` - PR eğrisi
- ✅ `metrics_overview.png` - Metrikler bar chart
- ✅ `probability_distributions.png` - Olasılık dağılımları

## 🔧 Konfigürasyon

Script içinde değiştirilebilir parametreler:

```python
# Model paths
MODEL_PATH = '/kaggle/input/model-fold1/best_model_fold_1.pth'
TEST_IMAGES_DIR = '/kaggle/working/test_dataset'
TEST_METADATA_CSV = '/kaggle/working/test_dataset_detailed_metadata.csv'

# Test config
BATCH_SIZE = 32  # GPU memory'ye göre ayarlayın
NUM_WORKERS = 2  # CPU'ya göre ayarlayın
```

## 📈 Performans Metrikleri

### Beklenen Metrikler (Validation'dan)

- **Accuracy:** 90-95%
- **AUC:** 0.93-0.98
- **F1-Score:** 88-93%
- **Sensitivity:** 88-95% (Melanoma detection)
- **Specificity:** 90-96% (Benign detection)

### Metrik Açıklamaları

- **Accuracy:** Genel doğruluk
- **Precision:** Melanoma dediğinde ne kadar doğru
- **Recall/Sensitivity:** Melanoma'ların kaçını yakaladı
- **Specificity:** Benign'lerin kaçını doğru tespit etti
- **AUC:** Model ayırt etme gücü (1.0 mükemmel)
- **F1-Score:** Precision ve Recall'un dengesi

## 🛠️ Sorun Giderme

### Problem 1: Model dosyası bulunamadı

```bash
FileNotFoundError: Model not found: /kaggle/input/model-fold1/best_model_fold_1.pth
```

**Çözüm:**
```python
# Model dataset'ini kontrol edin
!ls /kaggle/input/model-fold1/

# Dataset adını kontrol edin
# Kaggle'da dataset adı tam olarak "model-fold1" olmalı
```

### Problem 2: Test veri seti bulunamadı

```bash
FileNotFoundError: test_dataset_detailed_metadata.csv not found
```

**Çözüm:**
```python
# Önce test veri setini oluşturun
!python create_test_dataset_kaggle.py

# Sonra test edin
!python test_ultra_hybrid_model.py
```

### Problem 3: CUDA Out of Memory

```bash
RuntimeError: CUDA out of memory
```

**Çözüm:**
```python
# Batch size'ı küçültün
BATCH_SIZE = 16  # veya 8
```

### Problem 4: timm modelleri bulunamadı

```bash
ImportError: No module named 'timm'
```

**Çözüm:**
```python
# Notebook'ta çalıştırın
!pip install timm
```

### Problem 5: Label bilgisi eksik

```bash
Warning: No diagnosis information found
```

**Çözüm:**
- Bu normal, bazı görsellerde tanı bilgisi olmayabilir
- Script otomatik olarak tanı bilgisi olan görselleri filtreleyecek

## 💡 İpuçları

### 1. GPU Kullanımı

```python
# GPU memory'yi kontrol edin
nvidia-smi

# Memory temizleme
import torch
torch.cuda.empty_cache()
```

### 2. Batch Size Optimizasyonu

| GPU Memory | Önerilen Batch Size |
|------------|---------------------|
| 8 GB       | 8-16                |
| 16 GB      | 16-32               |
| 24 GB      | 32-64               |

### 3. Test Süresi

- **1000 görsel:** ~5-10 dakika (GPU)
- **5000 görsel:** ~20-40 dakika (GPU)
- **10000 görsel:** ~40-80 dakika (GPU)

### 4. Sonuçları İndirme

```python
from IPython.display import FileLink

# Tüm sonuçları indir
FileLink('/kaggle/working/test_results/test_predictions.csv')
FileLink('/kaggle/working/test_results/test_metrics.csv')
```

## 📊 Sonuçları Analiz Etme

### 1. En İyi/En Kötü Tahminler

```python
import pandas as pd

df = pd.read_csv('/kaggle/working/test_results/test_predictions.csv')

# En güvenli melanoma tahminleri
melanoma_pred = df[df['predicted_class'] == 'melanoma'].nlargest(10, 'melanoma_probability')
print(melanoma_pred[['isic_id', 'melanoma_probability', 'true_class']])

# Yanlış tahminler
wrong = df[~df['correct']]
print(f"Yanlış tahmin: {len(wrong)} / {len(df)}")
```

### 2. Threshold Analizi

```python
import numpy as np

# Farklı threshold'lar dene
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

for t in thresholds:
    preds = (df['melanoma_probability'] > t).astype(int)
    acc = (preds == df['true_label']).mean()
    print(f"Threshold {t:.1f}: Accuracy {acc*100:.2f}%")
```

### 3. Kategori Bazlı Performans

```python
# Diagnosis kategorilerine göre performans
if 'all_isic_metadata_diagnosis' in df.columns:
    for diagnosis in df['all_isic_metadata_diagnosis'].unique():
        subset = df[df['all_isic_metadata_diagnosis'] == diagnosis]
        acc = subset['correct'].mean()
        print(f"{diagnosis}: {acc*100:.1f}% ({len(subset)} samples)")
```

## 🎯 Başarı Kriterleri

### Minimum Kabul Edilebilir

- ✅ Accuracy > 85%
- ✅ AUC > 0.90
- ✅ Sensitivity > 85%
- ✅ Specificity > 85%

### Hedef Performans

- ⭐ Accuracy > 92%
- ⭐ AUC > 0.95
- ⭐ Sensitivity > 90%
- ⭐ Specificity > 92%

### Mükemmel Performans

- 🏆 Accuracy > 95%
- 🏆 AUC > 0.97
- 🏆 Sensitivity > 93%
- 🏆 Specificity > 95%

## 📚 Ek Kaynaklar

- [Ultra-Hybrid Model Architecture](../mete/model/model-v.02/95.py)
- [Test Dataset Creator](create_test_dataset_kaggle.py)
- [ISIC Archive](https://www.isic-archive.com/)

## 🤝 Destek

Test ile ilgili sorunlarınız için:
1. Output loglarını kontrol edin
2. GPU/CPU memory'yi kontrol edin
3. Dataset path'lerini doğrulayın

---

**Not:** Bu test script'i, `create_test_dataset_kaggle.py` ile oluşturulan test veri setiyle çalışmak üzere optimize edilmiştir.

**Versiyon:** 1.0
**Son Güncelleme:** Ekim 2025
**Platform:** Kaggle

