# 🧪 Kaggle Test Veri Seti Oluşturma Kılavuzu

Bu kılavuz, Kaggle platformunda cilt kanseri modeli için test veri seti oluşturma sürecini açıklar.

## 📋 İçindekiler

1. [Gerekli Dataset'ler](#gerekli-datasetler)
2. [Kurulum](#kurulum)
3. [Kullanım](#kullanım)
4. [Çıktılar](#çıktılar)
5. [Sorun Giderme](#sorun-giderme)

## 🎯 Gerekli Dataset'ler

Kaggle'da aşağıdaki dataset'leri notebook'unuza eklemeniz gerekir:

### 1. **Eğitim ID Dataset'i** (Zorunlu)
- **Dataset Adı:** `cilt-kanseri-egitim`
- **Dosya:** `train-isic-id.csv`
- **Açıklama:** Modelinizin eğitiminde kullandığı ISIC ID'leri içerir
- **Boyut:** ~1 MB

### 2. **All ISIC Data** (Önerilen)
- **Kaggle Linki:** `all-isic-data-20240629`
- **Dosyalar:** 
  - `images/` klasörü (81,722 görsel)
  - `metadata.csv` (15.14 MB)
- **Toplam Boyut:** ~40 GB

### 3. **ISIC 2019** (Önerilen)
- **Kaggle Linki:** `isic-2019-skin-lesion-images-for-classification`
- **Dosyalar:**
  - Kategori klasörleri (AK, BCC, BKL, DF, MEL, NV, SCC, VASC)
  - `ISIC_2019_Training_Metadata.csv`
  - `ISIC_2019_Training_GroundTruth.csv`
- **Toplam:** 25,331 görsel

### 4. **ISIC 2020** (Önerilen)
- **Kaggle Linki:** `isic-challenge-dataset-2020`
- **Dosyalar:**
  - `ISIC_2020_Dataset/train/` (33,126 görsel)
  - `ISIC_2020_Dataset/test/` (10,982 görsel)
  - `ISIC_2020_Train_Metadata.csv`
  - `ISIC_2020_Test_Metadata.csv`

### 5. **HAM10000** (Önerilen)
- **Kaggle Linki:** `skin-cancer-mnist-ham10000`
- **Dosyalar:**
  - `HAM10000_images_part_1/` (5,000 görsel)
  - `HAM10000_images_part_2/` (5,015 görsel)
  - `HAM10000_metadata.csv`

### 6. **Diğer Dataset'ler** (Opsiyonel)
- `skin-lesion-analysis-toward-melanoma-detection`
- `skin-cancer9-classesisic`
- `skin-cancer-isic-2019-2020-malignant-or-benign`

## 🚀 Kurulum

### 1. Yeni Kaggle Notebook Oluşturun

```python
# Kaggle notebook'unda
import sys
print(f"Python version: {sys.version}")
```

### 2. Dataset'leri Ekleyin

Notebook sağ panelinde "Add Data" butonuna tıklayın ve yukarıdaki dataset'leri ekleyin.

### 3. Script'i Yükleyin

```python
# Script dosyasını notebook'a yükleyin veya kopyalayın
!ls /kaggle/input/
```

## 💻 Kullanım

### Temel Kullanım

```python
# Script'i çalıştır
!python create_test_dataset_kaggle.py
```

### Özelleştirilmiş Kullanım

Script içindeki konfigürasyonu değiştirebilirsiniz:

```python
config = {
    'training_ids_file': '/kaggle/input/cilt-kanseri-egitim/train-isic-id.csv',
    'test_size': 1000,        # Test veri seti boyutu
    'random_seed': 42,        # Rastgele seed (tekrarlanabilirlik için)
    'metadata_file': '/kaggle/working/test_dataset_detailed_metadata.csv'
}
```

## 📊 Çıktılar

### 1. Test Görselleri
```
/kaggle/working/test_dataset/
├── ISIC_1234567.jpg
├── ISIC_2345678.jpg
└── ...
```

### 2. Detaylı Metadata CSV
```
/kaggle/working/test_dataset_detailed_metadata.csv
```

Bu dosya şu bilgileri içerir:
- `isic_id`: ISIC görsel ID'si
- `filename`: Dosya adı
- `test_path`: Test klasöründeki yol
- `all_isic_metadata_*`: All ISIC dataset'inden gelen tüm metadata
- `isic2019_metadata_*`: ISIC 2019 metadata
- `isic2019_groundtruth_*`: ISIC 2019 ground truth (tanı bilgileri)
- `isic2020_train_*`: ISIC 2020 train metadata
- `isic2020_test_*`: ISIC 2020 test metadata
- `ham10000_*`: HAM10000 metadata

### Metadata Sütunları (Örnek)

```csv
isic_id,filename,test_path,all_isic_metadata_attribution,all_isic_metadata_age_approx,all_isic_metadata_sex,all_isic_metadata_diagnosis,isic2019_metadata_lesion_type,ham10000_dx,...
```

## 🔍 Script Nasıl Çalışır?

### 1. Platform Tespiti
```python
platform = detect_platform()  # "kaggle" veya "local"
```

### 2. Eğitim ID'lerini Yükleme
```python
training_ids = load_training_isic_ids('/kaggle/input/cilt-kanseri-egitim/train-isic-id.csv')
```

### 3. Metadata Kaynaklarını Yükleme
- All ISIC metadata
- ISIC 2019 metadata ve groundtruth
- ISIC 2020 train/test metadata
- HAM10000 metadata

### 4. Test Görsellerini Bulma
Script şu klasörleri tarar:
- `/kaggle/input/all-isic-data-20240629/images/`
- `/kaggle/input/isic-2019-skin-lesion-images-for-classification/*/`
- `/kaggle/input/isic-challenge-dataset-2020/ISIC_2020_Dataset/train/`
- `/kaggle/input/isic-challenge-dataset-2020/ISIC_2020_Dataset/test/`
- `/kaggle/input/skin-cancer-mnist-ham10000/HAM10000_images_part_*/`

### 5. Eğitim Verilerini Filtreleme
Eğitim verilerinde bulunan ISIC ID'leri test setinden çıkarır.

### 6. Rastgele Seçim
Belirtilen sayıda (varsayılan: 1000) görsel rastgele seçer.

### 7. Metadata Toplama
Her görsel için tüm metadata kaynaklarından bilgileri toplar.

### 8. Dosyaları Kopyalama
Seçilen görselleri `/kaggle/working/test_dataset/` klasörüne kopyalar.

## 📈 İstatistikler

Script çalıştığında şu istatistikleri gösterir:

```
📊 KAGGLE TEST VERİ SETİ OLUŞTURMA RAPORU
============================================================
🖥️  Platform: KAGGLE
✅ Eğitim verilerinde 81,724 ISIC ID
✅ 89,486 kullanılabilir test görseli
✅ 1,000 görsel test veri setine eklendi
📁 Test veri seti: /kaggle/working/test_dataset/
📋 Detaylı metadata: /kaggle/working/test_dataset_detailed_metadata.csv
🎲 Rastgele seed: 42
```

## 🛠️ Sorun Giderme

### Problem: "Eğitim ID dosyası bulunamadı"

**Çözüm:**
```python
# Dataset'in doğru eklendiğini kontrol edin
!ls /kaggle/input/cilt-kanseri-egitim/
```

### Problem: "Hiç metadata kaynağı bulunamadı"

**Çözüm:**
```python
# Metadata dosyalarının varlığını kontrol edin
!ls /kaggle/input/all-isic-data-20240629/metadata.csv
!ls /kaggle/input/skin-cancer-mnist-ham10000/HAM10000_metadata.csv
```

### Problem: "Test için kullanılabilir görsel bulunamadı"

**Çözüm:**
```python
# Görsel klasörlerinin varlığını kontrol edin
!ls /kaggle/input/all-isic-data-20240629/images/ | head -10
!ls /kaggle/input/isic-2019-skin-lesion-images-for-classification/MEL/ | head -10
```

### Problem: "Memory hatası"

**Çözüm:**
- Test veri seti boyutunu azaltın: `test_size = 500`
- Daha az metadata kaynağı kullanın
- Kaggle accelerator'ı GPU/TPU olarak ayarlayın

## 💡 İpuçları

### 1. Test Veri Seti Boyutu
- Küçük testler için: `test_size = 100`
- Orta ölçekli testler için: `test_size = 1000`
- Büyük testler için: `test_size = 5000`

### 2. Rastgele Seed
- Aynı test setini tekrar oluşturmak için aynı seed'i kullanın
- Farklı test setleri için farklı seed'ler deneyin

### 3. Metadata Kullanımı
CSV dosyasındaki metadata bilgilerini şu şekilde kullanabilirsiniz:

```python
import pandas as pd

# Metadata'yı yükle
df = pd.read_csv('/kaggle/working/test_dataset_detailed_metadata.csv')

# Diagnosis bilgilerini kontrol et
print(df['all_isic_metadata_diagnosis'].value_counts())

# Yaş dağılımını görüntüle
print(df['all_isic_metadata_age_approx'].describe())

# Cinsiyet dağılımını görüntüle
print(df['all_isic_metadata_sex'].value_counts())
```

### 4. Dosyaları İndirme

```python
# Kaggle'da oluşturulan dosyaları indirin
from IPython.display import FileLink, FileLinks

# Tüm test dosyalarını görüntüle
FileLinks('/kaggle/working/test_dataset')

# Metadata dosyasını indir
FileLink('/kaggle/working/test_dataset_detailed_metadata.csv')
```

## 🎯 Model Test Örneği

Test veri setiyle modelinizi test etmek için:

```python
import torch
from torchvision import transforms
from PIL import Image
import pandas as pd

# Model yükle
model = torch.load('your_model.pth')
model.eval()

# Transform tanımla
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Metadata yükle
df = pd.read_csv('/kaggle/working/test_dataset_detailed_metadata.csv')

# Test et
results = []
for idx, row in df.iterrows():
    img_path = row['test_path']
    image = Image.open(img_path)
    image = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        output = model(image)
        prediction = torch.argmax(output, dim=1).item()
    
    results.append({
        'isic_id': row['isic_id'],
        'prediction': prediction,
        'actual': row['all_isic_metadata_diagnosis']
    })

# Sonuçları kaydet
results_df = pd.DataFrame(results)
results_df.to_csv('/kaggle/working/test_results.csv', index=False)
```

## 📞 Destek

Herhangi bir sorunla karşılaşırsanız:
1. Script loglarını kontrol edin
2. Dataset'lerin doğru yüklendiğini doğrulayın
3. Kaggle notebook'un yeterli RAM'e sahip olduğundan emin olun

## 📚 Kaynaklar

- [ISIC Archive](https://www.isic-archive.com/)
- [Kaggle ISIC Datasets](https://www.kaggle.com/datasets?search=isic)
- [HAM10000 Dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)

---

**Not:** Bu script Kaggle platformuna özel olarak optimize edilmiştir ve local ortamlarda da çalışabilir.

