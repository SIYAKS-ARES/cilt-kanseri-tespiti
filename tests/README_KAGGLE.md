# 🧪 Kaggle Test Veri Seti Oluşturma Sistemi

Bu klasör, Kaggle platformunda cilt kanseri modeli için test veri seti oluşturmak üzere tasarlanmış script'leri içerir.

## 📁 Dosyalar

### 1. `create_test_dataset_kaggle.py` ⭐
Ana script dosyası. Kaggle'daki tüm ISIC dataset'lerinden test veri seti oluşturur.

**Özellikler:**
- ✅ Platform otomatik tespiti (Kaggle/Local)
- ✅ 6 farklı metadata kaynağından veri toplama
- ✅ 150,000+ görselden test seti oluşturma
- ✅ Eğitim verilerini otomatik filtreleme
- ✅ Detaylı metadata CSV çıktısı

### 2. `KAGGLE_KULLANIM_KILAVUZU.md` 📖
Detaylı kullanım kılavuzu ve dokümantasyon.

## 🚀 Hızlı Başlangıç

### Kaggle'da Kullanım

1. **Dataset'leri ekleyin:**
   - `cilt-kanseri-egitim` (eğitim ID'leri)
   - `all-isic-data-20240629`
   - `isic-2019-skin-lesion-images-for-classification`
   - `isic-challenge-dataset-2020`
   - `skin-cancer-mnist-ham10000`

2. **Script'i çalıştırın:**
   ```python
   !python create_test_dataset_kaggle.py
   ```

3. **Çıktıları kullanın:**
   - Test görselleri: `/kaggle/working/test_dataset/`
   - Metadata: `/kaggle/working/test_dataset_detailed_metadata.csv`

## 📊 Veri Kaynakları

| Dataset | Görsel Sayısı | Metadata |
|---------|--------------|----------|
| All ISIC Data | 81,722 | ✅ |
| ISIC 2019 | 25,331 | ✅ |
| ISIC 2020 Train | 33,126 | ✅ |
| ISIC 2020 Test | 10,982 | ✅ |
| HAM10000 | 10,015 | ✅ |
| **TOPLAM** | **161,176** | - |

## 🎯 Kullanım Senaryoları

### 1. Model Test Veri Seti Oluşturma
```python
# 1000 görsel seç
test_size = 1000
```

### 2. Validation Set Oluşturma
```python
# 500 görsel seç
test_size = 500
```

### 3. Benchmark Dataset Oluşturma
```python
# 5000 görsel seç
test_size = 5000
```

## 📋 Metadata İçeriği

Her test görseli için toplanan bilgiler:

- **Temel Bilgiler:**
  - ISIC ID
  - Dosya adı ve yolu
  - Orijinal kaynak

- **Tıbbi Bilgiler:**
  - Tanı (diagnosis)
  - Lezyon tipi
  - Malignant/Benign sınıflandırması

- **Hasta Bilgileri:**
  - Yaş (age_approx)
  - Cinsiyet (sex)
  - Anatomik bölge (anatom_site_general)

- **Görsel Bilgileri:**
  - Piksel boyutları (pixels_x, pixels_y)
  - Görüntüleme tipi (image_type)
  - Attribution bilgileri

## 🔧 Konfigürasyon

Script içinde özelleştirebileceğiniz parametreler:

```python
config = {
    'test_size': 1000,           # Test veri seti boyutu
    'random_seed': 42,            # Tekrarlanabilirlik için seed
    'training_ids_file': '...',   # Eğitim ID dosyası
    'metadata_file': '...'        # Çıktı metadata dosyası
}
```

## 📈 Performans

- **İşlem Süresi:** ~5-10 dakika (1000 görsel için)
- **RAM Kullanımı:** ~2-4 GB
- **Disk Kullanımı:** ~500 MB (1000 görsel için)

## 💡 Öneriler

### Test Veri Seti Boyutu
- **Hızlı test:** 100-500 görsel
- **Standart test:** 1000-2000 görsel
- **Kapsamlı test:** 5000+ görsel

### Rastgele Seed
- Aynı test setini tekrar oluşturmak için aynı seed kullanın
- Farklı test setleri için seed değiştirin

### Metadata Kullanımı
- Tanı dağılımını analiz edin
- Yaş ve cinsiyet dengesini kontrol edin
- Eksik verileri tespit edin

## 🛠️ Sorun Giderme

### "Dataset bulunamadı" hatası
```python
# Dataset'lerin yüklendiğini kontrol edin
!ls /kaggle/input/
```

### "Memory hatası"
```python
# Test boyutunu azaltın
test_size = 500
```

### "Görsel bulunamadı" hatası
```python
# Görsel klasörlerini kontrol edin
!ls /kaggle/input/all-isic-data-20240629/images/ | head -10
```

## 📊 Örnek Çıktı

```
================================================================================
🧪 CİLT KANSERİ MODELİ - KAGGLE TEST VERİ SETİ OLUŞTURMA ARACI
================================================================================
🖥️  Platform tespit edildi: KAGGLE
📁 Çalışma dizini: /kaggle/working
📁 Input dizini: /kaggle/input
📁 Output dizini: /kaggle/working/test_dataset

📚 Eğitim ISIC ID'leri yükleniyor...
   ✅ 81,724 eğitim ISIC ID yüklendi

📊 Metadata kaynakları yükleniyor...
   ✅ all_isic_metadata: 81,722 kayıt yüklendi
   ✅ isic2019_metadata: 25,331 kayıt yüklendi
   ✅ isic2020_train: 33,126 kayıt yüklendi
   ✅ ham10000: 10,015 kayıt yüklendi

🔍 Test görselleri aranıyor...
   📊 Toplam 89,486 test görseli bulundu

🎲 Test veri seti oluşturuluyor...
   ✅ 1,000 görsel başarıyla işlendi

📋 Test metadata oluşturuluyor...
   ✅ Metadata kaydedildi: 1,000 kayıt
   📊 Toplam sütun sayısı: 47

🎉 Kaggle test veri seti başarıyla oluşturuldu!
```

## 📚 Ek Kaynaklar

- [KAGGLE_KULLANIM_KILAVUZU.md](KAGGLE_KULLANIM_KILAVUZU.md) - Detaylı dokümantasyon
- [ISIC Archive](https://www.isic-archive.com/) - ISIC veri seti hakkında
- [Kaggle ISIC Datasets](https://www.kaggle.com/datasets?search=isic) - Mevcut dataset'ler

## 🤝 Katkıda Bulunma

Script'i geliştirmek için:
1. Yeni metadata kaynakları ekleyin
2. Performans optimizasyonları yapın
3. Hata yönetimini iyileştirin

## 📝 Lisans

Bu proje TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri kapsamında geliştirilmiştir.

---

**Son Güncelleme:** Ekim 2025
**Platform:** Kaggle + Local
**Python:** 3.8+

