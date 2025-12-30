#!/usr/bin/env python3
"""
Kaggle Test Veri Seti Oluşturma Scripti
Bu script Kaggle platformunda çalışacak şekilde optimize edilmiştir.
Rastgele ISIC görselleri içeren veri setlerinden,
eğitim verilerinde bulunan ID'leri çıkararak yeni test veri seti oluşturur.
Test veri seti için tüm metadata bilgileri mevcut CSV dosyalarından çekilir.
"""

import pandas as pd
import os
import random
from pathlib import Path
import shutil
from typing import Set, List, Tuple, Dict, Optional

def detect_platform():
    """
    Platform tespiti yapar (Kaggle vs Local)
    
    Returns:
        Platform bilgisi
    """
    if os.path.exists("/kaggle/input"):
        return "kaggle"
    else:
        return "local"

def get_platform_paths(platform: str) -> Dict[str, str]:
    """
    Platform bazında dosya yollarını döndürür.
    
    Args:
        platform: Platform türü ('kaggle' veya 'local')
        
    Returns:
        Dosya yolları sözlüğü
    """
    if platform == "kaggle":
        return {
            'input_dir': '/kaggle/input',
            'working_dir': '/kaggle/working',
            'output_dir': '/kaggle/working/test_dataset',
            'metadata_file': '/kaggle/working/test_dataset_detailed_metadata.csv'
        }
    else:
        return {
            'input_dir': 'test/test-isic-id',
            'working_dir': '.',
            'output_dir': 'test_dataset',
            'metadata_file': 'test_dataset_detailed_metadata.csv'
        }

def load_training_isic_ids(training_ids_file: str) -> Set[str]:
    """
    Eğitim verilerindeki ISIC ID'leri yükler.
    
    Args:
        training_ids_file: Eğitim ISIC ID'lerini içeren CSV dosyası
        
    Returns:
        Eğitim verilerindeki ISIC ID'lerinin set'i
    """
    print(f"📚 Eğitim ISIC ID'leri yükleniyor: {training_ids_file}")
    
    if not os.path.exists(training_ids_file):
        raise FileNotFoundError(f"Eğitim ID dosyası bulunamadı: {training_ids_file}")
    
    df = pd.read_csv(training_ids_file)
    training_ids = set(df['isic_id'].tolist())
    
    print(f"   ✅ {len(training_ids)} eğitim ISIC ID yüklendi")
    return training_ids

def load_metadata_sources(platform: str, paths: Dict[str, str]) -> Dict[str, pd.DataFrame]:
    """
    Tüm metadata kaynaklarını yükler.
    Kaggle ve local platformlar için optimize edilmiştir.
    
    Args:
        platform: Platform türü
        paths: Platform dosya yolları
        
    Returns:
        Kaynak ismi ve DataFrame'lerin sözlüğü
    """
    print("📊 Metadata kaynakları yükleniyor...")
    
    metadata_sources = {}
    
    # Platform bazında dosya yolları
    if platform == "kaggle":
        # Kaggle'daki gerçek veri seti yapısına göre
        metadata_files = {
            'all_isic_metadata': {
                'file': '/kaggle/input/all-isic-data-20240629/metadata.csv',
                'id_column': 'isic_id'
            },
            'isic2019_metadata': {
                'file': '/kaggle/input/isic-2019-skin-lesion-images-for-classification/ISIC_2019_Training_Metadata.csv',
                'id_column': 'image'
            },
            'isic2019_groundtruth': {
                'file': '/kaggle/input/isic-2019-skin-lesion-images-for-classification/ISIC_2019_Training_GroundTruth.csv',
                'id_column': 'image'
            },
            'isic2020_train': {
                'file': '/kaggle/input/isic-challenge-dataset-2020/ISIC_2020_Dataset/ISIC_2020_Train_Metadata.csv',
                'id_column': 'image_name'
            },
            'isic2020_test': {
                'file': '/kaggle/input/isic-challenge-dataset-2020/ISIC_2020_Dataset/ISIC_2020_Test_Metadata.csv',
                'id_column': 'image_name'
            },
            'ham10000': {
                'file': '/kaggle/input/skin-cancer-mnist-ham10000/HAM10000_metadata.csv', 
                'id_column': 'image_id'
            }
        }
    else:
        # Local platform için
        metadata_files = {
            'train': {
                'file': f"{paths['input_dir']}/train.csv",
                'id_column': 'image_name'
            },
            'ham10000': {
                'file': f"{paths['input_dir']}/HAM10000_metadata.csv", 
                'id_column': 'image_id'
            },
            'metadata': {
                'file': f"{paths['input_dir']}/metadata.csv",
                'id_column': 'isic_id'
            }
        }
    
    for source_name, config in metadata_files.items():
        file_path = config['file']
        id_column = config['id_column']
        
        if os.path.exists(file_path):
            try:
                print(f"   📂 {source_name} dosyası yükleniyor: {file_path}")
                df = pd.read_csv(file_path)
                metadata_sources[source_name] = {
                    'df': df,
                    'id_column': id_column
                }
                print(f"   ✅ {source_name}: {len(df)} kayıt yüklendi")
            except Exception as e:
                print(f"   ❌ {source_name}: Hata - {str(e)}")
        else:
            print(f"   ⚠️  {source_name}: Dosya bulunamadı - {file_path}")
    
    return metadata_sources

def find_available_test_images(platform: str, paths: Dict[str, str], training_ids: Set[str]) -> List[str]:
    """
    Test için kullanılabilecek görselleri bulur (eğitim verilerinde olmayan).
    Kaggle ve local platformlar için optimize edilmiştir.
    
    Args:
        platform: Platform türü
        paths: Platform dosya yolları
        training_ids: Eğitim verilerindeki ISIC ID'ler
        
    Returns:
        Test için kullanılabilecek görsel dosya isimleri
    """
    print("🔍 Test görselleri aranıyor...")
    
    available_images = []
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # Platform bazında arama klasörleri
    if platform == "kaggle":
        # Kaggle'daki gerçek veri seti yapısına göre
        search_dirs = [
            # All ISIC Data
            '/kaggle/input/all-isic-data-20240629/images',
            # ISIC 2019 - Kategorilere göre ayrılmış
            '/kaggle/input/isic-2019-skin-lesion-images-for-classification/AK',
            '/kaggle/input/isic-2019-skin-lesion-images-for-classification/BCC',
            '/kaggle/input/isic-2019-skin-lesion-images-for-classification/BKL',
            '/kaggle/input/isic-2019-skin-lesion-images-for-classification/DF',
            '/kaggle/input/isic-2019-skin-lesion-images-for-classification/MEL',
            '/kaggle/input/isic-2019-skin-lesion-images-for-classification/NV',
            '/kaggle/input/isic-2019-skin-lesion-images-for-classification/SCC',
            '/kaggle/input/isic-2019-skin-lesion-images-for-classification/VASC',
            # ISIC 2020
            '/kaggle/input/isic-challenge-dataset-2020/ISIC_2020_Dataset/train',
            '/kaggle/input/isic-challenge-dataset-2020/ISIC_2020_Dataset/test',
            # HAM10000
            '/kaggle/input/skin-cancer-mnist-ham10000/HAM10000_images_part_1',
            '/kaggle/input/skin-cancer-mnist-ham10000/HAM10000_images_part_2',
            '/kaggle/input/skin-cancer-mnist-ham10000/ham10000_images_part_1',
            '/kaggle/input/skin-cancer-mnist-ham10000/ham10000_images_part_2',
            # Diğer veri setleri
            '/kaggle/input/skin-lesion-analysis-toward-melanoma-detection/skin-lesions/train',
            '/kaggle/input/skin-lesion-analysis-toward-melanoma-detection/skin-lesions/test',
            '/kaggle/input/skin-lesion-analysis-toward-melanoma-detection/skin-lesions/valid',
            '/kaggle/input/skin-cancer9-classesisic/Skin cancer ISIC The International Skin Imaging Collaboration/Train',
            '/kaggle/input/skin-cancer9-classesisic/Skin cancer ISIC The International Skin Imaging Collaboration/Test'
        ]
    else:
        search_dirs = [
            paths['input_dir'],
            'uploads',
            'static',
            'test'
        ]
    
    # Her arama klasörünü tara
    for search_dir in search_dirs:
        if os.path.exists(search_dir):
            print(f"   📁 Taranıyor: {search_dir}")
            found_count = 0
            
            # Klasördeki tüm dosyaları tara (sadece doğrudan içerik, alt klasörler yok)
            try:
                for file_path in Path(search_dir).glob('*'):
                    if file_path.is_file() and file_path.suffix.lower() in image_extensions:
                        # Dosya isminden ISIC ID'yi çıkar
                        filename = file_path.stem  # Uzantı olmadan dosya ismi
                        
                        # _downsampled gibi ekleri çıkar
                        filename = filename.replace('_downsampled', '')
                        
                        # ISIC_xxxxxxxx formatında ID'yi bul
                        if filename.startswith('ISIC_'):
                            isic_id = filename
                        else:
                            # Dosya isminde ISIC_ ile başlayan kısmı bul
                            parts = filename.split('_')
                            if len(parts) >= 2 and parts[0] == 'ISIC':
                                isic_id = f"ISIC_{parts[1]}"
                            else:
                                continue
                        
                        # Eğitim verilerinde yoksa test için kullanılabilir
                        if isic_id not in training_ids:
                            available_images.append(str(file_path))
                            found_count += 1
            except Exception as e:
                print(f"      ❌ Hata: {str(e)}")
            
            print(f"      ✅ {found_count} test görseli bulundu")
        else:
            print(f"   ⚠️  Klasör bulunamadı: {search_dir}")
    
    print(f"   📊 Toplam {len(available_images)} test görseli bulundu")
    return available_images

def extract_isic_id_from_filename(filename: str) -> Optional[str]:
    """
    Dosya isminden ISIC ID'yi çıkarır.
    _downsampled gibi ekleri de temizler.
    
    Args:
        filename: Dosya ismi
        
    Returns:
        ISIC ID veya None
    """
    # Uzantıyı çıkar
    name_without_ext = os.path.splitext(filename)[0]
    
    # _downsampled gibi ekleri çıkar
    name_without_ext = name_without_ext.replace('_downsampled', '')
    
    # ISIC_xxxxxxxx formatında ID'yi bul
    if name_without_ext.startswith('ISIC_'):
        return name_without_ext
    
    # Dosya isminde ISIC_ ile başlayan kısmı bul
    parts = name_without_ext.split('_')
    if len(parts) >= 2 and parts[0] == 'ISIC':
        return f"ISIC_{parts[1]}"
    
    return None

def get_metadata_for_isic_id(isic_id: str, metadata_sources: Dict) -> Dict:
    """
    Belirli bir ISIC ID için tüm metadata bilgilerini toplar.
    
    Args:
        isic_id: ISIC ID
        metadata_sources: Metadata kaynakları
        
    Returns:
        Birleştirilmiş metadata bilgileri
    """
    combined_metadata = {'isic_id': isic_id}
    
    # Her metadata kaynağından bilgileri topla
    for source_name, source_data in metadata_sources.items():
        df = source_data['df']
        id_column = source_data['id_column']
        
        # Bu kaynakta ISIC ID'yi ara
        matching_rows = df[df[id_column] == isic_id]
        
        if not matching_rows.empty:
            # İlk eşleşen satırı al (genellikle tek olmalı)
            row = matching_rows.iloc[0]
            
            # Tüm sütunları metadata'ya ekle
            for column in df.columns:
                if column != id_column:  # ID sütununu tekrar ekleme
                    combined_metadata[f"{source_name}_{column}"] = row[column]
            
            print(f"   📋 {source_name}: {len(matching_rows)} eşleşme bulundu")
        else:
            print(f"   ⚠️  {source_name}: {isic_id} bulunamadı")
    
    return combined_metadata

def create_test_dataset(available_images: List[str], 
                       metadata_sources: Dict,
                       output_dir: str, 
                       test_size: int = 1000,
                       random_seed: int = 42) -> List[Dict]:
    """
    Test veri seti oluşturur ve tüm metadata bilgilerini toplar.
    
    Args:
        available_images: Kullanılabilir görsel dosyaları
        metadata_sources: Metadata kaynakları
        output_dir: Test veri setinin kaydedileceği klasör
        test_size: Test veri seti boyutu
        random_seed: Rastgele seçim için seed
        
    Returns:
        Seçilen test görsellerinin metadata listesi
    """
    print(f"🎲 Test veri seti oluşturuluyor...")
    print(f"   📊 Hedef boyut: {test_size}")
    print(f"   📁 Çıktı klasörü: {output_dir}")
    
    # Rastgele seed ayarla
    random.seed(random_seed)
    
    # Mevcut görsellerden rastgele seç
    if len(available_images) < test_size:
        print(f"   ⚠️  UYARI: Sadece {len(available_images)} görsel mevcut, hedef {test_size}")
        selected_images = available_images
    else:
        selected_images = random.sample(available_images, test_size)
    
    # Çıktı klasörünü oluştur
    os.makedirs(output_dir, exist_ok=True)
    
    # Seçilen görselleri kopyala ve metadata topla
    test_metadata = []
    for i, image_path in enumerate(selected_images, 1):
        try:
            # Dosya ismini al
            filename = os.path.basename(image_path)
            
            # ISIC ID'yi çıkar
            isic_id = extract_isic_id_from_filename(filename)
            if not isic_id:
                print(f"   ⚠️  ISIC ID çıkarılamadı: {filename}")
                continue
            
            # Hedef dosya yolu
            dest_path = os.path.join(output_dir, filename)
            
            # Dosyayı kopyala
            shutil.copy2(image_path, dest_path)
            
            # Metadata bilgilerini topla
            print(f"   🔍 Metadata toplanıyor: {isic_id}")
            metadata = get_metadata_for_isic_id(isic_id, metadata_sources)
            metadata['filename'] = filename
            metadata['original_path'] = image_path
            metadata['test_path'] = dest_path
            metadata['test_set'] = True
            
            test_metadata.append(metadata)
            
            if i % 50 == 0:
                print(f"   📸 {i}/{len(selected_images)} görsel işlendi...")
                
        except Exception as e:
            print(f"   ❌ Hata: {image_path} işlenemedi - {str(e)}")
    
    print(f"   ✅ {len(test_metadata)} görsel başarıyla işlendi")
    return test_metadata

def create_test_metadata(test_metadata: List[Dict], output_file: str):
    """
    Test veri seti için detaylı metadata CSV dosyası oluşturur.
    
    Args:
        test_metadata: Test görsellerinin metadata listesi
        output_file: Metadata dosyasının yolu
    """
    print(f"📋 Test metadata oluşturuluyor: {output_file}")
    
    if not test_metadata:
        print("   ⚠️  Metadata bulunamadı!")
        return
    
    # DataFrame oluştur ve kaydet
    df = pd.DataFrame(test_metadata)
    df.to_csv(output_file, index=False)
    
    print(f"   ✅ Metadata kaydedildi: {len(test_metadata)} kayıt")
    print(f"   📊 Toplam sütun sayısı: {len(df.columns)}")
    
    # Sütun isimlerini göster
    print(f"   📋 Sütunlar: {', '.join(df.columns.tolist())}")

def main():
    """
    Ana fonksiyon - Kaggle ve local platformlar için optimize edilmiştir
    """
    print("=" * 80)
    print("🧪 CİLT KANSERİ MODELİ - KAGGLE TEST VERİ SETİ OLUŞTURMA ARACI")
    print("=" * 80)
    
    # Platform tespiti
    platform = detect_platform()
    print(f"🖥️  Platform tespit edildi: {platform.upper()}")
    
    # Platform bazında yolları al
    paths = get_platform_paths(platform)
    print(f"📁 Çalışma dizini: {paths['working_dir']}")
    print(f"📁 Input dizini: {paths['input_dir']}")
    print(f"📁 Output dizini: {paths['output_dir']}")
    
    # Konfigürasyon
    if platform == "kaggle":
        # Kaggle'da eğitim ID dosyası farklı bir dataset'ten gelir
        training_ids_file = '/kaggle/input/cilt-kanseri-egitim/train-isic-id.csv'
    else:
        training_ids_file = f"{paths['working_dir']}/train-isic-id.csv"
    
    config = {
        'training_ids_file': training_ids_file,
        'test_size': 100000,
        'random_seed': 42,
        'metadata_file': paths['metadata_file']
    }
    
    try:
        # 1. Eğitim ISIC ID'lerini yükle
        training_ids = load_training_isic_ids(config['training_ids_file'])
        
        # 2. Metadata kaynaklarını yükle
        metadata_sources = load_metadata_sources(platform, paths)
        
        if not metadata_sources:
            print("❌ Hiç metadata kaynağı bulunamadı!")
            return
        
        # 3. Test görsellerini bul
        all_available_images = find_available_test_images(platform, paths, training_ids)
        
        print(f"\n📊 Toplam kullanılabilir test görseli: {len(all_available_images)}")
        
        if len(all_available_images) == 0:
            print("❌ Test için kullanılabilir görsel bulunamadı!")
            return
        
        # 4. Test veri seti oluştur ve metadata topla
        test_metadata = create_test_dataset(
            all_available_images,
            metadata_sources,
            paths['output_dir'],
            config['test_size'],
            config['random_seed']
        )
        
        # 5. Detaylı metadata oluştur
        create_test_metadata(test_metadata, config['metadata_file'])
        
        # 6. Özet rapor
        print("\n" + "=" * 80)
        print("📊 KAGGLE TEST VERİ SETİ OLUŞTURMA RAPORU")
        print("=" * 80)
        print(f"🖥️  Platform: {platform.upper()}")
        print(f"✅ Eğitim verilerinde {len(training_ids)} ISIC ID")
        print(f"✅ {len(all_available_images)} kullanılabilir test görseli")
        print(f"✅ {len(test_metadata)} görsel test veri setine eklendi")
        print(f"📁 Test veri seti: {paths['output_dir']}/")
        print(f"📋 Detaylı metadata: {config['metadata_file']}")
        print(f"🎲 Rastgele seed: {config['random_seed']}")
        
        # Metadata kaynaklarından toplanan bilgileri göster
        print(f"\n📊 Metadata kaynakları:")
        for source_name in metadata_sources.keys():
            print(f"   - {source_name}")
        
        # İlk 5 test görselini göster
        print(f"\n📸 İlk 5 test görseli:")
        for i, metadata in enumerate(test_metadata[:5], 1):
            filename = metadata.get('filename', 'UNKNOWN')
            isic_id = metadata.get('isic_id', 'UNKNOWN')
            print(f"   {i}. {filename} (ID: {isic_id})")
        
        if len(test_metadata) > 5:
            print(f"   ... ve {len(test_metadata) - 5} tane daha")
        
        print("\n🎉 Kaggle test veri seti başarıyla oluşturuldu!")
        print("💡 Artık modelinizi bu yeni verilerle test edebilirsiniz.")
        print("📋 Tüm metadata bilgileri CSV dosyasında mevcut.")
        
        # Kaggle için özel notlar
        if platform == "kaggle":
            print("\n📌 KAGGLE NOTLARI:")
            print("   - Test veri seti /kaggle/working/test_dataset/ klasöründe")
            print("   - Metadata dosyası /kaggle/working/ klasöründe")
            print("   - Bu dosyaları download edebilir veya başka notebook'larda kullanabilirsiniz")
            print("\n📂 KULLANILAN VERİ SETLERİ:")
            print("   - all-isic-data-20240629 (81,722 görsel)")
            print("   - isic-2019-skin-lesion-images-for-classification (25,331 görsel)")
            print("   - isic-challenge-dataset-2020 (44,105 görsel)")
            print("   - skin-cancer-mnist-ham10000 (10,015 görsel)")
            print("   - skin-lesion-analysis-toward-melanoma-detection")
            print("   - skin-cancer9-classesisic")
            print("\n💡 METADATA KAYNAKLARI:")
            print("   - All ISIC Metadata: 81,722 kayıt")
            print("   - ISIC 2019 Metadata: 25,331 kayıt")
            print("   - ISIC 2020 Train Metadata: 33,126 kayıt")
            print("   - ISIC 2020 Test Metadata: 10,982 kayıt")
            print("   - HAM10000 Metadata: 10,015 kayıt")
        
    except Exception as e:
        print(f"\n❌ Hata oluştu: {str(e)}")
        print("💡 Lütfen konfigürasyonu kontrol edin ve tekrar deneyin.")
        if platform == "kaggle":
            print("💡 Kaggle'da dataset'lerin doğru yüklenip yüklenmediğini kontrol edin.")

if __name__ == "__main__":
    main()
