#!/usr/bin/env python3
"""
Test Veri Seti Oluşturma Scripti
Bu script rastgele ISIC görselleri içeren veri setlerinden,
eğitim verilerinde bulunan ID'leri çıkararak yeni test veri seti oluşturur.
"""

import pandas as pd
import os
import random
from pathlib import Path
import shutil
from typing import Set, List, Tuple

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

def find_available_test_images(images_dir: str, training_ids: Set[str]) -> List[str]:
    """
    Test için kullanılabilecek görselleri bulur (eğitim verilerinde olmayan).
    
    Args:
        images_dir: Görsellerin bulunduğu klasör
        training_ids: Eğitim verilerindeki ISIC ID'ler
        
    Returns:
        Test için kullanılabilecek görsel dosya isimleri
    """
    print(f"🔍 Test görselleri aranıyor: {images_dir}")
    
    if not os.path.exists(images_dir):
        print(f"   ⚠️  Klasör bulunamadı: {images_dir}")
        return []
    
    available_images = []
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # Klasördeki tüm dosyaları tara
    for file_path in Path(images_dir).rglob('*'):
        if file_path.is_file() and file_path.suffix.lower() in image_extensions:
            # Dosya isminden ISIC ID'yi çıkar
            filename = file_path.stem  # Uzantı olmadan dosya ismi
            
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
    
    print(f"   ✅ {len(available_images)} test görseli bulundu")
    return available_images

def create_test_dataset(available_images: List[str], 
                       output_dir: str, 
                       test_size: int = 1000,
                       random_seed: int = 42) -> List[str]:
    """
    Test veri seti oluşturur.
    
    Args:
        available_images: Kullanılabilir görsel dosyaları
        output_dir: Test veri setinin kaydedileceği klasör
        test_size: Test veri seti boyutu
        random_seed: Rastgele seçim için seed
        
    Returns:
        Seçilen test görsellerinin listesi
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
    
    # Seçilen görselleri kopyala
    copied_images = []
    for i, image_path in enumerate(selected_images, 1):
        try:
            # Dosya ismini al
            filename = os.path.basename(image_path)
            
            # Hedef dosya yolu
            dest_path = os.path.join(output_dir, filename)
            
            # Dosyayı kopyala
            shutil.copy2(image_path, dest_path)
            copied_images.append(dest_path)
            
            if i % 100 == 0:
                print(f"   📸 {i}/{len(selected_images)} görsel kopyalandı...")
                
        except Exception as e:
            print(f"   ❌ Hata: {image_path} kopyalanamadı - {str(e)}")
    
    print(f"   ✅ {len(copied_images)} görsel başarıyla kopyalandı")
    return copied_images

def create_test_metadata(selected_images: List[str], output_file: str):
    """
    Test veri seti için metadata CSV dosyası oluşturur.
    
    Args:
        selected_images: Seçilen test görsellerinin listesi
        output_file: Metadata dosyasının yolu
    """
    print(f"📋 Test metadata oluşturuluyor: {output_file}")
    
    metadata = []
    for image_path in selected_images:
        filename = os.path.basename(image_path)
        
        # ISIC ID'yi çıkar
        if filename.startswith('ISIC_'):
            isic_id = filename.split('.')[0]  # Uzantıyı çıkar
        else:
            isic_id = "UNKNOWN"
        
        metadata.append({
            'isic_id': isic_id,
            'filename': filename,
            'file_path': image_path,
            'test_set': True
        })
    
    # DataFrame oluştur ve kaydet
    df = pd.DataFrame(metadata)
    df.to_csv(output_file, index=False)
    
    print(f"   ✅ Metadata kaydedildi: {len(metadata)} kayıt")

def main():
    """
    Ana fonksiyon
    """
    print("=" * 70)
    print("🧪 CİLT KANSERİ MODELİ - TEST VERİ SETİ OLUŞTURMA ARACI")
    print("=" * 70)
    
    # Konfigürasyon
    config = {
        'training_ids_file': 'train-isic-id.csv',
        'images_directories': [
            'test/test-isic-id',  # Mevcut test klasörü
            'uploads',            # Upload edilen görseller
            'static',             # Static görseller
            'test',               # Test klasörü
            # Daha fazla klasör ekleyebilirsiniz
        ],
        'output_dir': 'test_dataset',
        'test_size': 1000,
        'random_seed': 42,
        'metadata_file': 'test_dataset_metadata.csv'
    }
    
    try:
        # 1. Eğitim ISIC ID'lerini yükle
        training_ids = load_training_isic_ids(config['training_ids_file'])
        
        # 2. Tüm klasörlerde test görsellerini bul
        all_available_images = []
        for images_dir in config['images_directories']:
            if os.path.exists(images_dir):
                images = find_available_test_images(images_dir, training_ids)
                all_available_images.extend(images)
                print(f"   📁 {images_dir}: {len(images)} görsel")
            else:
                print(f"   📁 {images_dir}: Klasör bulunamadı")
        
        print(f"\n📊 Toplam kullanılabilir test görseli: {len(all_available_images)}")
        
        if len(all_available_images) == 0:
            print("❌ Test için kullanılabilir görsel bulunamadı!")
            return
        
        # 3. Test veri seti oluştur
        selected_images = create_test_dataset(
            all_available_images,
            config['output_dir'],
            config['test_size'],
            config['random_seed']
        )
        
        # 4. Metadata oluştur
        create_test_metadata(selected_images, config['metadata_file'])
        
        # 5. Özet rapor
        print("\n" + "=" * 70)
        print("📊 TEST VERİ SETİ OLUŞTURMA RAPORU")
        print("=" * 70)
        print(f"✅ Eğitim verilerinde {len(training_ids)} ISIC ID")
        print(f"✅ {len(all_available_images)} kullanılabilir test görseli")
        print(f"✅ {len(selected_images)} görsel test veri setine eklendi")
        print(f"📁 Test veri seti: {config['output_dir']}/")
        print(f"📋 Metadata dosyası: {config['metadata_file']}")
        print(f"🎲 Rastgele seed: {config['random_seed']}")
        
        # İlk 10 test görselini göster
        print(f"\n📸 İlk 10 test görseli:")
        for i, image_path in enumerate(selected_images[:10], 1):
            filename = os.path.basename(image_path)
            print(f"   {i:2d}. {filename}")
        
        if len(selected_images) > 10:
            print(f"   ... ve {len(selected_images) - 10} tane daha")
        
        print("\n🎉 Test veri seti başarıyla oluşturuldu!")
        print("💡 Artık modelinizi bu yeni verilerle test edebilirsiniz.")
        
    except Exception as e:
        print(f"\n❌ Hata oluştu: {str(e)}")
        print("💡 Lütfen konfigürasyonu kontrol edin ve tekrar deneyin.")

if __name__ == "__main__":
    main()
