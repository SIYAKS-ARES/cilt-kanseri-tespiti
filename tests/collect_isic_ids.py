#!/usr/bin/env python3
"""
ISIC ID Toplama Scripti
Bu script test-isic-id klasöründeki üç CSV dosyasından tüm ISIC ID'leri toplar
ve train-isic-id.csv dosyasına kaydeder.
"""

import pandas as pd
import os
from pathlib import Path

def collect_isic_ids():
    """
    Üç CSV dosyasından tüm ISIC ID'leri toplar ve tek bir dosyada birleştirir.
    """
    
    # Dosya yolları
    base_path = Path("test/test-isic-id")
    train_file = base_path / "train.csv"
    ham10000_file = base_path / "HAM10000_metadata.csv"
    metadata_file = base_path / "metadata.csv"
    
    # Çıktı dosyası
    output_file = "train-isic-id.csv"
    
    print("ISIC ID'leri toplama işlemi başlatılıyor...")
    
    # Tüm ISIC ID'leri toplamak için set kullanıyoruz (duplikasyonları önlemek için)
    all_isic_ids = set()
    
    try:
        # 1. train.csv dosyasından ISIC ID'leri topla
        print("1. train.csv dosyası işleniyor...")
        if train_file.exists():
            train_df = pd.read_csv(train_file)
            train_ids = train_df['image_name'].tolist()
            all_isic_ids.update(train_ids)
            print(f"   - {len(train_ids)} ISIC ID bulundu")
        else:
            print(f"   - UYARI: {train_file} dosyası bulunamadı!")
        
        # 2. HAM10000_metadata.csv dosyasından ISIC ID'leri topla
        print("2. HAM10000_metadata.csv dosyası işleniyor...")
        if ham10000_file.exists():
            ham10000_df = pd.read_csv(ham10000_file)
            ham10000_ids = ham10000_df['image_id'].tolist()
            all_isic_ids.update(ham10000_ids)
            print(f"   - {len(ham10000_ids)} ISIC ID bulundu")
        else:
            print(f"   - UYARI: {ham10000_file} dosyası bulunamadı!")
        
        # 3. metadata.csv dosyasından ISIC ID'leri topla
        print("3. metadata.csv dosyası işleniyor...")
        if metadata_file.exists():
            metadata_df = pd.read_csv(metadata_file)
            metadata_ids = metadata_df['isic_id'].tolist()
            all_isic_ids.update(metadata_ids)
            print(f"   - {len(metadata_ids)} ISIC ID bulundu")
        else:
            print(f"   - UYARI: {metadata_file} dosyası bulunamadı!")
        
        # 4. Sonuçları DataFrame'e çevir ve kaydet
        print("\n4. Sonuçlar işleniyor...")
        
        # Set'i listeye çevir ve sırala
        unique_isic_ids = sorted(list(all_isic_ids))
        
        # DataFrame oluştur
        result_df = pd.DataFrame({
            'isic_id': unique_isic_ids
        })
        
        # CSV dosyasına kaydet
        result_df.to_csv(output_file, index=False)
        
        print(f"✅ İşlem tamamlandı!")
        print(f"📊 Toplam benzersiz ISIC ID sayısı: {len(unique_isic_ids)}")
        print(f"💾 Sonuçlar '{output_file}' dosyasına kaydedildi")
        
        # İlk 10 ISIC ID'yi göster
        print(f"\n📋 İlk 10 ISIC ID:")
        for i, isic_id in enumerate(unique_isic_ids[:10], 1):
            print(f"   {i:2d}. {isic_id}")
        
        if len(unique_isic_ids) > 10:
            print(f"   ... ve {len(unique_isic_ids) - 10} tane daha")
        
        return True
        
    except Exception as e:
        print(f"❌ Hata oluştu: {str(e)}")
        return False

def main():
    """
    Ana fonksiyon
    """
    print("=" * 60)
    print("🔬 CİLT KANSERİ MODELİ - ISIC ID TOPLAMA ARACI")
    print("=" * 60)
    
    success = collect_isic_ids()
    
    if success:
        print("\n🎉 İşlem başarıyla tamamlandı!")
        print("📁 train-isic-id.csv dosyasını kullanarak modelinizi test edebilirsiniz.")
    else:
        print("\n💥 İşlem başarısız oldu. Lütfen hataları kontrol edin.")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
