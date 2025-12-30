#!/usr/bin/env python3
"""
ULTRA-HYBRID MODEL - FULL TEST PIPELINE
Bu script:
1. Test veri seti oluşturur (son-kaggle.py)
2. Modeli test eder (test_ultra_hybrid_model.py)

Tek komutla tüm test sürecini tamamlar.
"""

import subprocess
import sys
import os

def run_command(command, description):
    """
    Komutu çalıştırır ve çıktıları gösterir.
    """
    print("\n" + "="*80)
    print(f"🚀 {description}")
    print("="*80)
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            text=True,
            capture_output=False
        )
        print(f"✅ {description} - BAŞARILI")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - BAŞARISIZ")
        print(f"Hata: {e}")
        return False

def main():
    print("="*80)
    print("🧪 ULTRA-HYBRID MODEL - TAM TEST PIPELINE")
    print("="*80)
    print("\nBu script şunları yapacak:")
    print("  1️⃣  Test veri seti oluştur (son-kaggle.py)")
    print("  2️⃣  Modeli test et (test_ultra_hybrid_model.py)")
    print("\n⏱️  Tahmini süre: 20-30 dakika")
    print("="*80)
    
    # Dosyaların varlığını kontrol et
    if not os.path.exists("son-kaggle.py"):
        print("❌ son-kaggle.py bulunamadı!")
        sys.exit(1)
    
    if not os.path.exists("test_ultra_hybrid_model.py"):
        print("❌ test_ultra_hybrid_model.py bulunamadı!")
        sys.exit(1)
    
    # 1. Test veri seti oluştur
    success = run_command(
        "python son-kaggle.py",
        "ADIM 1: Test Veri Seti Oluşturma"
    )
    
    if not success:
        print("\n❌ Test veri seti oluşturulamadı. Pipeline durduruluyor.")
        sys.exit(1)
    
    # 2. Modeli test et
    success = run_command(
        "python test_ultra_hybrid_model.py",
        "ADIM 2: Model Test"
    )
    
    if not success:
        print("\n❌ Model testi başarısız. Pipeline durduruluyor.")
        sys.exit(1)
    
    # Final rapor
    print("\n" + "="*80)
    print("🎉 TAM TEST PIPELINE BAŞARIYLA TAMAMLANDI!")
    print("="*80)
    print("\n📂 OLUŞTURULAN DOSYALAR:")
    print("\n1️⃣  Test Veri Seti:")
    print("   - /kaggle/working/test_dataset/")
    print("   - /kaggle/working/test_dataset_detailed_metadata.csv")
    print("\n2️⃣  Test Sonuçları:")
    print("   - /kaggle/working/test_results/test_predictions.csv")
    print("   - /kaggle/working/test_results/test_metrics.csv")
    print("   - /kaggle/working/test_results/confusion_matrix.csv")
    print("   - /kaggle/working/test_results/test_summary.txt")
    print("   - /kaggle/working/test_results/*.png (5 görselleştirme)")
    print("\n📊 Sonuçları görüntülemek için:")
    print("   import pandas as pd")
    print("   metrics = pd.read_csv('/kaggle/working/test_results/test_metrics.csv')")
    print("   print(metrics)")
    print("="*80)

if __name__ == "__main__":
    main()

