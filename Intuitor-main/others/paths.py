import os

def list_dataset_paths(root_dir, max_files_per_dir=5):
    """
    Kaggle'daki bir veri setinin tüm dosya yollarını listeler.
    Eğer bir klasörde çok fazla dosya varsa, sadece ilk 'max_files_per_dir' kadarını gösterir.
    """
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # klasör yolu yazdır
        print(f"\n📁 Klasör: {dirpath}")
        
        if not filenames:
            print("  (Bu klasörde dosya yok)")
            continue
        
        # dosya sayısı
        total_files = len(filenames)
        
        # gösterilecek dosyalar
        show_files = filenames[:max_files_per_dir]
        
        for f in show_files:
            full_path = os.path.join(dirpath, f)
            print("   -", full_path)
        
        # eğer dosya sayısı sınırı aşarsa
        if total_files > max_files_per_dir:
            print(f"   ... ve {total_files - max_files_per_dir} dosya daha var.")


list_dataset_paths("/kaggle/input/all-isic-data-20240629", max_files_per_dir=5)
