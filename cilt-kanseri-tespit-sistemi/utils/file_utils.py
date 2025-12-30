"""
File Utilities - Güvenli dosya işlemleri
"""

import os
import uuid
from typing import Tuple, Optional
from werkzeug.utils import secure_filename
import logging

logger = logging.getLogger(__name__)

# İzin verilen dosya uzantıları
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'jpe'}

# Maksimum dosya boyutu (bytes)
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


def allowed_file(filename: str) -> bool:
    """
    Dosya uzantısının izin verilen türde olup olmadığını kontrol eder.
    
    Args:
        filename: Dosya adı
        
    Returns:
        İzin veriliyorsa True
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_image_file(file) -> Tuple[bool, Optional[str]]:
    """
    Yüklenen dosyanın geçerli bir görüntü olduğunu kontrol eder.
    
    Args:
        file: Flask file object
        
    Returns:
        (is_valid, error_message)
    """
    # Dosya adı kontrolü
    if not file or not file.filename:
        return False, "Dosya seçilmedi"
    
    # Uzantı kontrolü
    if not allowed_file(file.filename):
        allowed_str = ', '.join(ALLOWED_EXTENSIONS)
        return False, f"Sadece {allowed_str} dosyaları kabul edilir"
    
    # Dosya boyutu kontrolü
    file.seek(0, 2)  # End'e git
    size = file.tell()
    file.seek(0)  # Başa dön
    
    if size > MAX_FILE_SIZE:
        size_mb = MAX_FILE_SIZE / (1024 * 1024)
        return False, f"Dosya boyutu maksimum {size_mb:.0f} MB olmalıdır"
    
    if size == 0:
        return False, "Dosya boş"
    
    # Magic number kontrolü (gerçek dosya tipi)
    header = file.read(12)
    file.seek(0)  # Başa dön
    
    # PNG
    if header[:8] == b'\x89PNG\r\n\x1a\n':
        return True, None
    
    # JPEG/JPG
    if header[:3] == b'\xff\xd8\xff':
        return True, None
    
    return False, "Dosya gerçek bir görüntü değil (magic number hatası)"


def generate_safe_filename(original_filename: str) -> str:
    """
    Güvenli, unique bir dosya adı oluşturur.
    
    Args:
        original_filename: Orijinal dosya adı
        
    Returns:
        Güvenli dosya adı (UUID_extension.ext)
    """
    # Uzantıyı al
    ext = original_filename.rsplit('.', 1)[1].lower() if '.' in original_filename else 'jpg'
    
    # UUID ile unique isim oluştur
    unique_id = uuid.uuid4().hex
    
    return f"{unique_id}.{ext}"


def save_upload_file(file, upload_folder: str) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Yüklenen dosyayı güvenli bir şekilde kaydeder.
    
    Args:
        file: Flask file object
        upload_folder: Yükleme klasörü
        
    Returns:
        (success, file_path, error_message)
    """
    try:
        # Validasyon
        is_valid, error_msg = validate_image_file(file)
        if not is_valid:
            return False, None, error_msg
        
        # Klasör yoksa oluştur
        os.makedirs(upload_folder, exist_ok=True)
        
        # Güvenli dosya adı
        safe_filename = generate_safe_filename(file.filename)
        file_path = os.path.join(upload_folder, safe_filename)
        
        # Kaydet
        file.save(file_path)
        
        # Dosya kaydedildi mi kontrol et
        if not os.path.exists(file_path):
            return False, None, "Dosya kaydedilemedi"
        
        file_size = os.path.getsize(file_path)
        logger.info(f"✅ Dosya kaydedildi: {safe_filename} ({file_size} bytes)")
        
        return True, file_path, None
        
    except Exception as e:
        logger.error(f"❌ Dosya kaydetme hatası: {e}")
        return False, None, f"Dosya kaydetme hatası: {str(e)}"


def delete_file_safe(file_path: str) -> bool:
    """
    Dosyayı güvenli bir şekilde siler.
    
    Args:
        file_path: Dosya yolu
        
    Returns:
        Başarılıysa True
    """
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"🗑️ Dosya silindi: {file_path}")
            return True
        return False
    except Exception as e:
        logger.error(f"❌ Dosya silme hatası: {e}")
        return False


def cleanup_old_files(directory: str, max_age_hours: int = 24) -> int:
    """
    Belirli süreden eski dosyaları siler.
    
    Args:
        directory: Temizlenecek klasör
        max_age_hours: Maksimum dosya yaşı (saat)
        
    Returns:
        Silinen dosya sayısı
    """
    import time
    from datetime import datetime, timedelta
    
    if not os.path.exists(directory):
        return 0
    
    deleted_count = 0
    cutoff_time = time.time() - (max_age_hours * 3600)
    
    try:
        for filename in os.listdir(directory):
            file_path = os.path.join(directory, filename)
            
            # Sadece dosyalar (klasör değil)
            if not os.path.isfile(file_path):
                continue
            
            # Dosya yaşını kontrol et
            file_mtime = os.path.getmtime(file_path)
            
            if file_mtime < cutoff_time:
                try:
                    os.remove(file_path)
                    deleted_count += 1
                    logger.info(f"🗑️ Eski dosya silindi: {filename}")
                except Exception as e:
                    logger.error(f"❌ Dosya silinemedi ({filename}): {e}")
        
        if deleted_count > 0:
            logger.info(f"✅ Toplam {deleted_count} eski dosya temizlendi")
        
        return deleted_count
        
    except Exception as e:
        logger.error(f"❌ Klasör temizleme hatası: {e}")
        return deleted_count


def get_file_info(file_path: str) -> dict:
    """
    Dosya hakkında bilgi döndürür.
    
    Args:
        file_path: Dosya yolu
        
    Returns:
        Dosya bilgileri dict
    """
    if not os.path.exists(file_path):
        return {'exists': False}
    
    stat = os.stat(file_path)
    
    return {
        'exists': True,
        'size': stat.st_size,
        'size_mb': stat.st_size / (1024 * 1024),
        'created': stat.st_ctime,
        'modified': stat.st_mtime,
        'extension': os.path.splitext(file_path)[1].lower()
    }


if __name__ == '__main__':
    """Test script"""
    print("🧪 File Utils Test")
    print("=" * 60)
    
    # Test 1: Dosya adı kontrolü
    print("\n📋 Test 1: Dosya Adı Kontrolü")
    test_files = [
        'image.jpg',
        'image.png',
        'image.gif',
        'image.txt',
        'no_extension'
    ]
    
    for filename in test_files:
        result = allowed_file(filename)
        status = "✅" if result else "❌"
        print(f"{status} {filename}: {result}")
    
    # Test 2: Güvenli dosya adı oluşturma
    print("\n\n📋 Test 2: Güvenli Dosya Adı")
    for filename in ['test image.jpg', 'файл.png', 'görsel 2024.jpeg']:
        safe = generate_safe_filename(filename)
        print(f"{filename} → {safe}")
    
    print("\n\n✅ Test tamamlandı!")

