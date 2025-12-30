"""
Sistem Test Script
Model ve bileşenlerin çalışıp çalışmadığını test eder
"""

import os
import sys

def print_section(title):
    """Bölüm başlığı yazdır"""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def test_imports():
    """Gerekli modüllerin import edilip edilemediğini test et"""
    print_section("1. MODÜL İMPORT TESTİ")
    
    modules = [
        ('Flask', 'flask'),
        ('PyTorch', 'torch'),
        ('torchvision', 'torchvision'),
        ('PIL', 'PIL'),
        ('numpy', 'numpy'),
        ('OpenCV', 'cv2'),
    ]
    
    optional_modules = [
        ('OpenAI', 'openai'),
        ('Anthropic', 'anthropic'),
        ('Google AI', 'google.generativeai'),
    ]
    
    print("\n📦 Temel Modüller:")
    all_ok = True
    for name, module in modules:
        try:
            __import__(module)
            print(f"  ✅ {name}")
        except ImportError as e:
            print(f"  ❌ {name} - HATA: {e}")
            all_ok = False
    
    print("\n📦 Opsiyonel Modüller (LLM):")
    for name, module in optional_modules:
        try:
            __import__(module)
            print(f"  ✅ {name}")
        except ImportError:
            print(f"  ⚠️  {name} - Yüklü değil (opsiyonel)")
    
    return all_ok


def test_model_file():
    """Model dosyasının varlığını kontrol et"""
    print_section("2. MODEL DOSYASI TESTİ")
    
    model_path = 'models/best_model.pth'
    
    if os.path.exists(model_path):
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(f"\n✅ Model dosyası bulundu: {model_path}")
        print(f"📊 Dosya boyutu: {size_mb:.1f} MB")
        return True
    else:
        print(f"\n❌ Model dosyası bulunamadı: {model_path}")
        print("\n📝 Modeli kopyalamak için:")
        print("   cp /Users/siyaksares/Developer/GitHub/cilt-kanseri-tespiti/mete/model/model-v.01/best_model.pth models/")
        return False


def test_model_loading():
    """Model yükleme testi"""
    print_section("3. MODEL YÜKLEME TESTİ")
    
    try:
        from model_handler import get_model_instance
        
        print("\n🔄 Model yükleniyor...")
        model = get_model_instance()
        
        print(f"✅ Model başarıyla yüklendi!")
        print(f"📐 Device: {model.device}")
        print(f"🎯 Classes: {model.class_names}")
        print(f"⚙️  Threshold: {model.confidence_threshold}")
        
        return True
    except FileNotFoundError as e:
        print(f"\n❌ Model dosyası bulunamadı: {e}")
        return False
    except Exception as e:
        print(f"\n❌ Model yükleme hatası: {e}")
        return False


def test_knowledge_base():
    """Bilgi tabanı testi"""
    print_section("4. BİLGİ TABANI TESTİ")
    
    try:
        from knowledge_base import MEDICAL_KNOWLEDGE_BASE, get_context_for_prediction
        
        print("\n✅ Bilgi tabanı yüklendi")
        print(f"📚 Melanoma bilgileri: {'melanoma' in MEDICAL_KNOWLEDGE_BASE}")
        print(f"📚 Benign bilgileri: {'benign' in MEDICAL_KNOWLEDGE_BASE}")
        print(f"📚 Genel bilgiler: {'general_info' in MEDICAL_KNOWLEDGE_BASE}")
        
        # Test context oluşturma
        context = get_context_for_prediction('melanoma', 0.85, 'high')
        print(f"✅ RAG bağlamı oluşturuldu ({len(context)} karakter)")
        
        return True
    except Exception as e:
        print(f"\n❌ Bilgi tabanı hatası: {e}")
        return False


def test_file_utils():
    """Dosya işlemleri testi"""
    print_section("5. DOSYA İŞLEMLERİ TESTİ")
    
    try:
        from utils.file_utils import allowed_file, generate_safe_filename
        
        # Test dosya adları
        test_files = {
            'image.jpg': True,
            'photo.png': True,
            'document.pdf': False,
            'test.txt': False
        }
        
        print("\n📝 Dosya adı validasyonu:")
        all_ok = True
        for filename, expected in test_files.items():
            result = allowed_file(filename)
            status = "✅" if result == expected else "❌"
            print(f"  {status} {filename}: {result}")
            if result != expected:
                all_ok = False
        
        # Test güvenli dosya adı
        print("\n📝 Güvenli dosya adı oluşturma:")
        safe_name = generate_safe_filename('test image.jpg')
        print(f"  'test image.jpg' → '{safe_name}'")
        
        return all_ok
    except Exception as e:
        print(f"\n❌ File utils hatası: {e}")
        return False


def test_api_keys():
    """API anahtarları kontrolü"""
    print_section("6. API ANAHTARLARI TESTİ")
    
    from dotenv import load_dotenv
    load_dotenv()
    
    api_keys = {
        'OpenAI': os.getenv('OPENAI_API_KEY'),
        'Anthropic': os.getenv('ANTHROPIC_API_KEY'),
        'Gemini': os.getenv('GEMINI_API_KEY')
    }
    
    print("\n🔑 API Anahtarları:")
    has_any_key = False
    for name, key in api_keys.items():
        if key:
            masked = f"{key[:8]}..." if len(key) > 8 else "***"
            print(f"  ✅ {name}: {masked}")
            has_any_key = True
        else:
            print(f"  ❌ {name}: Tanımlı değil")
    
    if not has_any_key:
        print("\n⚠️  UYARI: Hiçbir LLM API anahtarı tanımlı değil!")
        print("LLM açıklamaları çalışmayacak. .env dosyasına en az bir API key ekleyin.")
    
    return has_any_key


def test_directories():
    """Gerekli klasörlerin varlığını kontrol et"""
    print_section("7. KLASÖR YAPISI TESTİ")
    
    required_dirs = [
        'models',
        'uploads',
        'logs',
        'templates',
        'static',
        'utils'
    ]
    
    print("\n📁 Klasörler:")
    all_ok = True
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"  ✅ {dir_name}/")
        else:
            print(f"  ❌ {dir_name}/ - Mevcut değil")
            all_ok = False
    
    return all_ok


def main():
    """Ana test fonksiyonu"""
    print("\n" + "🧪" * 30)
    print("  CİLT KANSERİ TESPİT SİSTEMİ - SİSTEM TESTİ")
    print("🧪" * 30)
    
    results = {
        'imports': test_imports(),
        'model_file': test_model_file(),
        'model_loading': False,  # Sadece model dosyası varsa test et
        'knowledge_base': test_knowledge_base(),
        'file_utils': test_file_utils(),
        'api_keys': test_api_keys(),
        'directories': test_directories()
    }
    
    # Model yükleme testini sadece model dosyası varsa yap
    if results['model_file']:
        results['model_loading'] = test_model_loading()
    
    # Özet
    print_section("TEST ÖZETİ")
    
    print("\n📊 Sonuçlar:")
    for test_name, result in results.items():
        status = "✅ BAŞARILI" if result else "❌ BAŞARISIZ"
        print(f"  {test_name}: {status}")
    
    total = len(results)
    passed = sum(results.values())
    percentage = (passed / total) * 100
    
    print(f"\n📈 Toplam: {passed}/{total} test başarılı ({percentage:.1f}%)")
    
    if percentage == 100:
        print("\n🎉 TÜM TESTLER BAŞARILI! Sistem hazır.")
        print("\n🚀 Başlatmak için:")
        print("   python main_app.py")
    elif percentage >= 80:
        print("\n⚠️  Bazı testler başarısız ama sistem çalışabilir.")
        print("Başarısız testleri inceleyin ve gerekli düzeltmeleri yapın.")
    else:
        print("\n❌ Birçok test başarısız. Lütfen kurulumu kontrol edin.")
        print("\n📚 Kurulum için HIZLI_BASLANGIC.md dosyasını okuyun.")
    
    return 0 if percentage == 100 else 1


if __name__ == '__main__':
    sys.exit(main())

