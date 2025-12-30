# 🚀 Kurulum Rehberi

## ✅ Hızlı Kurulum (3 Adım)

### 1. Conda Environment'ı Aktif Et
```bash
conda activate skin-cancer-detection
```

### 2. Paketleri Yükle
```bash
cd /Users/siyaksares/Developer/GitHub/cilt-kanseri-tespiti/cilt-kanseri-tespit-sistemi
pip install -r requirements.txt
```

**NOT**: İnternet bağlantısı gereklidir.

### 3. .env Dosyası Oluştur
```bash
cat > .env << 'EOF'
# Flask
FLASK_DEBUG=1
HOST=0.0.0.0
PORT=5005

# Model
MODEL_PATH=models/best_model.pth
CONFIDENCE_THRESHOLD=0.5

# LLM API Keys (en az birini ekleyin)
GEMINI_API_KEY=your_gemini_api_key_here
# OPENAI_API_KEY=your_openai_api_key_here
# ANTHROPIC_API_KEY=your_anthropic_api_key_here

# Default LLM Provider (gemini, openai, claude)
DEFAULT_LLM_PROVIDER=gemini
EOF
```

Ardından `.env` dosyasını düzenleyip gerçek API key'leri ekleyin:
```bash
nano .env  # veya vi .env
```

---

## 🧪 Test Et

```bash
python test_system.py
```

**Beklenen Çıktı:**
```
✅ TÜM TESTLER BAŞARILI! Sistem hazır.
```

---

## 🚀 Başlat

```bash
python main_app.py
```

**Tarayıcıda aç:**
```
http://localhost:5005/analyze
```

---

## 📦 Yüklenen Paketler

### Temel (Zorunlu)
- ✅ Flask 3.0+ - Web framework
- ✅ PyTorch 2.0+ - Deep learning
- ✅ torchvision 0.15+ - Image models
- ✅ Pillow 10.0+ - Image processing
- ✅ numpy 1.24+ - Numerical computing

### LLM (En az biri gerekli)
- ✅ openai 1.35+ - GPT-4o
- ✅ anthropic 0.34+ - Claude
- ✅ google-generativeai 0.8+ - Gemini (önerilen)

### Utility
- ✅ python-dotenv - Environment variables
- ✅ python-magic-bin - File type detection
- ✅ Werkzeug - Flask utilities

### Opsiyonel
- opencv-python - Advanced image processing
- gunicorn - Production server
- pytest - Testing
- psutil - System monitoring

---

## 🔑 API Key Alma

### Gemini (Önerilen - Ücretsiz)
1. https://aistudio.google.com/app/apikey
2. "Create API Key" butonuna tıklayın
3. Key'i kopyalayın
4. `.env` dosyasına ekleyin: `GEMINI_API_KEY=...`

**Maliyet**: Günde 1500 request ücretsiz

### OpenAI (Opsiyonel)
1. https://platform.openai.com/api-keys
2. "Create new secret key"
3. `.env` dosyasına ekleyin: `OPENAI_API_KEY=...`

**Maliyet**: ~$0.01/request (GPT-4o)

### Anthropic Claude (Opsiyonel)
1. https://console.anthropic.com/
2. API keys bölümünden oluşturun
3. `.env` dosyasına ekleyin: `ANTHROPIC_API_KEY=...`

**Maliyet**: ~$0.015/request (Claude Sonnet)

---

## ⚙️ Kurulum Kontrol

### Python Version
```bash
python --version
# Beklenen: Python 3.10+
```

### Conda Environment
```bash
conda info --envs | grep skin-cancer-detection
# Beklenen: * skin-cancer-detection
```

### Yüklü Paketler
```bash
pip list | grep -E "torch|flask|openai|google"
```

### Model Dosyası
```bash
ls -lh models/best_model.pth
# Beklenen: 90 MB
```

---

## 🐛 Sorun Giderme

### Problem: ModuleNotFoundError: No module named 'torch'
**Çözüm:**
```bash
conda activate skin-cancer-detection
pip install torch torchvision
```

### Problem: ModuleNotFoundError: No module named 'flask'
**Çözüm:**
```bash
pip install flask python-dotenv werkzeug
```

### Problem: Model dosyası bulunamadı
**Çözüm:**
```bash
mkdir -p models
cp /Users/siyaksares/Developer/GitHub/cilt-kanseri-tespiti/mete/model/model-v.01/best_model.pth models/
```

### Problem: API key hatası
**Çözüm:**
```bash
# .env dosyasını kontrol edin
cat .env | grep API_KEY

# En az bir API key tanımlı olmalı (GEMINI önerilir)
```

### Problem: Port 5005 zaten kullanımda
**Çözüm:**
```bash
# Port'u değiştirin
PORT=5006 python main_app.py

# Veya kullanılan process'i kapatın
lsof -ti:5005 | xargs kill -9
```

---

## 📊 Disk Alanı Gereksinimleri

- Model dosyası: **90 MB**
- PyTorch: **~500 MB**
- Diğer paketler: **~300 MB**
- **Toplam**: ~1 GB

---

## 🔄 Güncelleme

Paketleri güncellemek için:
```bash
conda activate skin-cancer-detection
pip install --upgrade -r requirements.txt
```

---

## 🗑️ Temizlik

Eski upload dosyalarını temizlemek için:
```bash
# 24 saatten eski dosyaları sil
find uploads/ -type f -mtime +1 -delete

# Log dosyalarını temizle
rm -f logs/*.log
```

---

## 💻 Sistem Gereksinimleri

### Minimum
- **CPU**: 2 cores
- **RAM**: 4 GB
- **Disk**: 5 GB
- **OS**: macOS 10.15+, Linux, Windows 10+

### Önerilen
- **CPU**: 4+ cores
- **RAM**: 8 GB+
- **GPU**: CUDA veya Apple Silicon (MPS) - opsiyonel
- **Disk**: 10 GB+
- **OS**: macOS 13+ (Apple Silicon), Ubuntu 20.04+

---

## 🎯 Kurulum Sonrası

### 1. Test Çalıştır
```bash
python test_system.py
```

### 2. Örnek Görüntü Test Et
```bash
# Örnek bir cilt lezyonu görüntüsü yükleyin
# Web arayüzünden: http://localhost:5005/analyze
```

### 3. API Dokümanını İncele
```bash
# Tarayıcıda aç
open README.md
```

---

## ✅ Kurulum Tamamlandı!

Sistem kullanıma hazır. Başlatmak için:

```bash
conda activate skin-cancer-detection
python main_app.py
```

**Web Arayüzü**: http://localhost:5005/analyze

---

**Son Güncelleme**: 17 Ekim 2025  
**Versiyon**: 1.0

