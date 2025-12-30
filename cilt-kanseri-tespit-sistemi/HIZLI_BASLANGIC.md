# 🚀 Cilt Kanseri Tespit Sistemi - Hızlı Başlangıç Kılavuzu

## 📌 Özet

Bu kılavuz, **cilt-kanseri-tespit-sistemi** projesini hızlıca çalıştırmanız için adım adım talimatlar içerir.

---

## ✅ Ön Gereksinimler

### Sistem Gereksinimleri
- **Python**: 3.9 veya üzeri
- **RAM**: Minimum 8 GB (Model yükleme için)
- **Disk**: 2 GB boş alan
- **İşletim Sistemi**: macOS, Linux, Windows

### Gerekli Yazılımlar
```bash
# Python version check
python --version  # veya python3 --version

# pip güncel mi?
pip install --upgrade pip
```

---

## 📦 Kurulum Adımları

### 1. Proje Klasörüne Git
```bash
cd /Users/siyaksares/Developer/GitHub/cilt-kanseri-tespiti/cilt-kanseri-tespit-sistemi
```

### 2. Virtual Environment Oluştur (Önerilir)
```bash
# Virtual environment oluştur
python -m venv venv

# Aktif et
# macOS/Linux:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

### 3. Bağımlılıkları Yükle
```bash
pip install -r requirements.txt
```

**Not**: requirements.txt henüz güncel değil. Şu an için şunları yükleyin:
```bash
pip install Flask python-dotenv torch torchvision Pillow numpy opencv-python openai anthropic google-generativeai
```

### 4. Model Dosyasını Kopyala
```bash
# Model dizini oluştur
mkdir -p models

# Model dosyasını kopyala
cp /Users/siyaksares/Developer/GitHub/cilt-kanseri-tespiti/mete/model/model-v.01/best_model.pth \
   models/
```

### 5. Environment Variables Ayarla
```bash
# .env dosyası oluştur
cat > .env << 'EOF'
# Flask Configuration
FLASK_DEBUG=1
HOST=0.0.0.0
PORT=5005

# LLM API Keys (en az birini ekleyin)
OPENAI_API_KEY=your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here
GEMINI_API_KEY=your_gemini_key_here

# Model Configuration
MODEL_PATH=models/best_model.pth
CONFIDENCE_THRESHOLD=0.5
DEVICE=cpu  # veya cuda veya mps (Apple Silicon)

# File Upload
MAX_FILE_SIZE_MB=10
ALLOWED_EXTENSIONS=png,jpg,jpeg
UPLOAD_FOLDER=uploads
EOF
```

**🔑 API Anahtarlarını Edinin**:
- OpenAI: https://platform.openai.com/api-keys
- Anthropic: https://console.anthropic.com/
- Google Gemini: https://aistudio.google.com/app/apikey

### 6. Gerekli Klasörleri Oluştur
```bash
mkdir -p uploads
mkdir -p logs
mkdir -p test_images
```

---

## 🎬 Uygulamayı Başlat

### Geliştirme Modu (Debug)
```bash
python app.py
```

### Production Modu (Gunicorn - Gelecek)
```bash
gunicorn --bind 0.0.0.0:5005 --workers 4 --timeout 120 app:app
```

**Çıktı**:
```
 * Running on http://0.0.0.0:5005
 * Debug mode: on
```

Tarayıcınızda açın: **http://localhost:5005**

---

## 🧪 İlk Test

### 1. Test Görüntüsü İndir (Geçici)
```bash
# Örnek melanoma görüntüsü (placeholder - gerçek test görüntüleri eklenecek)
curl -o test_images/sample_melanoma.jpg \
  https://via.placeholder.com/300x300.jpg?text=Melanoma+Sample

curl -o test_images/sample_benign.jpg \
  https://via.placeholder.com/300x300.jpg?text=Benign+Sample
```

**Not**: Gerçek test görüntüleri ISIC archive'den alınmalı veya proje ekibi tarafından sağlanmalıdır.

### 2. API Test
```bash
# Sistem durumu kontrolü
curl http://localhost:5005/health

# Görüntü yükleme testi
curl -X POST -F "file=@test_images/sample_melanoma.jpg" \
  http://localhost:5005/api/upload_image
```

**Beklenen Çıktı**:
```json
{
  "success": true,
  "file_id": "abc123...",
  "status": "uploaded",
  "message": "Görüntü başarıyla yüklendi"
}
```

### 3. Web Arayüzü Test
1. Tarayıcıda `http://localhost:5005` adresine gidin
2. "Görüntü Yükle" butonuna tıklayın
3. Test görüntüsünü seçin
4. "Analiz Et" butonuna basın
5. Sonuçları inceleyin

---

## 🛠️ Sorun Giderme

### Problem: "ModuleNotFoundError: No module named 'torch'"
**Çözüm**:
```bash
pip install torch torchvision
```

### Problem: "FileNotFoundError: models/best_model.pth"
**Çözüm**:
```bash
# Model dosyasının varlığını kontrol et
ls -lh models/best_model.pth

# Yoksa kopyala
cp /Users/siyaksares/Developer/GitHub/cilt-kanseri-tespiti/mete/model/model-v.01/best_model.pth models/
```

### Problem: "RuntimeError: Device not available"
**Çözüm**: `.env` dosyasında `DEVICE=cpu` olarak ayarlayın.

### Problem: LLM API Hatası
**Çözüm**:
```bash
# API key'i kontrol et
echo $OPENAI_API_KEY

# .env dosyasını reload et
source .env  # veya uygulamayı yeniden başlat
```

### Problem: Port zaten kullanımda (Address already in use)
**Çözüm**:
```bash
# Port 5005'i kullanan process'i bul
lsof -ti:5005

# Kill et
kill -9 $(lsof -ti:5005)

# Veya farklı port kullan
PORT=5006 python app.py
```

---

## 📊 Sistem Durumu Kontrolü

### Health Check Endpoint
```bash
curl http://localhost:5005/health
```

**Beklenen Yanıt**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu",
  "version": "v.01",
  "uptime_seconds": 123.45
}
```

### Model Info
```bash
curl http://localhost:5005/api/model_info
```

**Beklenen Yanıt**:
```json
{
  "model_version": "v.01",
  "architecture": "ResNet",
  "input_size": [224, 224],
  "classes": ["benign", "melanoma"],
  "metrics": {
    "accuracy": 0.8231,
    "precision": 0.4751,
    "recall": 0.8595,
    "auc": 0.9233
  }
}
```

---

## 📝 Örnek Kullanım Senaryosu

### Senaryo: Doktor bir lezyon görüntüsünü analiz ediyor

#### 1. Görüntü Yükleme
```bash
curl -X POST \
  -F "file=@patient_lesion.jpg" \
  http://localhost:5005/api/upload_image
```

**Response**:
```json
{
  "success": true,
  "file_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
  "preview_url": "/uploads/preview/f47ac10b.jpg"
}
```

#### 2. Analiz Başlatma
```bash
curl -X POST \
  -H "Content-Type: application/json" \
  -d '{
    "file_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
    "provider": "openai",
    "include_explanation": true
  }' \
  http://localhost:5005/api/analyze
```

**Response**: (Detaylı sonuçlar)

#### 3. Sonuç Yorumlama
- **Benign (Düşük Risk)**: Periyodik kontrol öner
- **Melanoma (Yüksek Risk)**: Acil dermatolojik muayene öner
- **Belirsiz (Orta Risk)**: Dermoskopi ve takip öner

---

## 🔄 Güncel Tutma

### Kod Güncellemesi
```bash
# Git'ten güncellemeleri çek
git pull origin main

# Bağımlılıkları güncelle
pip install -r requirements.txt --upgrade

# Uygulamayı yeniden başlat
python app.py
```

### Model Güncelleme
```bash
# Yeni model versiyonu geldiğinde
cp /path/to/new_model.pth models/best_model_v2.pth

# .env dosyasını güncelle
MODEL_PATH=models/best_model_v2.pth
```

---

## 📚 Daha Fazla Bilgi

### Dokümantasyon
- **İş Planı**: `IS_PLANI.md` - Detaylı proje planı
- **Mimari**: `MIMARI_DOKUMANTASYON.md` - Teknik detaylar
- **API Docs**: `API_DOCUMENTATION.md` - API referansı (gelecek)
- **Kullanım Kılavuzu**: `KULLANIM_KILAVUZU.md` - Doktorlar için (gelecek)

### Destek
- **GitHub Issues**: Sorun bildirimi
- **Email**: [support@example.com]
- **Dokümantasyon**: [docs.example.com]

---

## ⚠️ Önemli Uyarılar

### Yasal ve Etik Sorumluluk
🏥 **DİKKAT**: Bu sistem tıbbi cihaz DEĞİLDİR!

- ❌ Kesin tanı aracı olarak kullanılamaz
- ✅ Karar destek sistemi olarak kullanılmalı
- ⚠️ Her pozitif sonuç klinik değerlendirme gerektirir
- 📋 Sonuçlar hasta kayıtlarına not edilmelidir

### Model Sınırlamaları
- **Precision**: %47.51 (Yüksek false positive)
- **Recall**: %85.95 (İyi melanoma tespiti)
- **AUC**: 0.9233 (Mükemmel ayırt etme)

**Yorum**: Model melanoma vakalarını genellikle yakalar, ancak yanlış pozitif oranı yüksektir. Her pozitif sonuç dermatolojik muayene ile doğrulanmalıdır.

### Veri Güvenliği
- 🔒 Yüklenen görüntüler 24 saat sonra otomatik silinir
- 🔒 Hasta bilgileri loglanmaz
- 🔒 HTTPS kullanımı şarttır (production)
- 🔒 GDPR/KVKK uyumluluğu sağlanmalı

---

## 🎯 Sonraki Adımlar

1. ✅ Sistemi başarıyla çalıştırdınız
2. 📖 `IS_PLANI.md` dosyasını okuyun (detaylı plan)
3. 🏗️ `MIMARI_DOKUMANTASYON.md` dosyasını inceleyin (teknik detaylar)
4. 🧪 Test görüntüleri ile deneyin
5. 💻 Kodu anlamak için `app.py`'yi inceleyin
6. 🤝 Geliştirme sürecine katkıda bulunun

---

## 📞 İletişim

**Proje Sahibi**: Sıya Aksareş  
**Repository**: [GitHub URL]  
**Email**: [Email]

---

**Son Güncelleme**: 17 Ekim 2025  
**Versiyon**: 1.0  
**Durum**: ✅ Aktif

---

## 🙏 Teşekkürler

Bu projeyi kullandığınız için teşekkür ederiz. Geri bildirimleriniz bizim için çok değerli!

**Haydi, melanoma tespitinde yapay zekayı kullanalım! 🚀🏥**

