# 🚀 Kurulum ve Çalıştırma Rehberi

## ✅ Tüm TODO'lar Tamamlandı!

Cilt Kanseri Tespit Sistemi başarıyla geliştirildi ve kullanıma hazır!

---

## 📦 Oluşturulan Dosyalar

### 🔧 Core Python Modülleri
1. **`model_handler.py`** (477 satır)
   - PyTorch model yükleme ve inference
   - Device yönetimi (CPU/GPU/MPS)
   - Image preprocessing
   - Risk level calculation

2. **`knowledge_base.py`** (350+ satır)
   - Kapsamlı tıbbi bilgi tabanı
   - Melanoma ve benign lezyon bilgileri
   - ABCDE kuralı
   - Model performans metrikleri

3. **`medical_preprocessor.py`** (250 satır)
   - RAG bağlam oluşturma
   - LLM prompt engineering
   - Response parsing

4. **`medical_llm_services.py`** (300 satır)
   - Multi-provider LLM entegrasyonu
   - OpenAI, Claude, Gemini desteği
   - Fallback mekanizması

5. **`main_app.py`** (400+ satır)
   - Flask web uygulaması
   - REST API endpoints
   - Error handling

6. **`utils/file_utils.py`** (200 satır)
   - Güvenli dosya yükleme
   - Validasyon ve temizleme

### 🌐 Web Templates
1. **`templates/analyze.html`** (500+ satır)
   - Modern, responsive UI
   - Drag & drop yükleme
   - Sonuç visualizasyonu

2. **`templates/404.html`**
   - Error sayfası

### 📄 Dokümantasyon
1. **`README.md`** - Ana dokümantasyon
2. **`IS_PLANI.md`** - Detaylı iş planı
3. **`MIMARI_DOKUMANTASYON.md`** - Teknik mimari
4. **`HIZLI_BASLANGIC.md`** - Hızlı başlangıç
5. **`PROJE_OZET_RAPORU.md`** - Kapsamlı analiz

### 🧪 Test ve Utility
1. **`test_system.py`** - Sistem test script'i
2. **`requirements_new.txt`** - Güncel bağımlılıklar

---

## 🎯 Hızlı Kurulum (5 Adım)

### 1. Bağımlılıkları Yükle
```bash
cd /Users/siyaksares/Developer/GitHub/cilt-kanseri-tespiti/cilt-kanseri-tespit-sistemi

# Virtual environment (önerilir)
python -m venv venv
source venv/bin/activate  # macOS/Linux

# Bağımlılıkları yükle
pip install -r requirements_new.txt
```

### 2. Modeli Kopyala
```bash
# Model klasörü oluştur
mkdir -p models

# Modeli kopyala
cp /Users/siyaksares/Developer/GitHub/cilt-kanseri-tespiti/mete/model/model-v.01/best_model.pth models/
```

### 3. Environment Variables Ayarla
```bash
# .env dosyası oluştur
cat > .env << 'EOF'
# Flask
FLASK_DEBUG=1
HOST=0.0.0.0
PORT=5005

# LLM API Keys (en az birini ekleyin)
GEMINI_API_KEY=your_gemini_key_here
# OPENAI_API_KEY=your_openai_key_here
# ANTHROPIC_API_KEY=your_anthropic_key_here

# Model
MODEL_PATH=models/best_model.pth
CONFIDENCE_THRESHOLD=0.5
EOF

# .env dosyasını düzenle ve gerçek API key'leri ekle
nano .env  # veya vi .env
```

**API Key Alma:**
- **Gemini** (önerilen, ucuz): https://aistudio.google.com/app/apikey
- OpenAI: https://platform.openai.com/api-keys
- Anthropic: https://console.anthropic.com/

### 4. Sistem Testini Çalıştır
```bash
python test_system.py
```

**Beklenen Çıktı:**
```
✅ TÜM TESTLER BAŞARILI! Sistem hazır.
```

### 5. Uygulamayı Başlat
```bash
python main_app.py
```

**Çıktı:**
```
🏥 Cilt Kanseri Tespit Sistemi Başlatılıyor...
✅ Model yüklendi: cpu
🚀 Sunucu başlatılıyor: http://0.0.0.0:5005
```

Tarayıcıda aç: **http://localhost:5005/analyze**

---

## 🧪 Test Etme

### Sistemi Test Et
```bash
python test_system.py
```

### Model Dosyası Test
```bash
# Model'in varlığını kontrol et
ls -lh models/best_model.pth

# Beklenen: ~90 MB
```

### API Test
```bash
# Health check
curl http://localhost:5005/api/health

# Model info
curl http://localhost:5005/api/model_info
```

---

## 📁 Proje Yapısı

```
cilt-kanseri-tespit-sistemi/
├── main_app.py                 # Flask uygulaması ⭐
├── model_handler.py            # PyTorch model
├── knowledge_base.py           # Tıbbi bilgi tabanı
├── medical_preprocessor.py     # RAG & Prompts
├── medical_llm_services.py     # LLM entegrasyonu
├── test_system.py              # Sistem testi
├── 
├── models/
│   └── best_model.pth          # Model (kopyalanmalı)
│
├── templates/
│   ├── analyze.html            # Ana analiz sayfası ⭐
│   └── 404.html
│
├── static/
│   └── (CSS/JS dosyaları)
│
├── utils/
│   ├── __init__.py
│   └── file_utils.py           # Dosya işlemleri
│
├── uploads/                    # Yüklenen dosyalar
├── logs/                       # Log dosyaları
│
└── Dokümantasyon/
    ├── README.md
    ├── IS_PLANI.md
    ├── MIMARI_DOKUMANTASYON.md
    ├── HIZLI_BASLANGIC.md
    └── PROJE_OZET_RAPORU.md
```

---

## 🎨 Özellikler

### ✅ Tamamlanan Özellikler

1. **Model Entegrasyonu**
   - ✅ PyTorch model yükleme
   - ✅ Image preprocessing
   - ✅ Inference engine
   - ✅ Risk level calculation

2. **RAG Sistemi**
   - ✅ Kapsamlı tıbbi bilgi tabanı
   - ✅ Dinamik bağlam oluşturma
   - ✅ Melanoma & benign bilgileri

3. **LLM Entegrasyonu**
   - ✅ OpenAI GPT-4o desteği
   - ✅ Claude Sonnet desteği
   - ✅ Gemini Flash desteği (önerilen)
   - ✅ Fallback mekanizması

4. **Flask API**
   - ✅ /api/upload_image
   - ✅ /api/analyze
   - ✅ /api/delete
   - ✅ /api/health
   - ✅ Error handling

5. **Web Arayüzü**
   - ✅ Modern responsive design
   - ✅ Drag & drop upload
   - ✅ Sonuç visualizasyonu
   - ✅ LLM açıklamaları

6. **Güvenlik**
   - ✅ File validation
   - ✅ Size limits (10 MB)
   - ✅ Magic number check
   - ✅ Auto-deletion (24 saat)

---

## 🔑 API Endpoints

### GET /api/health
Sistem durumu kontrolü

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu",
  "version": "v.01"
}
```

### POST /api/upload_image
Görüntü yükleme

**Request:** multipart/form-data
- `file`: Image file

**Response:**
```json
{
  "success": true,
  "file_id": "abc123.jpg",
  "file_size_mb": 1.5
}
```

### POST /api/analyze
Görüntü analizi

**Request:**
```json
{
  "file_id": "abc123.jpg",
  "provider": "gemini",
  "include_llm": true
}
```

**Response:**
```json
{
  "success": true,
  "prediction": {
    "class": "melanoma",
    "confidence": 0.87,
    "risk_level": "high",
    "probabilities": {
      "benign": 0.13,
      "melanoma": 0.87
    }
  },
  "llm_explanation": {
    "clinical_interpretation": "...",
    "recommendations": [...],
    "risk_assessment": "...",
    "next_steps": [...],
    "warnings": [...]
  }
}
```

---

## 💡 Kullanım Örnekleri

### Web Arayüzü Kullanımı

1. **Tarayıcıda Aç:** http://localhost:5005/analyze
2. **Görüntü Yükle:** Drag & drop veya tıkla
3. **Analiz Et:** "Analiz Et" butonuna bas
4. **Sonuçları İncele:**
   - Tahmin: Benign/Melanoma
   - Güven skoru
   - Risk seviyesi
   - LLM açıklaması

### Python ile API Kullanımı

```python
import requests

# 1. Görüntü yükle
with open('lesion.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:5005/api/upload_image',
        files={'file': f}
    )
    file_id = response.json()['file_id']

# 2. Analiz et
response = requests.post(
    'http://localhost:5005/api/analyze',
    json={
        'file_id': file_id,
        'provider': 'gemini',
        'include_llm': True
    }
)

result = response.json()
print(f"Tahmin: {result['prediction']['class']}")
print(f"Güven: {result['prediction']['confidence']:.2%}")
print(f"Risk: {result['prediction']['risk_level']}")
```

---

## ⚠️ Önemli Notlar

### Yasal Uyarı
🏥 **DİKKAT**: Bu sistem tıbbi cihaz DEĞİLDİR!
- ❌ Kesin tanı aracı olarak kullanılamaz
- ✅ Sadece karar destek aracıdır
- 🩺 Her pozitif sonuç dermatolojik muayene gerektirir

### Model Limitasyonları
- **Precision**: %47.51 (yüksek false positive)
- **Recall**: %85.95 (iyi melanoma yakalama)
- **AUC**: 0.9233 (mükemmel ayırt etme)

### Veri Güvenliği
- Yüklenen dosyalar 24 saat sonra otomatik silinir
- Hasta bilgileri loglanmaz
- HTTPS kullanımı önerilir (production)

---

## 🐛 Sorun Giderme

### Problem: Model dosyası bulunamadı
**Çözüm:**
```bash
cp /Users/siyaksares/Developer/GitHub/cilt-kanseri-tespiti/mete/model/model-v.01/best_model.pth models/
```

### Problem: LLM API hatası
**Çözüm:**
- API key'leri kontrol et (.env dosyası)
- Internet bağlantısını kontrol et
- Fallback provider dene (Gemini → OpenAI → Claude)

### Problem: Port zaten kullanımda
**Çözüm:**
```bash
# Port 5005'i kullanan process'i bul ve kapat
lsof -ti:5005 | xargs kill -9

# Veya farklı port kullan
PORT=5006 python main_app.py
```

### Problem: PyTorch MPS hatası (Apple Silicon)
**Çözüm:**
```bash
# .env dosyasında device'ı CPU'ya çevir
DEVICE=cpu
```

---

## 📊 Performans

### Model Metrikleri
- Accuracy: 82.31%
- Precision: 47.51%
- Recall: 85.95%
- F1-Score: 61.19%
- AUC: 0.9233 ⭐

### API Response Times
- Image upload: < 500ms
- Model inference: 1-2 seconds
- LLM explanation: 2-5 seconds
- **Total**: ~5-8 seconds

---

## 🚀 Sonraki Adımlar

### Kısa Vadeli İyileştirmeler
1. Test görüntüleri ekle (melanoma/benign örnekleri)
2. About sayfası oluştur
3. PDF rapor oluşturma
4. Batch processing desteği

### Orta Vadeli
1. Model threshold optimizasyonu
2. Ensemble model
3. Grad-CAM visualization
4. Database entegrasyonu

### Uzun Vadeli
1. Mobile app
2. Clinical validation
3. Multi-center deployment
4. Regulatory approval

---

## 📞 Destek ve İletişim

- **Dokümantasyon**: Bu klasördeki MD dosyaları
- **Test Script**: `python test_system.py`
- **Log Dosyaları**: `logs/app.log`

---

## ✅ Checklist

Sistemi çalıştırmadan önce kontrol edin:

- [ ] Python 3.9+ yüklü
- [ ] Virtual environment oluşturuldu
- [ ] Bağımlılıklar yüklendi (`pip install -r requirements_new.txt`)
- [ ] Model dosyası kopyalandı (`models/best_model.pth`)
- [ ] .env dosyası oluşturuldu
- [ ] En az bir LLM API key tanımlandı
- [ ] Sistem testi başarılı (`python test_system.py`)

Hepsi tamam mı? 🎉

```bash
python main_app.py
```

**🏥 Haydi, melanoma tespitinde fark yaratılım!**

---

**Son Güncelleme**: 17 Ekim 2025  
**Durum**: ✅ HAZIR - Tüm TODO'lar tamamlandı!

