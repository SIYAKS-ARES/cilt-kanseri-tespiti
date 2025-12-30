# 🏥 Cilt Kanseri Tespit Sistemi

> Yapay Zeka Destekli Melanoma Tespit ve Karar Destek Sistemi

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Development-red.svg)]()

---

## 📋 İçindekiler

- [Genel Bakış](#-genel-bakış)
- [Özellikler](#-özellikler)
- [Model Performansı](#-model-performansı)
- [Hızlı Başlangıç](#-hızlı-başlangıç)
- [Dokümantasyon](#-dokümantasyon)
- [Mimari](#-mimari)
- [Kullanım](#-kullanım)
- [Güvenlik](#-güvenlik)
- [Katkıda Bulunma](#-katkıda-bulunma)
- [Lisans](#-lisans)
- [İletişim](#-iletişim)

---

## 🎯 Genel Bakış

**Cilt Kanseri Tespit Sistemi**, doktorların cilt lezyonlarını (özellikle melanoma) değerlendirmesine yardımcı olan yapay zeka destekli bir **karar destek sistemi**dir.

### Sistem Ne Yapar?

1. **Görüntü Analizi**: Cilt lezyon görüntülerini analiz eder
2. **Sınıflandırma**: Benign (iyi huylu) veya Melanoma (kötü huylu) olarak sınıflandırır
3. **Güven Skorları**: Tahmin güvenilirliğini belirtir
4. **LLM Açıklamaları**: Yapay zeka sonuçlarını tıbbi terimlerle açıklar
5. **Risk Değerlendirmesi**: Düşük/Orta/Yüksek risk seviyesi belirtir

### ⚠️ ÖNEMLİ UYARI

**Bu sistem tıbbi cihaz DEĞİLDİR!**

- ❌ Kesin tanı aracı olarak kullanılamaz
- ✅ Karar destek aracı olarak kullanılmalıdır
- 🩺 Her pozitif sonuç dermatolojik muayene ile doğrulanmalıdır
- 📋 Sonuçlar, klinik değerlendirmeyi destekler, yerine geçmez

---

## ✨ Özellikler

### 🤖 Yapay Zeka Modeli
- **Model**: PyTorch tabanlı CNN (best_model.pth)
- **Sınıflar**: Benign / Melanoma (Binary Classification)
- **Input**: 224x224 veya 299x299 RGB görüntüler
- **Output**: Sınıf tahmini + Güven skorları

### 🧠 LLM Entegrasyonu
- **Multi-Provider**: OpenAI GPT-4o, Claude Sonnet, Gemini Flash
- **Tıbbi Açıklamalar**: Dermatoloji uzmanı persona ile
- **RAG Sistemi**: Dinamik tıbbi bilgi tabanı
- **Yapılandırılmış Çıktı**: Açıklama, Öneriler, Risk Değerlendirmesi

### 🖥️ Web Arayüzü
- **Modern UI**: Bootstrap 5 ile responsive tasarım
- **Görüntü Yükleme**: Drag & drop desteği
- **Sonuç Gösterimi**: Charts, gauges, risk göstergeleri
- **Mobil Uyumlu**: Tüm cihazlarda çalışır

### 🔐 Güvenlik
- **Dosya Validasyonu**: Magic number check, size limits
- **Rate Limiting**: API abuse koruması
- **Auto-Deletion**: 24 saat sonra otomatik dosya silme
- **Privacy**: Hasta bilgileri loglanmaz

---

## 📊 Model Performansı

### Test Sonuçları (45,534 görüntü)

| Metrik | Değer | Açıklama |
|--------|-------|----------|
| **Accuracy** | 82.31% | Genel doğruluk oranı |
| **Precision** | 47.51% | Melanoma tahminlerinin kesinliği |
| **Recall** | 85.95% | Melanoma vakalarını yakalama oranı |
| **F1-Score** | 61.19% | Precision ve Recall'un dengesi |
| **AUC** | 0.9233 | **Mükemmel** sınıflandırma gücü |
| **Sensitivity** | 85.95% | Melanoma tespit hassasiyeti |
| **Specificity** | 81.61% | Benign vakaları doğru tanıma |

### Confusion Matrix

|  | Tahmin: Benign | Tahmin: Melanoma |
|---|---|---|
| **Gerçek: Benign** | 31,130 ✅ | 7,016 ❌ |
| **Gerçek: Melanoma** | 1,038 ❌ | 6,350 ✅ |

### Klinik Yorum

✅ **Güçlü Yönler**:
- Yüksek Recall (85.95%): Melanoma vakalarının çoğunu yakalıyor
- Mükemmel AUC (0.9233): Güvenilir risk skorlaması
- İyi Specificity (81.61%): Benign vakaları doğru tanıyor

⚠️ **Dikkat Edilmesi Gerekenler**:
- Düşük Precision (47.51%): Yüksek false positive oranı
- Her pozitif melanoma tahmini için ikincil değerlendirme şart
- Kesin tanı için histopatolojik inceleme gerekli

### Önerilen Kullanım

```
┌─────────────────────────────────┐
│  Model Taraması (İlk Değerlendirme) │
│  - Yüksek risk → Dermatoloğa yönlendir │
│  - Düşük risk → Takip öner       │
└─────────────────────────────────┘
                ↓
┌─────────────────────────────────┐
│  Dermatolojik Muayene            │
│  - Klinik değerlendirme          │
│  - Dermoskopi                    │
└─────────────────────────────────┘
                ↓
┌─────────────────────────────────┐
│  Gerekirse Biyopsi ve Histopatoloji │
│  - Kesin tanı                    │
└─────────────────────────────────┘
```

---

## 🚀 Hızlı Başlangıç

### Ön Gereksinimler

- Python 3.9 veya üzeri
- pip (Python package manager)
- 8 GB RAM (minimum)
- 2 GB disk alanı

### Kurulum

```bash
# 1. Repoyu klonla (veya indir)
cd /Users/siyaksares/Developer/GitHub/cilt-kanseri-tespiti/cilt-kanseri-tespit-sistemi

# 2. Virtual environment oluştur
python -m venv venv
source venv/bin/activate  # macOS/Linux
# veya
venv\Scripts\activate  # Windows

# 3. Bağımlılıkları yükle
pip install -r requirements.txt

# 4. Model dosyasını kopyala
mkdir -p models
cp ../mete/model/model-v.01/best_model.pth models/

# 5. Environment variables ayarla
cp .env.example .env
# .env dosyasını düzenle ve API key'lerini ekle
```

### .env Dosyası

```bash
# Flask
FLASK_DEBUG=1
HOST=0.0.0.0
PORT=5005

# LLM API Keys
OPENAI_API_KEY=your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here
GEMINI_API_KEY=your_gemini_key_here

# Model
MODEL_PATH=models/best_model.pth
CONFIDENCE_THRESHOLD=0.5
```

### Çalıştırma

```bash
python app.py
```

Tarayıcınızda açın: **http://localhost:5005**

**Detaylı kurulum için**: [HIZLI_BASLANGIC.md](HIZLI_BASLANGIC.md)

---

## 📚 Dokümantasyon

Proje kapsamlı dokümantasyona sahiptir:

| Doküman | Açıklama |
|---------|----------|
| [README.md](README.md) | Genel bakış (bu dosya) |
| [HIZLI_BASLANGIC.md](HIZLI_BASLANGIC.md) | Kurulum ve çalıştırma rehberi |
| [IS_PLANI.md](IS_PLANI.md) | Detaylı iş planı ve görev listesi |
| [MIMARI_DOKUMANTASYON.md](MIMARI_DOKUMANTASYON.md) | Teknik mimari ve implementasyon detayları |
| [PROJE_OZET_RAPORU.md](PROJE_OZET_RAPORU.md) | Kapsamlı proje analizi ve raporu |

---

## 🏗️ Mimari

### Sistem Mimarisi

```
┌─────────────────────────────────────────┐
│         FRONTEND (Web UI)                │
│  • Görüntü Yükleme                       │
│  • Sonuç Gösterimi                       │
│  • Visualizasyonlar                      │
└─────────────────────────────────────────┘
                  ↕ HTTP/REST
┌─────────────────────────────────────────┐
│         BACKEND (Flask API)              │
│  • /api/upload_image                    │
│  • /api/analyze                         │
│  • /api/get_explanation                 │
└─────────────────────────────────────────┘
                  ↕
┌─────────────────────────────────────────┐
│      MODEL LAYER (PyTorch)               │
│  • Model Loading                        │
│  • Image Preprocessing                  │
│  • Inference Engine                     │
└─────────────────────────────────────────┘
                  ↕
┌─────────────────────────────────────────┐
│      RAG LAYER (Knowledge Base)          │
│  • Melanoma Bilgileri                   │
│  • Risk Faktörleri                      │
│  • ABCDE Kuralı                         │
└─────────────────────────────────────────┘
                  ↕
┌─────────────────────────────────────────┐
│      LLM LAYER (OpenAI/Claude/Gemini)    │
│  • Medical Prompts                      │
│  • Structured Output                    │
└─────────────────────────────────────────┘
```

### Temel Bileşenler

| Dosya | Açıklama |
|-------|----------|
| `app.py` | Flask uygulaması ve route'lar |
| `model_handler.py` | PyTorch model yükleme ve inference |
| `preprocessor.py` | RAG context builder ve formatlanması |
| `llm_services.py` | Multi-LLM entegrasyonu |
| `knowledge_base.py` | Tıbbi bilgi tabanı |
| `templates/` | HTML şablonları |
| `static/` | CSS, JavaScript, images |
| `models/` | Model dosyaları (best_model.pth) |

**Detaylı mimari**: [MIMARI_DOKUMANTASYON.md](MIMARI_DOKUMANTASYON.md)

---

## 💻 Kullanım

### Web Arayüzü

1. **Ana Sayfa**: http://localhost:5005
2. **Görüntü Yükle**: Drag & drop veya dosya seç
3. **Analiz Et**: Butona tıkla
4. **Sonuçları İncele**:
   - Tahmin: Benign / Melanoma
   - Güven skoru
   - Risk seviyesi
   - LLM açıklaması

### API Kullanımı

#### 1. Görüntü Yükleme

```bash
curl -X POST \
  -F "file=@lesion_image.jpg" \
  http://localhost:5005/api/upload_image
```

**Response**:
```json
{
  "success": true,
  "file_id": "abc123-...",
  "preview_url": "/uploads/preview/abc123.jpg"
}
```

#### 2. Analiz

```bash
curl -X POST \
  -H "Content-Type: application/json" \
  -d '{
    "file_id": "abc123-...",
    "provider": "openai"
  }' \
  http://localhost:5005/api/analyze
```

**Response**:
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

#### 3. Health Check

```bash
curl http://localhost:5005/health
```

---

## 🔐 Güvenlik

### Dosya Güvenliği
- ✅ Magic number validation (gerçek dosya tipi kontrolü)
- ✅ Dosya boyutu limiti (10 MB)
- ✅ Güvenli dosya adı (UUID)
- ✅ Allowed extensions (PNG, JPG, JPEG only)

### API Güvenliği
- ✅ Rate limiting (abuse koruması)
- ✅ Input validation
- ✅ Error handling (güvenli error messages)
- ✅ CORS configuration

### Veri Gizliliği
- ✅ **Auto-deletion**: Yüklenen dosyalar 24 saat sonra otomatik silinir
- ✅ **No logging**: Hasta bilgileri hiçbir zaman loglanmaz
- ✅ **HTTPS**: Production'da zorunlu
- ✅ **Session management**: Güvenli session handling

### Compliance
- 🏥 HIPAA aware
- 🇪🇺 GDPR compatible
- 🇹🇷 KVKK uyumlu
- 📋 ISO 27001 aligned

**Not**: Production deployment için yasal danışmanlık alınması önerilir.

---

## 🧪 Test

### Unit Tests

```bash
pytest tests/test_model_handler.py
pytest tests/test_preprocessor.py
pytest tests/test_llm_services.py
```

### Integration Tests

```bash
pytest tests/test_api.py
```

### Test Coverage

```bash
pytest --cov=. --cov-report=html
```

**Not**: Test dosyaları henüz geliştirilmektedir.

---

## 🛠️ Geliştirme

### Geliştirme Ortamı

```bash
# Debug mode
export FLASK_DEBUG=1
python app.py

# Auto-reload on code changes
flask run --reload
```

### Kod Standartları

- **Python**: PEP 8
- **Docstrings**: Google style
- **Type hints**: Encouraged
- **Comments**: Türkçe kabul edilir

### Git Workflow

```bash
# Feature branch
git checkout -b feature/yeni-ozellik

# Commit
git commit -m "feat: yeni özellik eklendi"

# Push
git push origin feature/yeni-ozellik

# Pull request oluştur
```

---

## 🤝 Katkıda Bulunma

Katkılarınızı bekliyoruz! Lütfen şu adımları izleyin:

1. **Fork** edin
2. **Feature branch** oluşturun (`git checkout -b feature/amazing-feature`)
3. **Commit** edin (`git commit -m 'feat: amazing feature'`)
4. **Push** edin (`git push origin feature/amazing-feature`)
5. **Pull Request** açın

### Katkı Alanları

- 🐛 Bug fixes
- ✨ Yeni özellikler
- 📝 Dokümantasyon iyileştirmeleri
- 🧪 Test coverage artırımı
- 🌐 Çeviriler
- 🎨 UI/UX iyileştirmeleri

---

## 📈 Yol Haritası

### v.01 (Mevcut) - MVP
- [x] Temel model entegrasyonu
- [x] Flask API
- [x] Web UI
- [x] LLM entegrasyonu
- [x] Dokümantasyon

### v.02 (Yakında) - İyileştirmeler
- [ ] Threshold optimizasyonu
- [ ] Ensemble model
- [ ] Test-time augmentation
- [ ] PDF rapor oluşturma
- [ ] Grad-CAM visualization

### v.03 (Gelecek) - Gelişmiş Özellikler
- [ ] Multi-class classification
- [ ] Metadata integration (yaş, cinsiyet, lokasyon)
- [ ] Comparison tool (önceki görüntülerle karşılaştırma)
- [ ] Database integration
- [ ] User management

### v.04 (Uzun Vadeli) - Production
- [ ] Mobile app (iOS/Android)
- [ ] Telediagnosis sistemi
- [ ] Clinical validation studies
- [ ] Regulatory approval (CE/FDA)
- [ ] Multi-center deployment

---

## 📄 Lisans

Bu proje [MIT License](LICENSE) altında lisanslanmıştır.

**NOT**: Model ve eğitim verisi farklı lisanslara sahip olabilir. Commercial use için lisans kontrolü yapılmalıdır.

---

## 🙏 Teşekkürler

Bu proje şu kaynakları kullanmaktadır:

- **Model Training**: Kaggle ISIC 2024 Dataset
- **Architecture Inspiration**: Anlamlandırma Sistemi (TİD Çeviri Sistemi)
- **LLM Providers**: OpenAI, Anthropic, Google
- **Frameworks**: PyTorch, Flask, Bootstrap

### Referanslar

1. **Esteva et al. (2017)**: "Dermatologist-level classification of skin cancer with deep neural networks." *Nature*, 542(7639), 115-118.

2. **Haenssle et al. (2018)**: "Man against machine: diagnostic performance of a deep learning CNN for dermoscopic melanoma recognition." *Annals of Oncology*, 29(8), 1836-1842.

3. **Brinker et al. (2019)**: "Deep learning outperformed 136 of 157 dermatologists in a head-to-head dermoscopic melanoma image classification task." *European Journal of Cancer*, 113, 47-54.

---

## 📞 İletişim

### Proje Sahibi
**Sıya Aksareş**  
📧 Email: [email]  
🐙 GitHub: [@username]  
🔗 LinkedIn: [profile]

### Destek
- 🐛 **Bug Report**: GitHub Issues
- 💡 **Feature Request**: GitHub Discussions
- 📧 **Email**: support@example.com
- 📚 **Docs**: [documentation-url]

---

## ⚖️ Yasal Uyarı

**UYARI**: Bu yazılım tıbbi cihaz değildir ve tanı aracı olarak kullanılamaz.

Bu sistem:
- ❌ Kesin tanı YAPAMAZ
- ❌ Doktor muayenesinin YERİNE GEÇEMEZ
- ❌ Tedavi önerisi SUNAMAZ
- ✅ Sadece KARAR DESTEK aracıdır
- ✅ Klinik değerlendirmeyi DESTEKLER

Her zaman bir dermatoloji uzmanına danışın. Sistem sonuçları için hiçbir garanti verilmez. Kullanıcılar tüm riski üstlenir.

---

## 📊 İstatistikler

![GitHub stars](https://img.shields.io/github/stars/username/repo?style=social)
![GitHub forks](https://img.shields.io/github/forks/username/repo?style=social)
![GitHub issues](https://img.shields.io/github/issues/username/repo)
![GitHub pull requests](https://img.shields.io/github/issues-pr/username/repo)

---

## 🌟 Yıldız Verin!

Bu projeyi yararlı bulduysanız, lütfen bir ⭐ verin!

---

**Son Güncelleme**: 17 Ekim 2025  
**Versiyon**: 1.0.0  
**Durum**: 🟡 Development

---

**Made with ❤️ for better healthcare**

🏥 **Cilt kanseri erken tespiti hayat kurtarır!**

