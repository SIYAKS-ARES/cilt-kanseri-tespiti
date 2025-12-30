# 🏥 Cilt Kanseri Tespit Sistemi - İş Planı

## 📋 Proje Özeti

Bu proje, **TÜRKİYE'deki doktorların cilt kanseri (melanoma) tespitinde kullanabilecekleri** bir yapay zeka destekli web tabanlı sistemdir. Sistem, doktorların yüklediği cilt lezyon görüntülerini analiz ederek:

1. **Melanoma/Benign Sınıflandırması** yapar
2. **Güven skorları** ile sonuç verir
3. **LLM ile detaylı açıklamalar** sunar
4. **RAG sistemi ile tıbbi bilgi desteği** sağlar

---

## 🎯 Mevcut Sistem Analizi (Anlamlandırma Sistemi)

### Güçlü Yönler
✅ **Video/Frame İşleme**: MediaPipe ile keypoint extraction  
✅ **Sequence Modeli**: BiLSTM + Attention (60 frame, 282 boyut)  
✅ **RAG-REGEX Sistemi**: Dinamik bağlam zenginleştirme  
✅ **Multi-LLM Desteği**: OpenAI, Claude, Gemini entegrasyonu  
✅ **Flask API**: REST endpoints (/api/process_frames, /api/process_video)  
✅ **Web UI**: Modern Bootstrap 5 arayüzü  
✅ **Gerçek Zamanlı İşleme**: Frame-by-frame analiz  

### Adapte Edilecek Bileşenler

| Bileşen | Orijinal Kullanım | Yeni Kullanım |
|---------|------------------|---------------|
| `local_model_handler.py` | TensorFlow işaret dili modeli | PyTorch cilt kanseri modeli |
| `preprocessor.py` | TİD token ön işleme | Tıbbi sonuç formatlanması |
| `llm_services.py` | İşaret dili çevirisi | Tıbbi açıklama üretimi |
| `app.py` | Video frame işleme | Statik görüntü analizi |
| Web UI | Video/kamera arayüzü | Görüntü yükleme arayüzü |

---

## 🏗️ Yeni Sistem Mimarisi

```
┌─────────────────────────────────────────────────────────────┐
│                    WEB ARAYÜZÜ (Frontend)                    │
│  - Görüntü Yükleme                                           │
│  - Sonuç Gösterimi (Benign/Melanoma)                        │
│  - Güven Skorları ve Görselleştirme                         │
│  - LLM Açıklamaları                                          │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   FLASK API (Backend)                        │
│  Endpoints:                                                  │
│    POST /api/upload_image    - Görüntü yükleme              │
│    POST /api/analyze         - Analiz başlatma              │
│    GET  /api/get_result/{id} - Sonuç sorgulama              │
│    POST /api/get_explanation - LLM açıklaması               │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│               MODEL HANDLER (model_handler.py)               │
│  - PyTorch Model Yükleme (best_model.pth)                   │
│  - Görüntü Preprocessing                                     │
│  - Inference (Benign vs Melanoma)                           │
│  - Confidence Scores                                         │
│  - Top-K Tahminler                                           │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              MEDICAL PREPROCESSOR (preprocessor.py)          │
│  - Sonuç Formatlanması                                       │
│  - RAG Bağlamı Oluşturma                                     │
│  - Tıbbi Terminoloji Dönüşümü                               │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              LLM SERVICES (llm_services.py)                  │
│  - OpenAI / Claude / Gemini                                  │
│  - Tıbbi Açıklama Promptları                                │
│  - Yapılandırılmış Çıktı Parsing                            │
└─────────────────────────────────────────────────────────────┘
```

---

## 📊 Model Detayları

### Mevcut Model Performansı (v.01)

| Metrik | Değer | Yorum |
|--------|-------|-------|
| **Accuracy** | 82.31% | Genel doğruluk |
| **Precision** | 47.51% | Melanoma tahminlerinin kesinliği |
| **Recall** | 85.95% | Melanoma vakalarını yakalama oranı |
| **F1-Score** | 61.19% | Dengelenmiş metrik |
| **AUC** | 0.9233 | Mükemmel ayrım gücü |
| **Sensitivity** | 85.95% | Melanoma tespit hassasiyeti |
| **Specificity** | 81.61% | Benign vakaları doğru tanıma |

### Klinik İmplikasyonlar

✅ **Yüksek Recall (85.95%)**: Melanoma vakalarının büyük çoğunluğunu yakalıyor  
⚠️ **Düşük Precision (47.51%)**: False positive oranı yüksek (ikincil değerlendirme gerekli)  
✅ **Mükemmel AUC (0.9233)**: Güvenilir risk skorlaması yapılabilir  

### Önerilen Kullanım

```
Model → İLK TARAMA ARACI olarak kullanılmalı
        ↓
     Yüksek Risk Tespit
        ↓
     Dermatolojik Muayene
        ↓
     Gerekirse Biyopsi
```

---

## 🛠️ Detaylı Görev Listesi

### Faz 1: Temel Altyapı (1-2 Gün) ✅ ÖNCELIK

#### 1.1 Model Entegrasyonu
- [ ] **model_handler.py** oluştur
  - PyTorch model yükleme (`best_model.pth`)
  - Model mimarisi tanımlama (ResNet/EfficientNet vb.)
  - Device yönetimi (CPU/GPU/MPS)
  
- [ ] **image_processor.py** oluştur
  - Görüntü yükleme (PIL/OpenCV)
  - Resize & Normalization
  - Tensor dönüşümü
  - Data augmentation (test-time)
  
- [ ] **inference.py** oluştur
  - Forward pass
  - Probability hesaplama
  - Confidence scoring
  - Top-K predictions

**Çıktı Formatı**:
```python
{
    "prediction": "melanoma",  # veya "benign"
    "confidence": 0.87,
    "probabilities": {
        "benign": 0.13,
        "melanoma": 0.87
    },
    "threshold_met": True,
    "risk_level": "high"  # low/medium/high
}
```

#### 1.2 Flask API Temel Yapısı
- [ ] **app.py** güncelle
  - Statik görüntü upload endpoint'i
  - File validation (JPEG/PNG, max 10MB)
  - Temporary file handling
  - Error handling
  
- [ ] **routes/** klasörü oluştur
  - `upload_routes.py` - Dosya yükleme
  - `analysis_routes.py` - Model analizi
  - `llm_routes.py` - LLM açıklamaları

#### 1.3 Güvenlik ve Validasyon
- [ ] Dosya tipi kontrolü (only images)
- [ ] Dosya boyutu limiti (max 10MB)
- [ ] Güvenli dosya adı (UUID)
- [ ] Rate limiting
- [ ] CORS ayarları

---

### Faz 2: RAG ve Bilgi Tabanı (1 Gün)

#### 2.1 Tıbbi Bilgi Tabanı
- [ ] **knowledge_base.py** oluştur
  - Melanoma bilgileri
  - Benign lezyon tipleri
  - Risk faktörleri
  - Dermoskopi terimleri

**Örnek RAG Bilgi Tabanı**:
```python
MEDICAL_KNOWLEDGE_BASE = {
    "melanoma": {
        "definition": "Melanoma, melanosit hücrelerinden köken alan kötü huylu bir cilt kanseri türüdür.",
        "risk_factors": [
            "Aşırı güneş maruziyeti",
            "Ailede melanoma öyküsü",
            "Açık ten rengi",
            "Çok sayıda ben",
            "Güneş yanıkları geçmişi"
        ],
        "abcde_rule": {
            "A": "Asimetri - Benin iki yarısı birbirine benzemez",
            "B": "Border (Sınır) - Düzensiz, keskin olmayan kenarlar",
            "C": "Color (Renk) - Çeşitli renk tonları",
            "D": "Diameter (Çap) - 6mm'den büyük",
            "E": "Evolution (Değişim) - Boyut, şekil veya renk değişimi"
        },
        "recommended_action": "Dermatolojik muayene ve gerekirse biyopsi önerilir."
    },
    "benign": {
        "definition": "Benign lezyonlar, iyi huylu cilt değişiklikleridir ve genellikle zararsızdır.",
        "types": [
            "Nevus (Ben)",
            "Seboreik keratoz",
            "Dermatofibroma",
            "Lentigo"
        ],
        "monitoring": "Periyodik kontrol önerilir. Değişim gözlenirse doktora başvurun."
    }
}
```

#### 2.2 Dinamik Bağlam Oluşturma
- [ ] **preprocessor.py** güncelle
  - Model sonucuna göre bağlam seçimi
  - Güven skoruna göre öneri seviyesi
  - Hasta bilgisi entegrasyonu (opsiyonel)

---

### Faz 3: LLM Entegrasyonu (1 Gün)

#### 3.1 Prompt Engineering
- [ ] **prompts.py** oluştur
  - Tıbbi açıklama promptları
  - Persona: Dermatoloji uzmanı
  - Few-shot örnekler
  - Çıktı formatı

**Örnek Prompt Şablonu**:
```python
MEDICAL_EXPLANATION_PROMPT = """
# GÖREV: DERMATOLOJIK GÖRÜNTÜ ANALİZİ AÇIKLAMA

## KİMLİK (PERSONA)
Sen 15 yıllık deneyime sahip, dermoskopi ve cilt kanseri tespitinde uzman bir dermatoloji doktorusun.

## GÖREV
Aşağıdaki yapay zeka model sonucunu, Türkiye'deki bir doktor için anlaşılır ve profesyonel bir dille açıkla.

## MODEL SONUÇLARI
- **Tahmin**: {prediction}
- **Güven Skoru**: {confidence:.2%}
- **Risk Seviyesi**: {risk_level}
- **Olasılıklar**: Benign: {prob_benign:.2%}, Melanoma: {prob_melanoma:.2%}

## DİNAMİK BAĞLAM
{rag_context}

## İSTENEN ÇIKTI FORMATI
Açıklama: [Model sonucunu klinik terimlerle açıkla]
Öneriler: [Doktor için somut öneriler]
Risk Değerlendirmesi: [Hastanın risk profilini değerlendir]
Sonraki Adımlar: [Önerilen klinik adımlar]
Dikkat Edilmesi Gerekenler: [Önemli uyarılar]

---

Lütfen yukarıdaki formata uygun, profesyonel ve bilimsel bir açıklama üret.
"""
```

#### 3.2 LLM Service Güncellemeleri
- [ ] **llm_services.py** güncelle
  - Yeni prompt şablonları
  - Structured output parsing
  - Error handling
  - Retry logic

---

### Faz 4: Web Arayüzü (2 Gün)

#### 4.1 Frontend Tasarımı
- [ ] **templates/index.html** güncelle
  - Cilt kanseri teması
  - Görüntü upload alanı
  - Drag & drop desteği
  - Preview gösterimi

- [ ] **templates/results.html** oluştur
  - Tahmin sonuçları
  - Güven skorları (gauge chart)
  - Risk seviyesi göstergesi
  - LLM açıklamaları
  - Confusion matrix referansı

- [ ] **templates/info.html** oluştur
  - Sistem hakkında bilgi
  - Melanoma bilgileri
  - ABCDE kuralı
  - Kullanım kılavuzu

#### 4.2 JavaScript İşlevselliği
- [ ] **static/main.js** güncelle
  - Dosya yükleme
  - Progress bar
  - AJAX istekleri
  - Sonuç render etme
  - Chart.js entegrasyonu

#### 4.3 Görselleştirmeler
- [ ] **static/visualizations.js** oluştur
  - Confidence gauge chart
  - Probability distribution
  - ROC curve gösterimi
  - Risk level indicator

---

### Faz 5: Test ve Optimizasyon (1 Gün)

#### 5.1 Test Senaryoları
- [ ] **test_images/** klasörü
  - Melanoma örnekleri (5-10 adet)
  - Benign örnekleri (5-10 adet)
  - Edge cases (düşük kalite, blur vb.)

- [ ] **test_model.py** oluştur
  - Batch testing
  - Performance metrics
  - Response time ölçümü

#### 5.2 Performans Optimizasyonu
- [ ] Model inference hızlandırma
  - Model quantization
  - ONNX conversion (opsiyonel)
  - Batch processing
  
- [ ] Caching
  - LLM response caching
  - Image preprocessing cache

#### 5.3 Error Handling
- [ ] Comprehensive error messages
- [ ] Logging system
- [ ] User-friendly error pages

---

### Faz 6: Dokümantasyon (1 Gün)

#### 6.1 Teknik Dokümantasyon
- [ ] **README.md** güncelle
  - Proje açıklaması
  - Kurulum talimatları
  - API dokümantasyonu
  - Örnek kullanımlar

- [ ] **KULLANIM_KILAVUZU.md** oluştur
  - Doktorlar için rehber
  - Adım adım kullanım
  - Sonuçları yorumlama
  - Sınırlamalar ve uyarılar

- [ ] **API_DOCUMENTATION.md** oluştur
  - Endpoint listesi
  - Request/Response örnekleri
  - Error codes
  - Rate limits

#### 6.2 Klinik Dokümantasyon
- [ ] **KLINIK_KULLANIM.md** oluştur
  - Model performans metrikleri
  - Klinik validasyon sonuçları
  - Kullanım senaryoları
  - Yasal uyarılar

---

## 🔑 Kritik Noktalar

### 1. Model Güvenilirliği
⚠️ **DİKKAT**: Model %47.51 precision ile false positive oranı yüksek
- **Çözüm**: Her pozitif sonuç için "ikincil değerlendirme gerekli" uyarısı
- **UI**: Risk seviyesi göstergesi ekle
- **LLM**: "Bu sonuç kesin tanı değil, klinik değerlendirme gerektirir" vurgusu

### 2. Yasal ve Etik Sorumluluk
🏥 **UYARI**: Bu sistem tanı aracı DEĞİL, karar destek sistemidir
- **Disclaimer**: Her sayfada görünür uyarı
- **Logging**: Tüm analizler loglanmalı (audit trail)
- **Consent**: Kullanıcı onayı alınmalı

### 3. Veri Güvenliği
🔒 **GÜVENLİK**:
- Yüklenen görüntüler geçici olarak saklanmalı
- Analiz sonrası otomatik silme (configurable)
- HTTPS zorunlu (production)
- Hasta bilgileri asla loglanmamalı

---

## 📦 Gereksinimler (requirements.txt)

```txt
# Core
Flask>=3.0.0
python-dotenv>=1.0.1

# Deep Learning
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.0  # Pretrained models

# Image Processing
opencv-python>=4.8.0
Pillow>=10.0.0
numpy>=1.24.0

# LLM Services
openai>=1.35.0
anthropic>=0.34.0
google-generativeai>=0.8.2

# Utilities
scikit-learn>=1.3.0  # Metrics
matplotlib>=3.7.0
seaborn>=0.12.0
```

---

## 🚀 Deployment Rehberi

### Lokal Çalıştırma
```bash
# 1. Bağımlılıkları yükle
pip install -r requirements.txt

# 2. Environment variables
export OPENAI_API_KEY=your_key_here
export FLASK_DEBUG=1
export HOST=0.0.0.0
export PORT=5005

# 3. Modeli kopyala
cp /Users/siyaksares/Developer/GitHub/cilt-kanseri-tespiti/mete/model/model-v.01/best_model.pth \
   cilt-kanseri-tespit-sistemi/models/

# 4. Uygulamayı başlat
python app.py
```

### Production Deployment (Gelecek)
- Gunicorn ile WSGI server
- Nginx reverse proxy
- SSL sertifikası
- Docker containerization
- Cloud hosting (AWS/GCP/Azure)

---

## 📊 Beklenen Çıktı Örnekleri

### Başarılı Melanoma Tespiti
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
        "clinical_interpretation": "Model sonuçları yüksek melanoma riski göstermektedir...",
        "recommendations": [
            "Dermatolojik muayene acilen önerilir",
            "Dermoskopi yapılması gerekli",
            "Gerekirse biyopsi düşünülmelidir"
        ],
        "risk_assessment": "Yüksek risk - İvedi değerlendirme gerekli",
        "next_steps": [
            "Hasta ile görüşme",
            "Aile öyküsü sorgulaması",
            "Dermoskopik inceleme",
            "Biyopsi planlaması"
        ],
        "warnings": [
            "Bu sonuç kesin tanı değildir",
            "Klinik değerlendirme zorunludur",
            "Model %47 precision ile false positive oranı yüksektir"
        ]
    },
    "metadata": {
        "model_version": "v.01",
        "processing_time": 1.23,
        "timestamp": "2025-10-17T10:30:00Z"
    }
}
```

### Benign Lezyon Tespiti
```json
{
    "success": true,
    "prediction": {
        "class": "benign",
        "confidence": 0.92,
        "risk_level": "low",
        "probabilities": {
            "benign": 0.92,
            "melanoma": 0.08
        }
    },
    "llm_explanation": {
        "clinical_interpretation": "Lezyon iyi huylu özelliktedir...",
        "recommendations": [
            "Periyodik kontrol önerilir",
            "Değişim izlenmeli",
            "6 aylık takip uygun olabilir"
        ],
        "risk_assessment": "Düşük risk - Rutin takip yeterli",
        "next_steps": [
            "Hasta bilgilendirmesi",
            "Takip planı oluşturma",
            "Self-examination eğitimi"
        ],
        "warnings": [
            "Lezyon değişiklik gösterirse tekrar değerlendirin",
            "Bu sonuç kesin tanı değildir"
        ]
    }
}
```

---

## 🎓 Eğitim ve Destek

### Doktorlar için Eğitim Materyalleri
- [ ] Video eğitim (sistem kullanımı)
- [ ] PDF rehber (sonuçları yorumlama)
- [ ] Webinar (Q&A)
- [ ] FAQ dokümanı

### Teknik Destek
- [ ] Issue tracking (GitHub)
- [ ] Support email
- [ ] Documentation wiki

---

## 📈 Gelecek İyileştirmeler (v.02)

### Kısa Vadeli
1. **Threshold Optimizasyonu**: Recall/Precision trade-off
2. **Ensemble Model**: Birden fazla model kombinasyonu
3. **Test-Time Augmentation**: Daha stabil sonuçlar
4. **Confidence Calibration**: Daha güvenilir olasılıklar

### Orta Vadeli
1. **Multi-class Classification**: Farklı melanoma tipleri
2. **Metadata Integration**: Yaş, cinsiyet, lokasyon
3. **Comparison Tool**: Önceki görüntülerle karşılaştırma
4. **Report Generation**: PDF rapor oluşturma

### Uzun Vadeli
1. **Mobile App**: iOS/Android uygulama
2. **Telediagnosis**: Uzaktan danışmanlık
3. **Database Integration**: Hasta kayıt sistemi
4. **AI Explanation**: Grad-CAM visualization

---

## ✅ Başarı Kriterleri

### Teknik
- [ ] Model inference < 2 saniye
- [ ] API response time < 5 saniye
- [ ] %99.9 uptime (production)
- [ ] Zero data breaches

### Kullanıcı Deneyimi
- [ ] Kolay görüntü yükleme
- [ ] Anlaşılır sonuç sunumu
- [ ] Yararlı LLM açıklamaları
- [ ] Responsive design (mobil uyumlu)

### Klinik
- [ ] Doktorlar tarafından kullanılabilir
- [ ] Klinik workflow'a entegre
- [ ] Güvenilir risk değerlendirmesi
- [ ] Yasal gereksinimlere uygun

---

## 📞 İletişim ve Destek

**Proje Yöneticisi**: [İsim]  
**Email**: [Email]  
**GitHub**: [Repository URL]  
**Dokümantasyon**: [Docs URL]

---

**Son Güncelleme**: 17 Ekim 2025  
**Proje Durumu**: 🟡 Planlama Aşaması  
**Tahmini Tamamlanma**: 7-10 gün

---

## 🏁 Sonuç

Bu iş planı, mevcut işaret dili anlamlandırma sisteminin altyapısını kullanarak, cilt kanseri tespit sistemi geliştirmek için detaylı bir yol haritası sunmaktadır. 

**Temel Felsefe**: 
- Doktorlara güvenilir bir **karar destek aracı** sunmak
- Model sınırlamalarını **şeffaf bir şekilde** belirtmek
- **LLM ile zenginleştirilmiş** açıklamalar sunmak
- **Güvenli ve etik** bir sistem inşa etmek

**Not**: Bu sistem TIBBİ CİHAZ DEĞİLDİR. Araştırma ve eğitim amaçlıdır.

