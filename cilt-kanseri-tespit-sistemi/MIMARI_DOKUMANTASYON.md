# 🏗️ Cilt Kanseri Tespit Sistemi - Mimari Dokümantasyon

## 📐 Sistem Mimarisi

### Genel Bakış

Bu sistem, **İşaret Dili Anlamlandırma Sistemi**'nin başarılı mimarisini temel alarak, cilt kanseri tespiti için özelleştirilmiş bir yapay zeka sistemidir.

```
┌────────────────────────────────────────────────────────────────┐
│                     FRONTEND LAYER                              │
│  ┌──────────────┬──────────────┬──────────────┬──────────────┐ │
│  │  Ana Sayfa   │ Görüntü      │   Sonuçlar   │    Bilgi     │ │
│  │  (index.html)│ Yükleme      │  (results.   │  (info.html) │ │
│  │              │ (upload UI)  │   html)      │              │ │
│  └──────────────┴──────────────┴──────────────┴──────────────┘ │
│                            ↕                                    │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │           JavaScript Layer (main.js)                      │  │
│  │  - AJAX İstekleri  - File Upload  - Sonuç Render        │  │
│  │  - Visualizations  - Error Handling                       │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────┘
                            ↕ HTTP/REST
┌────────────────────────────────────────────────────────────────┐
│                    BACKEND LAYER (Flask)                        │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                    app.py (Main)                          │  │
│  │  - Route Management  - Request Validation                │  │
│  │  - Session Management  - Error Handling                  │  │
│  └──────────────────────────────────────────────────────────┘  │
│                            ↕                                    │
│  ┌─────────────┬─────────────┬─────────────┬─────────────┐   │
│  │  upload_    │  analysis_  │   llm_      │   utils/    │   │
│  │  routes.py  │  routes.py  │  routes.py  │             │   │
│  └─────────────┴─────────────┴─────────────┴─────────────┘   │
└────────────────────────────────────────────────────────────────┘
                            ↕
┌────────────────────────────────────────────────────────────────┐
│                  MODEL & PROCESSING LAYER                       │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │            model_handler.py                               │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │  Model Loading (PyTorch)                           │  │  │
│  │  │  - Load best_model.pth                             │  │  │
│  │  │  - Device Management (CPU/GPU/MPS)                 │  │  │
│  │  │  - Model Architecture Initialization               │  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │  Image Preprocessing                               │  │  │
│  │  │  - Load & Resize                                   │  │  │
│  │  │  - Normalization (ImageNet stats)                  │  │  │
│  │  │  - Tensor Conversion                               │  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │  Inference Engine                                  │  │  │
│  │  │  - Forward Pass                                    │  │  │
│  │  │  - Softmax / Sigmoid                               │  │  │
│  │  │  - Confidence Scoring                              │  │  │
│  │  │  - Risk Level Calculation                          │  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────┘
                            ↕
┌────────────────────────────────────────────────────────────────┐
│                  NLP & RAG LAYER                                │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │            preprocessor.py                                │  │
│  │  - Result Formatting                                     │  │
│  │  - Medical Terminology Mapping                           │  │
│  │  - RAG Context Building                                  │  │
│  └──────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │            knowledge_base.py                              │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │  MEDICAL_KNOWLEDGE_BASE                            │  │  │
│  │  │  - Melanoma Definitions & Risk Factors             │  │  │
│  │  │  - Benign Lesion Types                             │  │  │
│  │  │  - ABCDE Rule                                      │  │  │
│  │  │  - Treatment Guidelines                            │  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────┘
                            ↕
┌────────────────────────────────────────────────────────────────┐
│                    LLM INTEGRATION LAYER                        │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │            llm_services.py                                │  │
│  │  ┌────────────┬────────────┬────────────┐                │  │
│  │  │  OpenAI    │   Claude   │   Gemini   │                │  │
│  │  │  GPT-4o    │  Sonnet    │  2.0 Flash │                │  │
│  │  └────────────┴────────────┴────────────┘                │  │
│  │                                                           │  │
│  │  - Prompt Engineering                                    │  │
│  │  - Response Parsing                                      │  │
│  │  - Error Handling & Retries                             │  │
│  │  - Structured Output Validation                          │  │
│  └──────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │            prompts.py                                     │  │
│  │  - Medical Explanation Prompts                           │  │
│  │  - Few-shot Examples                                     │  │
│  │  - Output Format Templates                               │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────┘
```

---

## 🔄 Veri Akışı (Data Flow)

### 1. Görüntü Yükleme Akışı

```
[Doktor] → [Web UI: Dosya Seç] → [JavaScript Validation]
                                           ↓
                          [FormData ile /api/upload_image POST]
                                           ↓
                          [Flask: File Validation & Save]
                                           ↓
                          [UUID ile unique filename]
                                           ↓
                          [/tmp veya uploads/ klasörüne kaydet]
                                           ↓
                          [Response: {file_id, status, preview_url}]
                                           ↓
                          [Frontend: Preview Göster]
```

### 2. Analiz Akışı

```
[Doktor: "Analiz Et" Butonu] → [POST /api/analyze]
                                       ↓
                      [Flask: file_id ile dosya bul]
                                       ↓
                      [model_handler: Görüntü yükle]
                                       ↓
                      [Image Preprocessing]
                      - Resize to (224, 224) veya (299, 299)
                      - Normalize: mean=[0.485, 0.456, 0.406]
                                   std=[0.229, 0.224, 0.225]
                      - ToTensor
                                       ↓
                      [Model Inference]
                      - model.eval()
                      - with torch.no_grad()
                      - output = model(input_tensor)
                      - probabilities = softmax(output)
                                       ↓
                      [Result Processing]
                      - pred_class = argmax(probabilities)
                      - confidence = max(probabilities)
                      - risk_level = calculate_risk(confidence)
                                       ↓
                      [Response: {prediction, confidence, probs}]
                                       ↓
                      [Frontend: Sonuçları Göster]
```

### 3. LLM Açıklama Akışı

```
[Doktor: "Detaylı Açıklama" İstemi] → [POST /api/get_explanation]
                                                  ↓
                             [preprocessor: RAG Bağlamı Oluştur]
                             - Model sonucunu parse et
                             - Knowledge base'den ilgili bilgileri çek
                             - Dinamik bağlam oluştur
                                                  ↓
                             [prompts: LLM Promptunu Hazırla]
                             - Persona + Task + Few-shot
                             - Model sonuçları ekle
                             - RAG context ekle
                             - Output format belirt
                                                  ↓
                             [llm_services: LLM'e Gönder]
                             - Provider seç (OpenAI/Claude/Gemini)
                             - API call yap
                             - Response parse et
                                                  ↓
                             [Structured Output Validation]
                             - Açıklama, Öneriler, Risk Değerlendirmesi
                             - Sonraki Adımlar, Uyarılar
                                                  ↓
                             [Response: {llm_explanation}]
                                                  ↓
                             [Frontend: Açıklamaları Render Et]
```

---

## 📊 Veri Yapıları

### Model Output
```python
ModelOutput = {
    "prediction": str,           # "benign" veya "melanoma"
    "confidence": float,         # 0.0 - 1.0
    "risk_level": str,           # "low", "medium", "high"
    "probabilities": {
        "benign": float,         # 0.0 - 1.0
        "melanoma": float        # 0.0 - 1.0
    },
    "threshold_met": bool,       # confidence > threshold?
    "model_version": str,        # "v.01"
    "inference_time": float      # seconds
}
```

### LLM Output
```python
LLMExplanation = {
    "clinical_interpretation": str,
    "recommendations": List[str],
    "risk_assessment": str,
    "next_steps": List[str],
    "warnings": List[str],
    "confidence_in_explanation": int  # 1-10
}
```

### API Response (Complete)
```python
AnalysisResult = {
    "success": bool,
    "file_id": str,
    "prediction": ModelOutput,
    "llm_explanation": LLMExplanation,
    "metadata": {
        "timestamp": str,          # ISO 8601
        "processing_time": float,  # total seconds
        "model_version": str,
        "llm_provider": str
    },
    "error": Optional[str]
}
```

---

## 🔧 Teknik Detaylar

### Model Handler (model_handler.py)

#### 1. Model Architecture Detection
```python
def detect_model_architecture(model_path: str) -> str:
    """
    Model checkpoint'inden mimariyi otomatik tespit et.
    Olası mimariler: ResNet, EfficientNet, DenseNet, vb.
    """
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # State dict anahtarlarından mimariyi anla
    state_dict = checkpoint.get('state_dict', checkpoint)
    
    if 'fc.weight' in state_dict:
        return 'resnet'
    elif 'classifier.weight' in state_dict:
        return 'efficientnet'
    elif 'head.weight' in state_dict:
        return 'vision_transformer'
    else:
        raise ValueError("Unknown architecture")
```

#### 2. Device Management
```python
def get_device() -> torch.device:
    """
    Optimal device seçimi:
    1. Apple Silicon → MPS
    2. NVIDIA GPU → CUDA
    3. CPU → CPU (fallback)
    """
    if torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')
```

#### 3. Inference Pipeline
```python
class MelanomaClassifier:
    def __init__(self, model_path: str, device: Optional[torch.device] = None):
        self.device = device or get_device()
        self.model = self.load_model(model_path)
        self.model.eval()
        
        # Image transformations
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def predict(self, image_path: str, threshold: float = 0.5) -> dict:
        """
        Tek bir görüntü için tahmin yap.
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Preprocess
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
        
        # Parse results
        pred_class = torch.argmax(probabilities).item()
        confidence = probabilities[pred_class].item()
        
        return {
            "prediction": "melanoma" if pred_class == 1 else "benign",
            "confidence": confidence,
            "probabilities": {
                "benign": probabilities[0].item(),
                "melanoma": probabilities[1].item()
            },
            "threshold_met": confidence >= threshold,
            "risk_level": self._calculate_risk_level(confidence, pred_class)
        }
    
    @staticmethod
    def _calculate_risk_level(confidence: float, pred_class: int) -> str:
        """
        Risk seviyesi hesaplama mantığı.
        """
        if pred_class == 0:  # Benign
            return "low"
        else:  # Melanoma
            if confidence >= 0.8:
                return "high"
            elif confidence >= 0.6:
                return "medium"
            else:
                return "low"
```

---

### Preprocessor (preprocessor.py)

#### RAG Context Builder
```python
class MedicalContextBuilder:
    def __init__(self, knowledge_base: dict):
        self.kb = knowledge_base
    
    def build_context(self, prediction: dict) -> str:
        """
        Model sonucuna göre dinamik RAG bağlamı oluştur.
        """
        pred_class = prediction['prediction']
        confidence = prediction['confidence']
        risk_level = prediction['risk_level']
        
        # İlgili bilgileri çek
        context_parts = []
        
        # Ana tanım
        if pred_class in self.kb:
            context_parts.append(
                f"## {pred_class.upper()} Tanımı\n"
                f"{self.kb[pred_class]['definition']}"
            )
        
        # Risk faktörleri (sadece melanoma için)
        if pred_class == 'melanoma' and risk_level == 'high':
            risk_factors = self.kb['melanoma']['risk_factors']
            context_parts.append(
                f"## Risk Faktörleri\n" + 
                "\n".join(f"- {rf}" for rf in risk_factors)
            )
        
        # ABCDE kuralı
        if pred_class == 'melanoma':
            abcde = self.kb['melanoma']['abcde_rule']
            context_parts.append(
                f"## ABCDE Kuralı\n" +
                "\n".join(f"- **{k}**: {v}" for k, v in abcde.items())
            )
        
        # Önerilen aksiyon
        context_parts.append(
            f"## Önerilen Aksiyon\n"
            f"{self.kb[pred_class]['recommended_action']}"
        )
        
        # Model güvenilirliği uyarısı
        if confidence < 0.7:
            context_parts.append(
                f"⚠️ **DİKKAT**: Model güven skoru düşük ({confidence:.2%}). "
                f"Sonuç dikkatle yorumlanmalıdır."
            )
        
        return "\n\n".join(context_parts)
```

---

### LLM Services (llm_services.py)

#### Prompt Template
```python
MEDICAL_EXPLANATION_PROMPT = """
# GÖREV: DERMATOLOJİK GÖRÜNTÜ ANALİZİ AÇIKLAMA

## PERSONA
Sen 15 yıllık deneyime sahip, dermoskopi ve melanoma tespitinde uzman bir dermatoloji profesörüsün.
ISIC (International Skin Imaging Collaboration) veri setleri üzerinde çalışmış, binlerce vaka görmüş bir uzmansın.

## BAĞLAM
Türkiye'deki bir dermatoloji doktoru, bir hasta görüntüsünü yapay zeka modeli ile analiz ettirdi.
Senin görevin, model sonuçlarını yorumlamak ve doktora profesyonel bir değerlendirme sunmak.

## MODEL SONUÇLARI
**Tahmin**: {prediction}
**Güven Skoru**: {confidence:.2%}
**Risk Seviyesi**: {risk_level}
**Olasılıklar**:
  - Benign (İyi Huylu): {prob_benign:.2%}
  - Melanoma (Kötü Huylu): {prob_melanoma:.2%}

## MODEL PERFORMANS METRİKLERİ (Bilgi Amaçlı)
- Doğruluk (Accuracy): 82.31%
- Duyarlılık (Recall/Sensitivity): 85.95%
- Özgüllük (Specificity): 81.61%
- Kesinlik (Precision): 47.51% ⚠️ (Yüksek false positive oranı)
- AUC: 0.9233 (Mükemmel ayırt etme gücü)

**ÖNEMLİ**: Model %47.51 precision ile false positive oranı yüksektir.
Her pozitif melanoma tahmini için ikincil değerlendirme şarttır.

## DİNAMİK TIBBİ BAĞLAM
{rag_context}

## SENİN GÖREVİN
Aşağıdaki formatta, profesyonel ve bilimsel bir değerlendirme yaz:

1. **Açıklama** (2-3 cümle)
   - Model sonucunu klinik terimlerle yorumla
   - Güven skorunun anlamını açıkla
   
2. **Öneriler** (3-5 madde)
   - Somut, uygulanabilir klinik öneriler
   - Risk seviyesine uygun tavsiyeler
   
3. **Risk Değerlendirmesi** (1 paragraf)
   - Hastanın risk profilini değerlendir
   - Aciliyet seviyesini belirt
   
4. **Sonraki Adımlar** (3-5 madde)
   - Dermoskopi gerekli mi?
   - Biyopsi endikasyonu var mı?
   - Takip süresi ne olmalı?
   
5. **Dikkat Edilmesi Gerekenler** (2-4 madde)
   - Kritik uyarılar
   - Model sınırlamaları
   - Yasal sorumluluk notları

## ÖNEMLİ HATIRLATMALAR
- Bu sistem TIBBİ CİHAZ DEĞİLDİR
- Kesin tanı için histopatolojik inceleme gereklidir
- Model sonucu, klinik değerlendirmeyi DESTEKLER, YERİNE GEÇMEZ
- False positive oranı yüksektir, bu nedenle her pozitif sonuç doğrulanmalıdır

Şimdi yukarıdaki formata uygun, profesyonel bir değerlendirme yaz.
"""
```

#### Response Parser
```python
def parse_llm_response(response: str) -> dict:
    """
    LLM yanıtını yapılandırılmış formata parse et.
    """
    sections = {
        "clinical_interpretation": "",
        "recommendations": [],
        "risk_assessment": "",
        "next_steps": [],
        "warnings": []
    }
    
    # Regex patterns ile section'ları ayır
    # Pattern: ## Section Name \n content
    
    # Açıklama
    explanation_match = re.search(
        r"\*\*Açıklama\*\*\s*\n(.*?)(?=\n\*\*|\n##|$)",
        response,
        re.DOTALL
    )
    if explanation_match:
        sections["clinical_interpretation"] = explanation_match.group(1).strip()
    
    # Öneriler (liste)
    recommendations_match = re.search(
        r"\*\*Öneriler\*\*\s*\n(.*?)(?=\n\*\*|\n##|$)",
        response,
        re.DOTALL
    )
    if recommendations_match:
        recs_text = recommendations_match.group(1)
        # Madde işaretlerini parse et
        sections["recommendations"] = [
            line.strip('- ').strip()
            for line in recs_text.split('\n')
            if line.strip().startswith('-')
        ]
    
    # Diğer section'lar için benzer parsing...
    
    return sections
```

---

## 🔐 Güvenlik Mimarisi

### 1. File Upload Security
```python
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

def validate_image(file) -> Tuple[bool, Optional[str]]:
    """
    Yüklenen dosyanın güvenli olduğunu doğrula.
    """
    # Extension check
    if not allowed_file(file.filename):
        return False, "Sadece PNG, JPG, JPEG dosyaları kabul edilir"
    
    # File size check
    file.seek(0, 2)  # Seek to end
    size = file.tell()
    file.seek(0)  # Reset
    
    if size > MAX_FILE_SIZE:
        return False, f"Dosya boyutu {MAX_FILE_SIZE/(1024*1024):.0f} MB'dan küçük olmalı"
    
    # Magic number check (actual file type)
    header = file.read(12)
    file.seek(0)
    
    # PNG
    if header[:8] == b'\x89PNG\r\n\x1a\n':
        return True, None
    # JPEG
    elif header[:3] == b'\xff\xd8\xff':
        return True, None
    else:
        return False, "Dosya gerçek bir görüntü değil"
```

### 2. Rate Limiting
```python
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

limiter = Limiter(
    app,
    key_func=get_remote_address,
    default_limits=["100 per hour"]
)

@app.route('/api/analyze', methods=['POST'])
@limiter.limit("10 per minute")  # Analiz için özel limit
def analyze():
    ...
```

### 3. Data Privacy
```python
import os
from datetime import datetime, timedelta

def cleanup_old_files(directory: str, max_age_hours: int = 24):
    """
    Belirli süreden eski dosyaları otomatik sil.
    """
    now = datetime.now()
    
    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)
        
        # Dosya yaşını kontrol et
        file_age = now - datetime.fromtimestamp(os.path.getctime(filepath))
        
        if file_age > timedelta(hours=max_age_hours):
            try:
                os.remove(filepath)
                print(f"Eski dosya silindi: {filename}")
            except Exception as e:
                print(f"Dosya silinemedi: {filename}, Hata: {e}")
```

---

## 📊 Monitoring & Logging

### Logging Strategy
```python
import logging
from logging.handlers import RotatingFileHandler

# Ana logger
logger = logging.getLogger('melanoma_detector')
logger.setLevel(logging.INFO)

# File handler (rotates at 10MB)
file_handler = RotatingFileHandler(
    'logs/app.log',
    maxBytes=10*1024*1024,
    backupCount=10
)
file_handler.setFormatter(logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
))
logger.addHandler(file_handler)

# Usage
logger.info(f"Image analyzed: {file_id}, Result: {prediction}")
logger.warning(f"Low confidence: {confidence:.2%}")
logger.error(f"Model inference failed: {error}")
```

### Metrics Tracking
```python
class MetricsCollector:
    """
    Sistem metriklerini topla ve periyodik raporla.
    """
    def __init__(self):
        self.total_analyses = 0
        self.melanoma_detections = 0
        self.benign_detections = 0
        self.avg_inference_time = 0.0
        self.avg_confidence = 0.0
    
    def record_analysis(self, result: dict):
        self.total_analyses += 1
        
        if result['prediction'] == 'melanoma':
            self.melanoma_detections += 1
        else:
            self.benign_detections += 1
        
        # Update running averages
        self.avg_inference_time = (
            (self.avg_inference_time * (self.total_analyses - 1) + 
             result['inference_time']) / self.total_analyses
        )
        
        self.avg_confidence = (
            (self.avg_confidence * (self.total_analyses - 1) + 
             result['confidence']) / self.total_analyses
        )
    
    def get_stats(self) -> dict:
        return {
            "total_analyses": self.total_analyses,
            "melanoma_rate": self.melanoma_detections / max(self.total_analyses, 1),
            "benign_rate": self.benign_detections / max(self.total_analyses, 1),
            "avg_inference_time": self.avg_inference_time,
            "avg_confidence": self.avg_confidence
        }
```

---

## 🧪 Testing Strategy

### Unit Tests
```python
# tests/test_model_handler.py
import pytest
from model_handler import MelanomaClassifier

def test_model_loading():
    """Model doğru yükleniyor mu?"""
    classifier = MelanomaClassifier('models/best_model.pth')
    assert classifier.model is not None
    assert classifier.device is not None

def test_image_preprocessing():
    """Görüntü preprocessing doğru mu?"""
    classifier = MelanomaClassifier('models/best_model.pth')
    tensor = classifier.preprocess('test_images/sample.jpg')
    
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.min() >= -3  # Normalized range
    assert tensor.max() <= 3

def test_prediction_output_format():
    """Tahmin çıktısı doğru formatta mı?"""
    classifier = MelanomaClassifier('models/best_model.pth')
    result = classifier.predict('test_images/melanoma_sample.jpg')
    
    assert 'prediction' in result
    assert 'confidence' in result
    assert 'probabilities' in result
    assert result['prediction'] in ['benign', 'melanoma']
    assert 0 <= result['confidence'] <= 1
```

### Integration Tests
```python
# tests/test_api.py
def test_upload_endpoint(client):
    """Dosya yükleme endpoint'i çalışıyor mu?"""
    with open('test_images/sample.jpg', 'rb') as f:
        response = client.post(
            '/api/upload_image',
            data={'file': f}
        )
    
    assert response.status_code == 200
    data = response.get_json()
    assert 'file_id' in data
    assert 'status' in data

def test_analyze_endpoint(client):
    """Analiz endpoint'i çalışıyor mu?"""
    # First upload
    with open('test_images/sample.jpg', 'rb') as f:
        upload_response = client.post(
            '/api/upload_image',
            data={'file': f}
        )
    
    file_id = upload_response.get_json()['file_id']
    
    # Then analyze
    response = client.post(
        '/api/analyze',
        json={'file_id': file_id}
    )
    
    assert response.status_code == 200
    data = response.get_json()
    assert 'prediction' in data
    assert 'llm_explanation' in data
```

---

## 📈 Performance Optimization

### Model Optimization
```python
# 1. TorchScript Compilation
model_scripted = torch.jit.script(model)
model_scripted.save('models/model_scripted.pt')

# 2. Half Precision (FP16) - GPU only
model = model.half()
input_tensor = input_tensor.half()

# 3. ONNX Export (future)
torch.onnx.export(
    model,
    dummy_input,
    "models/model.onnx",
    export_params=True,
    opset_version=11,
    input_names=['input'],
    output_names=['output']
)
```

### Caching Strategy
```python
from functools import lru_cache
import hashlib

def get_image_hash(image_path: str) -> str:
    """Görüntünün hash'ini al (cache key için)."""
    with open(image_path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

@lru_cache(maxsize=100)
def get_cached_prediction(image_hash: str) -> dict:
    """
    Aynı görüntü için cache'lenmiş tahmin.
    (Production'da Redis kullanılabilir)
    """
    # Cache lookup
    ...
```

---

## 🚀 Deployment Architecture (Future)

### Docker Container
```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose port
EXPOSE 5005

# Health check
HEALTHCHECK --interval=30s --timeout=3s \
  CMD curl -f http://localhost:5005/health || exit 1

# Run
CMD ["gunicorn", "--bind", "0.0.0.0:5005", "--workers", "4", "app:app"]
```

### Kubernetes Deployment (Advanced)
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: melanoma-detector
spec:
  replicas: 3
  selector:
    matchLabels:
      app: melanoma-detector
  template:
    metadata:
      labels:
        app: melanoma-detector
    spec:
      containers:
      - name: app
        image: melanoma-detector:v1
        ports:
        - containerPort: 5005
        resources:
          requests:
            memory: "2Gi"
            cpu: "1"
          limits:
            memory: "4Gi"
            cpu: "2"
        env:
        - name: OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: llm-secrets
              key: openai-key
```

---

## 📝 API Documentation

### Endpoint Summary

| Method | Endpoint | Description | Rate Limit |
|--------|----------|-------------|------------|
| GET | `/` | Ana sayfa | - |
| GET | `/info` | Sistem bilgisi | - |
| POST | `/api/upload_image` | Görüntü yükle | 20/min |
| POST | `/api/analyze` | Analiz yap | 10/min |
| GET | `/api/result/{file_id}` | Sonuç sorgula | 50/min |
| POST | `/api/get_explanation` | LLM açıklaması | 10/min |
| GET | `/health` | Health check | - |

### Example Request/Response

#### Upload Image
**Request**:
```http
POST /api/upload_image HTTP/1.1
Content-Type: multipart/form-data

file: (binary data)
```

**Response**:
```json
{
  "success": true,
  "file_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "uploaded",
  "preview_url": "/uploads/preview/a1b2c3d4.jpg",
  "message": "Görüntü başarıyla yüklendi"
}
```

#### Analyze
**Request**:
```http
POST /api/analyze HTTP/1.1
Content-Type: application/json

{
  "file_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "provider": "openai",
  "include_explanation": true
}
```

**Response**: (Detaylı output yukarıda tanımlandı)

---

## 🎓 Sonuç

Bu mimari dokümantasyon, sistemin tüm teknik detaylarını kapsamaktadır. İş planı ile birlikte kullanıldığında, geliştirme sürecinde net bir yol haritası sağlar.

**Not**: Bu dokümantasyon canlı bir dokümandır ve sistem geliştikçe güncellenmelidir.

---

**Son Güncelleme**: 17 Ekim 2025  
**Versiyon**: 1.0  
**Durum**: 📝 Taslak

