"""
Melanoma Tespit Sistemi - Medical Preprocessor
Model sonuçlarını formatlar ve LLM için bağlam oluşturur
"""

from typing import Dict
from src.llm.knowledge_base import (
    get_context_for_prediction,
    get_recommendations_for_risk_level,
    MEDICAL_KNOWLEDGE_BASE
)


def format_prediction_result(prediction_dict: Dict) -> Dict:
    """
    Model tahmin sonucunu düzenli formata çevirir.
    
    Args:
        prediction_dict: Model'den gelen ham tahmin
        
    Returns:
        Formatlanmış sonuç
    """
    return {
        'class': prediction_dict['prediction'],
        'confidence': prediction_dict['confidence'],
        'confidence_percent': f"{prediction_dict['confidence']*100:.2f}%",
        'risk_level': prediction_dict['risk_level'],
        'probabilities': prediction_dict['probabilities'],
        'threshold_met': prediction_dict['threshold_met'],
        'inference_time': prediction_dict['inference_time']
    }


def create_llm_context(prediction_dict: Dict) -> str:
    """
    Model tahmini için LLM bağlamı oluşturur (RAG).
    
    Args:
        prediction_dict: Model tahmin sonucu
        
    Returns:
        Markdown formatında bağlam metni
    """
    prediction = prediction_dict['prediction']
    confidence = prediction_dict['confidence']
    risk_level = prediction_dict['risk_level']
    
    # Knowledge base'den ilgili bağlamı al
    context = get_context_for_prediction(prediction, confidence, risk_level)
    
    return context


def create_medical_prompt(prediction_dict: Dict) -> str:
    """
    LLM için kapsamlı tıbbi değerlendirme promptu oluşturur.
    
    Args:
        prediction_dict: Model tahmin sonucu
        
    Returns:
        LLM promptu
    """
    # Tahmin bilgilerini formatla
    pred_class = prediction_dict['prediction']
    confidence = prediction_dict['confidence']
    risk_level = prediction_dict['risk_level']
    probs = prediction_dict['probabilities']
    
    # Risk seviyesi emoji
    risk_emoji = {
        'low': '✅',
        'medium': '⚠️',
        'high': '🚨'
    }
    
    # RAG bağlamı
    rag_context = create_llm_context(prediction_dict)
    
    # Risk seviyesi önerileri
    recommendations = get_recommendations_for_risk_level(risk_level, pred_class)
    recs_text = "\n".join(f"  {i+1}. {rec}" for i, rec in enumerate(recommendations))
    
    # Prompt şablonu
    prompt = f"""
# GÖREV: DERMATOLOJİK GÖRÜNTÜ ANALİZİ DEĞERLENDİRMESİ

## PERSONA
Sen 15 yıllık deneyime sahip, dermoskopi ve melanoma tespitinde uzman bir dermatoloji profesörüsün.
ISIC (International Skin Imaging Collaboration) veri setleri üzerinde çalışmış, binlerce melanoma vakası görmüş bir uzmansın.
Türkiye'deki dermatoloji doktorlarına danışmanlık yapıyorsun.

## BAĞLAM
Bir dermatoloji doktoru, hasta cilt lezyon görüntüsünü yapay zeka modeli ile analiz ettirdi.
Senin görevin, model sonuçlarını yorumlamak ve doktora profesyonel bir değerlendirme sunmak.

## MODEL SONUÇLARI

### Tahmin Detayları
- **Sınıflandırma**: {pred_class.upper()} 
- **Güven Skoru**: {confidence:.2%}
- **Risk Seviyesi**: {risk_emoji.get(risk_level, '')} {risk_level.upper()}
- **Olasılıklar**:
  - Benign (İyi Huylu): {probs['benign']:.2%}
  - Melanoma (Kötü Huylu): {probs['melanoma']:.2%}

### Model Performans Metrikleri (Bilgi Amaçlı)
Bu model 45,534 görüntü üzerinde test edilmiştir:

| Metrik | Değer | Yorum |
|--------|-------|-------|
| **Accuracy** | 82.31% | Genel doğruluk |
| **Precision** | 47.51% | ⚠️ DÜŞÜK - Her pozitif tahmin doğrulanmalı |
| **Recall (Sensitivity)** | 85.95% | ✅ YÜKSEK - Melanoma yakalama oranı iyi |
| **Specificity** | 81.61% | ✅ İYİ - Benign tanıma oranı iyi |
| **AUC** | 0.9233 | ✅ MÜKEMMEL - Ayırt etme gücü çok iyi |

**KRITIK UYARI**: Model %47.51 precision ile çalışır. Bu, melanoma olarak tahmin edilen 
vakaların yaklaşık yarısının aslında benign olduğu anlamına gelir. Her pozitif melanoma 
tahmini mutlaka dermatolojik muayene ve gerekirse biyopsi ile doğrulanmalıdır.

## TIBBİ BAĞLAM (RAG - KNOWLEDGE BASE)

{rag_context}

## BAŞLANGIÇ ÖNERİLERİ (Risk Seviyesi Bazlı)

{recs_text}

---

## SENİN GÖREVİN

Yukarıdaki bilgileri kullanarak, aşağıdaki formatta profesyonel bir değerlendirme yaz.
Hedef kitle: Türkiye'deki dermatoloji uzmanları.

### BEKLENEN ÇIKTI FORMATI

Lütfen aşağıdaki başlıkları aynen kullan ve her bölümü doldur:

#### 1. AÇIKLAMA (2-3 cümle)
Model sonucunu klinik perspektiften yorumla. Güven skorunun ne anlama geldiğini ve 
risk seviyesinin klinik önemini açıkla.

#### 2. ÖNERİLER (3-5 madde)
Somut, uygulanabilir klinik öneriler sun. Risk seviyesine uygun tavsiyeler ver.
Her öneri bir madde işaretiyle (-) başlamalı.

#### 3. RİSK DEĞERLENDİRMESİ (1 paragraf)
Hastanın risk profilini değerlendir. Aciliyet seviyesini belirt. False positive/negative
riskini dikkate al.

#### 4. SONRAKİ ADIMLAR (3-5 madde)
- Dermoskopi gerekli mi?
- Biyopsi endikasyonu var mı?
- Takip süresi ne olmalı?
- Hasta nasıl bilgilendirilmeli?
Her adım bir madde işaretiyle (-) başlamalı.

#### 5. DİKKAT EDİLMESİ GEREKENLER (2-4 madde)
- Kritik uyarılar
- Model sınırlamaları
- Yasal sorumluluk notları
- Hasta güvenliği hususları
Her husus bir madde işaretiyle (-) başlamalı.

---

## ÖNEMLİ HATIRLATMALAR

1. **Bu sistem TIBBİ CİHAZ DEĞİLDİR**
2. **Kesin tanı için histopatolojik inceleme gereklidir**
3. **Model sonucu, klinik değerlendirmeyi DESTEKLER, YERİNE GEÇMEZ**
4. **False positive oranı yüksektir, her pozitif sonuç doğrulanmalıdır**
5. **Acil olgularda model sonucunu beklemeden müdahale edilmelidir**

---

Şimdi yukarıdaki formata AYNEN uygun, profesyonel, bilimsel ve Türkçe bir değerlendirme yaz.
Başlıkları değiştirme, sırayı değiştirme. Her başlığın altına içeriği doğrudan yaz.
"""
    
    return prompt.strip()


def parse_llm_response(llm_response: str) -> Dict:
    """
    LLM yanıtını yapılandırılmış formata parse eder.
    
    Args:
        llm_response: LLM'den gelen ham yanıt
        
    Returns:
        Parse edilmiş dict
    """
    import re
    
    sections = {
        'clinical_interpretation': '',
        'recommendations': [],
        'risk_assessment': '',
        'next_steps': [],
        'warnings': []
    }
    
    # Bölümleri ayır
    lines = llm_response.split('\n')
    current_section = None
    current_content = []
    
    for line in lines:
        # Başlıkları tespit et
        if '1. AÇIKLAMA' in line or 'AÇIKLAMA' in line.upper():
            if current_section and current_content:
                sections[current_section] = '\n'.join(current_content).strip()
            current_section = 'clinical_interpretation'
            current_content = []
        
        elif '2. ÖNERİLER' in line or 'ÖNERİLER' in line.upper():
            if current_section and current_content:
                sections[current_section] = '\n'.join(current_content).strip()
            current_section = 'recommendations'
            current_content = []
        
        elif '3. RİSK DEĞERLENDİRMESİ' in line or 'RİSK DEĞERLENDİRMESİ' in line.upper():
            if current_section and current_content:
                # Önerileri liste olarak kaydet
                if current_section == 'recommendations':
                    sections[current_section] = [
                        item.strip('- ').strip() 
                        for item in current_content 
                        if item.strip().startswith('-') or item.strip().startswith('•')
                    ]
                else:
                    sections[current_section] = '\n'.join(current_content).strip()
            current_section = 'risk_assessment'
            current_content = []
        
        elif '4. SONRAKİ ADIMLAR' in line or 'SONRAKI ADIMLAR' in line.upper():
            if current_section and current_content:
                sections[current_section] = '\n'.join(current_content).strip()
            current_section = 'next_steps'
            current_content = []
        
        elif '5. DİKKAT EDİLMESİ' in line or 'DİKKAT' in line.upper():
            if current_section and current_content:
                # Sonraki adımları liste olarak kaydet
                if current_section == 'next_steps':
                    sections[current_section] = [
                        item.strip('- ').strip() 
                        for item in current_content 
                        if item.strip().startswith('-') or item.strip().startswith('•')
                    ]
                else:
                    sections[current_section] = '\n'.join(current_content).strip()
            current_section = 'warnings'
            current_content = []
        
        else:
            # İçeriği topla
            if current_section:
                current_content.append(line)
    
    # Son bölümü kaydet
    if current_section and current_content:
        if current_section in ['warnings']:
            sections[current_section] = [
                item.strip('- ').strip() 
                for item in current_content 
                if item.strip().startswith('-') or item.strip().startswith('•')
            ]
        else:
            sections[current_section] = '\n'.join(current_content).strip()
    
    # Boş listeleri temizle
    if not sections['recommendations']:
        sections['recommendations'] = ['LLM yanıtı parse edilemedi']
    if not sections['next_steps']:
        sections['next_steps'] = ['LLM yanıtı parse edilemedi']
    if not sections['warnings']:
        sections['warnings'] = ['LLM yanıtı parse edilemedi']
    
    return sections


if __name__ == '__main__':
    """Test script"""
    print("🧪 Medical Preprocessor Test")
    print("=" * 60)
    
    # Örnek model sonucu
    test_prediction = {
        'prediction': 'melanoma',
        'confidence': 0.87,
        'risk_level': 'high',
        'probabilities': {
            'benign': 0.13,
            'melanoma': 0.87
        },
        'threshold_met': True,
        'inference_time': 1.23
    }
    
    print("\n📋 Test 1: Sonuç Formatlanması")
    print("-" * 60)
    formatted = format_prediction_result(test_prediction)
    for key, value in formatted.items():
        print(f"{key}: {value}")
    
    print("\n\n📋 Test 2: LLM Bağlamı Oluşturma")
    print("-" * 60)
    context = create_llm_context(test_prediction)
    print(context[:500] + "...")  # İlk 500 karakter
    
    print("\n\n📋 Test 3: LLM Promptu Oluşturma")
    print("-" * 60)
    prompt = create_medical_prompt(test_prediction)
    print(f"Prompt uzunluğu: {len(prompt)} karakter")
    print(f"İlk 800 karakter:\n{prompt[:800]}...")
    
    print("\n\n✅ Test tamamlandı!")

