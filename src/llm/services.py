"""
Melanoma Tespit Sistemi - Medical LLM Services
LLM entegrasyonu ve tıbbi açıklama üretimi
"""

import os
import logging
from typing import Dict, Optional
from src.core.preprocessor import parse_llm_response

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_medical_explanation_with_openai(prompt: str) -> Dict:
    """
    OpenAI GPT-4o ile tıbbi açıklama üretir.
    
    Args:
        prompt: LLM promptu
        
    Returns:
        Parse edilmiş açıklama dict'i
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise RuntimeError(
            "OpenAI kütüphanesi yüklenemedi. "
            "Lütfen yükleyin: pip install openai"
        )
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY environment variable bulunamadı. "
            "Lütfen .env dosyasına ekleyin."
        )
    
    try:
        logger.info("🤖 OpenAI GPT-4o ile açıklama üretiliyor...")
        
        client = OpenAI(api_key=api_key)
        model = os.getenv('OPENAI_MODEL', 'gpt-4o')
        
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Sen deneyimli bir dermatoloji profesörüsün. "
                        "Türkiye'deki doktorlara yapay zeka model sonuçlarını "
                        "yorumlamada yardımcı oluyorsun."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2,  # Düşük temperature = daha tutarlı
            max_tokens=2000
        )
        
        llm_text = response.choices[0].message.content.strip()
        
        logger.info(f"✅ OpenAI yanıtı alındı ({len(llm_text)} karakter)")
        
        # Parse et
        parsed = parse_llm_response(llm_text)
        parsed['provider'] = 'openai'
        parsed['model'] = model
        parsed['raw_response'] = llm_text
        
        return parsed
        
    except Exception as e:
        logger.error(f"❌ OpenAI hatası: {e}")
        raise RuntimeError(f"OpenAI ile açıklama üretileme di: {e}")


def get_medical_explanation_with_claude(prompt: str) -> Dict:
    """
    Anthropic Claude Sonnet ile tıbbi açıklama üretir.
    
    Args:
        prompt: LLM promptu
        
    Returns:
        Parse edilmiş açıklama dict'i
    """
    try:
        import anthropic
    except ImportError:
        raise RuntimeError(
            "Anthropic kütüphanesi yüklenemedi. "
            "Lütfen yükleyin: pip install anthropic"
        )
    
    api_key = os.getenv('ANTHROPIC_API_KEY')
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY environment variable bulunamadı. "
            "Lütfen .env dosyasına ekleyin."
        )
    
    try:
        logger.info("🤖 Claude Sonnet ile açıklama üretiliyor...")
        
        client = anthropic.Anthropic(api_key=api_key)
        model = os.getenv('ANTHROPIC_MODEL', 'claude-3-5-sonnet-20240620')
        
        message = client.messages.create(
            model=model,
            max_tokens=2000,
            temperature=0.2,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        
        # Claude yanıtını parse et
        llm_text = ''
        for block in message.content:
            if hasattr(block, 'type') and block.type == 'text':
                llm_text += block.text
            elif isinstance(block, dict) and block.get('type') == 'text':
                llm_text += block.get('text', '')
        
        llm_text = llm_text.strip()
        
        logger.info(f"✅ Claude yanıtı alındı ({len(llm_text)} karakter)")
        
        # Parse et
        parsed = parse_llm_response(llm_text)
        parsed['provider'] = 'claude'
        parsed['model'] = model
        parsed['raw_response'] = llm_text
        
        return parsed
        
    except Exception as e:
        logger.error(f"❌ Claude hatası: {e}")
        raise RuntimeError(f"Claude ile açıklama üretilemedi: {e}")


def get_medical_explanation_with_gemini(prompt: str) -> Dict:
    """
    Google Gemini Flash ile tıbbi açıklama üretir.
    
    Args:
        prompt: LLM promptu
        
    Returns:
        Parse edilmiş açıklama dict'i
    """
    try:
        import google.generativeai as genai
    except ImportError:
        raise RuntimeError(
            "Google Generative AI kütüphanesi yüklenemedi. "
            "Lütfen yükleyin: pip install google-generativeai"
        )
    
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable bulunamadı. "
            "Lütfen .env dosyasına ekleyin."
        )
    
    try:
        logger.info("🤖 Gemini Flash ile açıklama üretiliyor...")
        
        genai.configure(api_key=api_key)
        model_name = os.getenv('GEMINI_MODEL', 'gemini-2.0-flash-exp')
        model = genai.GenerativeModel(model_name)
        
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.2,
                max_output_tokens=2000
            )
        )
        
        llm_text = response.text.strip()
        
        logger.info(f"✅ Gemini yanıtı alındı ({len(llm_text)} karakter)")
        
        # Parse et
        parsed = parse_llm_response(llm_text)
        parsed['provider'] = 'gemini'
        parsed['model'] = model_name
        parsed['raw_response'] = llm_text
        
        return parsed
        
    except Exception as e:
        logger.error(f"❌ Gemini hatası: {e}")
        raise RuntimeError(f"Gemini ile açıklama üretilemedi: {e}")


def get_medical_explanation(
    prompt: str,
    provider: str = 'gemini',
    fallback: bool = True
) -> Dict:
    """
    Belirtilen LLM provider ile tıbbi açıklama üretir.
    
    Args:
        prompt: LLM promptu
        provider: 'openai', 'claude', veya 'gemini'
        fallback: Hata durumunda diğer provider'ları dene mi?
        
    Returns:
        Parse edilmiş açıklama dict'i
    """
    provider = provider.lower().strip()
    
    # Provider'lar ve fonksiyonları
    providers = {
        'openai': get_medical_explanation_with_openai,
        'gpt': get_medical_explanation_with_openai,
        'gpt-4': get_medical_explanation_with_openai,
        'gpt-4o': get_medical_explanation_with_openai,
        'claude': get_medical_explanation_with_claude,
        'anthropic': get_medical_explanation_with_claude,
        'gemini': get_medical_explanation_with_gemini,
        'google': get_medical_explanation_with_gemini
    }
    
    # Öncelik sırası (fallback için)
    fallback_order = ['gemini', 'openai', 'claude']
    
    # Ana provider'ı dene
    if provider in providers:
        try:
            return providers[provider](prompt)
        except Exception as e:
            logger.warning(f"⚠️ {provider} başarısız: {e}")
            
            if not fallback:
                raise
    else:
        logger.warning(f"⚠️ Bilinmeyen provider: {provider}")
    
    # Fallback mekanizması
    if fallback:
        logger.info("🔄 Fallback provider'lar deneniyor...")
        
        for fallback_provider in fallback_order:
            if fallback_provider == provider:
                continue  # Zaten denedik
            
            try:
                logger.info(f"🔄 {fallback_provider} deneniyor...")
                return providers[fallback_provider](prompt)
            except Exception as e:
                logger.warning(f"⚠️ {fallback_provider} başarısız: {e}")
                continue
    
    # Hiçbiri çalışmadı
    raise RuntimeError(
        "Hiçbir LLM provider çalışmadı. "
        "Lütfen API key'lerinizi kontrol edin."
    )


def generate_explanation_for_prediction(prediction_dict: Dict, provider: str = 'gemini') -> Dict:
    """
    Convenience function: Model tahmini için açıklama üret.
    
    Args:
        prediction_dict: Model tahmin sonucu
        provider: LLM provider ('openai', 'claude', 'gemini')
        
    Returns:
        LLM açıklaması dict
    """
    from medical_preprocessor import create_medical_prompt
    
    # Prompt oluştur
    prompt = create_medical_prompt(prediction_dict)
    
    # LLM'den açıklama al
    explanation = get_medical_explanation(prompt, provider=provider)
    
    return explanation


if __name__ == '__main__':
    """Test script"""
    print("🧪 Medical LLM Services Test")
    print("=" * 60)
    
    # API key kontrolü
    print("\n📋 API Key Kontrolü:")
    print("-" * 60)
    
    api_keys = {
        'OpenAI': os.getenv('OPENAI_API_KEY'),
        'Claude': os.getenv('ANTHROPIC_API_KEY'),
        'Gemini': os.getenv('GEMINI_API_KEY')
    }
    
    for name, key in api_keys.items():
        status = "✅ Mevcut" if key else "❌ Eksik"
        masked = f"{key[:8]}..." if key else "None"
        print(f"{name}: {status} ({masked})")
    
    # Basit test promptu
    test_prompt = """
    Lütfen şu formatta kısa bir test yanıtı ver:
    
    #### 1. AÇIKLAMA
    Bu bir test açıklamasıdır.
    
    #### 2. ÖNERİLER
    - Test önerisi 1
    - Test önerisi 2
    
    #### 3. RİSK DEĞERLENDİRMESİ
    Test risk değerlendirmesi.
    
    #### 4. SONRAKİ ADIMLAR
    - Test adımı 1
    - Test adımı 2
    
    #### 5. DİKKAT EDİLMESİ GEREKENLER
    - Test uyarısı 1
    - Test uyarısı 2
    """
    
    # Eğer herhangi bir API key varsa test et
    if any(api_keys.values()):
        print("\n\n📋 LLM Test (Kısa Prompt):")
        print("-" * 60)
        
        try:
            # Önce Gemini dene (en ucuz)
            if api_keys['Gemini']:
                result = get_medical_explanation(test_prompt, provider='gemini', fallback=False)
                print(f"✅ {result['provider'].upper()} başarılı!")
                print(f"Model: {result['model']}")
                print(f"Yanıt uzunluğu: {len(result['raw_response'])} karakter")
            
            elif api_keys['OpenAI']:
                result = get_medical_explanation(test_prompt, provider='openai', fallback=False)
                print(f"✅ {result['provider'].upper()} başarılı!")
                print(f"Model: {result['model']}")
                print(f"Yanıt uzunluğu: {len(result['raw_response'])} karakter")
            
            elif api_keys['Claude']:
                result = get_medical_explanation(test_prompt, provider='claude', fallback=False)
                print(f"✅ {result['provider'].upper()} başarılı!")
                print(f"Model: {result['model']}")
                print(f"Yanıt uzunluğu: {len(result['raw_response'])} karakter")
            
        except Exception as e:
            print(f"❌ Test hatası: {e}")
    
    else:
        print("\n⚠️ Hiçbir API key bulunamadı. LLM testi yapılamıyor.")
        print("Lütfen .env dosyasına en az bir API key ekleyin.")
    
    print("\n\n✅ Test tamamlandı!")

