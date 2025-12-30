"""
Melanoma Tespit Sistemi - Medical Knowledge Base
Cilt kanseri, melanoma ve benign lezyonlar hakkında tıbbi bilgi tabanı
"""

# Tıbbi Bilgi Tabanı
MEDICAL_KNOWLEDGE_BASE = {
    "melanoma": {
        "definition": (
            "Melanoma, melanosit hücrelerinden köken alan kötü huylu bir cilt kanseri türüdür. "
            "Erken teşhis edildiğinde tedavi başarısı yüksektir, ancak geç evrelerde "
            "metastaz yapma riski nedeniyle hayati tehlike oluşturabilir."
        ),
        "risk_factors": [
            "Aşırı güneş maruziyeti ve güneş yanıkları geçmişi",
            "Ailede melanoma veya cilt kanseri öyküsü",
            "Açık ten rengi, mavi/yeşil göz, sarı/kızıl saç",
            "Çok sayıda ben (nevus) varlığı (>50 adet)",
            "Atipik (displastik) ben varlığı",
            "Bağışıklık sistemi zayıflığı",
            "Solaryum kullanım öyküsü",
            "Yaş faktörü (>50 yaş risk artışı)"
        ],
        "abcde_rule": {
            "A": "Asimetri - Benin iki yarısı birbirine benzemez, düzensiz şekillidir",
            "B": "Border (Sınır) - Düzensiz, keskin olmayan, girintili çıkıntılı kenarlar",
            "C": "Color (Renk) - Çeşitli renk tonları (kahverengi, siyah, kırmızı, beyaz, mavi)",
            "D": "Diameter (Çap) - 6 mm'den büyük çap (kalem silgisi büyüklüğü)",
            "E": "Evolution (Değişim) - Boyut, şekil, renk veya semptomda değişiklik"
        },
        "subtypes": {
            "superficial_spreading": "En yaygın tip (%70), yavaş büyür, genellikle düz",
            "nodular": "Agresif tip (%15-30), hızlı büyür, kabarık",
            "lentigo_maligna": "Güneş hasarlı deride gelişir (%10-15), yaşlılarda sık",
            "acral_lentiginous": "El ayası, ayak tabanı, tırnak altında (%5), Asyalılarda sık"
        },
        "warning_signs": [
            "Mevcut bir benin renk, boyut veya şekil değişimi",
            "Kaşıntı, ağrı veya hassasiyet gelişimi",
            "Yüzey değişiklikleri (kabuklanma, kanama, sızıntı)",
            "Çevre dokuda kızarıklık veya şişlik",
            "Lezyon içinde veya etrafında yeni benler"
        ],
        "recommended_action": (
            "YÜKSEK RİSK: Acil dermatolojik muayene önerilir. "
            "Dermoskopik değerlendirme ve gerekirse biyopsi planlanmalıdır. "
            "Erken teşhis hayati önem taşır."
        ),
        "urgency": "HIGH"
    },
    
    "benign": {
        "definition": (
            "Benign lezyonlar, melanositlerden veya diğer cilt hücrelerinden kaynaklanan, "
            "iyi huylu (non-malign) cilt değişiklikleridir. Genellikle zararsızdır ve "
            "tedavi gerektirmez, ancak kozmetik nedenlerle veya travmaya uğrama riski "
            "yüksekse çıkarılabilir."
        ),
        "types": [
            "Nevus (Ben) - Melanosit kümelenmesi, genellikle kahverengi",
            "Seboreik Keratoz - Yaşlılık beni, kabartılı, yapışkan görünüm",
            "Dermatofibroma - Sert, kabarık, genellikle bacaklarda",
            "Lentigo - Düz, kahverengi leke (güneş lekesi)",
            "Hemangiom - Vasküler lezyon, kırmızı/mor renk",
            "Actinic Keratosis - Ön-kanseröz, güneş hasarlı cilt"
        ],
        "characteristics": [
            "Simetrik şekil",
            "Düzgün sınırlar",
            "Tek renk (homojen pigmentasyon)",
            "Genellikle küçük boyut (<6mm)",
            "Zaman içinde stabil (değişmeyen)"
        ],
        "monitoring": (
            "Periyodik kontrol önerilir. Herhangi bir değişiklik (boyut, renk, şekil) "
            "gözlenirse mutlaka doktora başvurun. Yılda 1 kez cilt kontrolü yaptırılması "
            "önerilir, özellikle çok sayıda benli kişilerde."
        ),
        "when_to_worry": [
            "Benin aniden büyümesi veya kalınlaşması",
            "Renk değişimi veya birden fazla renk görülmesi",
            "Kaşınma, ağrı veya hassasiyet başlaması",
            "Kanama veya sızıntı",
            "Sınırların düzensizleşmesi"
        ],
        "recommended_action": (
            "DÜŞÜK-ORTA RİSK: Rutin takip önerilir. "
            "Lezyon değişiklik gösterirse dermatolojik değerlendirme gereklidir. "
            "6-12 aylık kontroller yeterli olabilir."
        ),
        "urgency": "LOW"
    },
    
    "general_info": {
        "prevention": [
            "Güneşten korunma (SPF 30+ güneş kremi)",
            "Güneş ışığından kaçınma (özellikle 10:00-16:00 arası)",
            "Koruyucu kıyafet (uzun kol, şapka, güneş gözlüğü)",
            "Solaryum kullanmaktan kaçınma",
            "Düzenli cilt kontrolleri",
            "Kendi kendine cilt muayenesi (aylık)"
        ],
        "early_detection": [
            "Aylık kendi kendine cilt muayenesi (ABCDE kuralı)",
            "Yıllık dermatolojik kontrol (özellikle riskli gruplarda)",
            "Değişen benlerden şüphelenmek",
            "Fotoğrafik dokümantasyon (büyük benler için)",
            "Aile üyelerini de kontrol ettirmek (genetik risk)"
        ],
        "diagnosis_methods": [
            "Dermoskopi - Lezyon yüzeyinin büyütülmüş incelemesi",
            "Dijital dermoskopi - Takip için görüntü kayıt",
            "Eksizyon biyopsisi - Tam çıkarma ve histopatolojik inceleme",
            "İnsizyon biyopsisi - Kısmi örnek alma (büyük lezyonlarda)",
            "Sentinel lenf nodu biyopsisi - Metastaz araştırma"
        ],
        "staging": {
            "in_situ": "Melanoma sadece epidermiste, metastaz riski yok",
            "stage_I": "İnce melanoma (<2mm), lenf nodu negatif",
            "stage_II": "Kalın melanoma (>2mm), lenf nodu negatif",
            "stage_III": "Lenf nodu tutulumu var",
            "stage_IV": "Uzak metastaz var (akciğer, karaciğer, beyin)"
        },
        "prognosis": {
            "early": "Erken evre melanoma (Stage I-II): 5 yıllık sağkalım >90%",
            "regional": "Bölgesel yayılım (Stage III): 5 yıllık sağkalım %40-70%",
            "metastatic": "Metastatik (Stage IV): 5 yıllık sağkalım %10-25%",
            "key_message": "ERKEN TEŞHİS HAYAT KURTARIR!"
        }
    },
    
    "model_performance": {
        "metrics": {
            "accuracy": "82.31%",
            "precision": "47.51%",
            "recall": "85.95%",
            "auc": "0.9233 (Mükemmel)",
            "sensitivity": "85.95%",
            "specificity": "81.61%"
        },
        "interpretation": {
            "high_recall": (
                "Model, melanoma vakalarının %85.95'ini başarıyla tespit edebiliyor. "
                "Bu, modelin melanoma taraması için güçlü bir araç olduğunu gösterir."
            ),
            "low_precision": (
                "Ancak, precision değeri %47.51 gibi düşük. Bu, melanoma olarak "
                "tahmin edilen vakaların yaklaşık yarısının aslında benign olduğu anlamına gelir. "
                "Bu nedenle, her pozitif tahmin mutlaka dermatolojik muayene ile doğrulanmalıdır."
            ),
            "excellent_auc": (
                "AUC değeri 0.9233 (mükemmel seviye), modelin melanoma ve benign vakaları "
                "ayırt etme yeteneğinin çok güçlü olduğunu gösterir. Risk skorlaması güvenilirdir."
            )
        },
        "limitations": [
            "Model, kesin tanı aracı değil, sadece tarama aracıdır",
            "Yüksek false positive oranı (yanlış pozitif) nedeniyle gereksiz endişe yaratabilir",
            "Nadir melanoma tipleri için performans değişkenlik gösterebilir",
            "Görüntü kalitesi sonucu doğrudan etkiler",
            "Dermoskopi görüntüleri için optimize edilmemiştir",
            "Klinik bilgiler (yaş, lokasyon, değişim öyküsü) dikkate alınmaz"
        ],
        "appropriate_use": [
            "İlk tarama aracı olarak (screening tool)",
            "Dermatoloji kliniklerinde karar destek sistemi olarak",
            "Yüksek riskli hastaları önceliklendirmek için",
            "Tele-dermatoloji uygulamalarında ön değerlendirme için"
        ],
        "inappropriate_use": [
            "Tek başına kesin tanı koymak için",
            "Acil müdahale gerektiren vakalarda geciktirici olarak",
            "Biyopsi kararını tek başına belirlemek için",
            "Yasal sorumluluk taşıyan resmi tanı için"
        ]
    }
}


def get_context_for_prediction(prediction: str, confidence: float, risk_level: str) -> str:
    """
    Model tahminine göre ilgili tıbbi bağlamı oluşturur.
    
    Args:
        prediction: Model tahmini ('benign' veya 'melanoma')
        confidence: Güven skoru (0.0 - 1.0)
        risk_level: Risk seviyesi ('low', 'medium', 'high')
        
    Returns:
        Markdown formatında tıbbi bağlam metni
    """
    kb = MEDICAL_KNOWLEDGE_BASE
    
    context_parts = []
    
    # 1. Ana tanım
    if prediction in kb:
        context_parts.append(f"## {prediction.upper()} Tanımı\n{kb[prediction]['definition']}")
    
    # 2. Risk faktörleri (sadece melanoma için)
    if prediction == 'melanoma' and risk_level in ['medium', 'high']:
        risk_factors = kb['melanoma']['risk_factors']
        context_parts.append(
            "## Risk Faktörleri\n" +
            "\n".join(f"- {rf}" for rf in risk_factors)
        )
    
    # 3. ABCDE kuralı (melanoma için)
    if prediction == 'melanoma':
        abcde = kb['melanoma']['abcde_rule']
        context_parts.append(
            "## ABCDE Kuralı (Melanoma Değerlendirmesi)\n" +
            "\n".join(f"- **{key}**: {value}" for key, value in abcde.items())
        )
    
    # 4. Benign lezyon tipleri (benign için)
    if prediction == 'benign':
        types = kb['benign']['types']
        context_parts.append(
            "## Yaygın Benign Lezyon Tipleri\n" +
            "\n".join(f"- {t}" for t in types)
        )
    
    # 5. Önerilen aksiyon
    context_parts.append(
        f"## Önerilen Klinik Aksiyon\n{kb[prediction]['recommended_action']}"
    )
    
    # 6. Model güvenilirliği uyarısı
    if confidence < 0.7:
        context_parts.append(
            f"⚠️ **DİKKAT**: Model güven skoru nispeten düşük (%{confidence*100:.1f}). "
            f"Sonuç dikkatle yorumlanmalı ve mutlaka klinik değerlendirme ile desteklenmelidir."
        )
    
    # 7. Model performans bilgisi
    model_perf = kb['model_performance']
    context_parts.append(
        "## Model Performans Bilgisi\n"
        f"- **Recall (Sensitivity)**: {model_perf['metrics']['recall']} - "
        f"Melanoma vakalarının büyük çoğunluğu yakalanır\n"
        f"- **Precision**: {model_perf['metrics']['precision']} - "
        f"⚠️ Her pozitif tahmin doğrulanmalıdır\n"
        f"- **AUC**: {model_perf['metrics']['auc']} - "
        f"Mükemmel ayırt etme gücü"
    )
    
    # 8. Genel uyarı
    context_parts.append(
        "## 🏥 ÖNEMLİ UYARI\n"
        "Bu sistem **tıbbi cihaz değildir** ve **kesin tanı aracı olarak kullanılamaz**. "
        "Sonuçlar sadece **karar destek** amacıyla değerlendirilmeli ve "
        "mutlaka **dermatolojik muayene** ile doğrulanmalıdır."
    )
    
    return "\n\n".join(context_parts)


def get_recommendations_for_risk_level(risk_level: str, prediction: str) -> list:
    """
    Risk seviyesine göre spesifik öneriler döndürür.
    
    Args:
        risk_level: 'low', 'medium', 'high'
        prediction: 'benign' veya 'melanoma'
        
    Returns:
        Öneriler listesi
    """
    recommendations = []
    
    if risk_level == 'high':
        recommendations.extend([
            "🚨 ACİL: Dermatolojik muayene en kısa sürede yapılmalıdır",
            "Dermoskopik inceleme mutlaka gereklidir",
            "Biyopsi güçlü bir şekilde düşünülmelidir",
            "Hasta ile acil görüşme ayarlanmalıdır",
            "Aile öyküsü ve risk faktörleri sorgulanmalıdır"
        ])
    
    elif risk_level == 'medium':
        recommendations.extend([
            "⚠️ ÖNCELIK: Dermatolojik değerlendirme önerilir (1-2 hafta içinde)",
            "Dermoskopi ile detaylı inceleme yapılmalıdır",
            "Lezyon fotoğraflanıp takip edilmelidir",
            "Hastanın diğer benle ri de kontrol edilmelidir",
            "3-6 ay içinde kontrol muayenesi planlanmalıdır"
        ])
    
    else:  # low
        recommendations.extend([
            "✅ RUTİN: Standart takip yeterlidir",
            "Yıllık dermatolojik kontrol önerilir",
            "Kendi kendine aylık cilt muayenesi yapılmalıdır",
            "Değişiklik gözlenirse tekrar değerlendirilmelidir",
            "Güneşten korunma önlemleri hatırlatılmalıdır"
        ])
    
    # Model limitasyonları uyarısı
    if prediction == 'melanoma':
        recommendations.append(
            "⚠️ NOT: Model %47.51 precision ile çalışır. "
            "Pozitif tahminlerin yaklaşık yarısı false positive olabilir. "
            "Klinik değerlendirme zorunludur."
        )
    
    return recommendations


if __name__ == '__main__':
    """Test script"""
    print("🧪 Medical Knowledge Base Test")
    print("=" * 60)
    
    # Örnek kullanım: Melanoma tahmini, yüksek risk
    print("\n📋 Örnek 1: Yüksek Riskli Melanoma Tahmini")
    print("-" * 60)
    context = get_context_for_prediction('melanoma', 0.85, 'high')
    print(context)
    
    print("\n\n📋 Örnek 2: Düşük Riskli Benign Tahmini")
    print("-" * 60)
    context = get_context_for_prediction('benign', 0.92, 'low')
    print(context)
    
    print("\n\n📋 Örnek 3: Risk Seviyesine Göre Öneriler")
    print("-" * 60)
    for risk in ['high', 'medium', 'low']:
        recs = get_recommendations_for_risk_level(risk, 'melanoma')
        print(f"\n{risk.upper()} Risk Önerileri:")
        for rec in recs:
            print(f"  {rec}")

