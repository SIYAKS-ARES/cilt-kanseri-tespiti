# 📖 Kullanım Rehberi - Cilt Kanseri Tespit Sistemi

## 🎯 Sistem Nasıl Çalışır?

### Model Detayları

**best_model.pth** - Melanoma Tespit Modeli v.01

| Özellik | Değer |
|---------|-------|
| **Mimari** | ResNet50 / EfficientNet-B0 (otomatik tespit) |
| **Input Format** | RGB görüntü, 224x224 piksel |
| **Output** | 2 sınıf (Benign / Melanoma) |
| **Trained On** | 45,534 ISIC görüntü |
| **Accuracy** | 82.31% |
| **AUC** | 0.9233 (Mükemmel) |

---

## 📸 Görüntü Formatı

### Desteklenen Formatlar
- ✅ **PNG** (.png)
- ✅ **JPEG** (.jpg, .jpeg)
- ❌ GIF, BMP, TIFF (desteklenmez)

### Görüntü Gereksinimleri
- **Boyut**: Maksimum 10 MB
- **Çözünürlük**: En az 224x224 piksel (daha büyük otomatik resize edilir)
- **Renk**: RGB (3 channel)
- **İçerik**: Cilt lezyonu görüntüsü

### Önerilen Görüntü Kalitesi
- 📷 **İyi Işıklandırma**: Net, parlak görüntüler
- 🔍 **Yakın Çekim**: Lezyon net bir şekilde görünmeli
- 📐 **Merkez**: Lezyon görüntünün merkezinde olmalı
- 🚫 **Bulanıklık Yok**: Titreme veya bulanıklık modeli etkiler

---

## 🔄 İşlem Akışı

### 1. Görüntü Yükleme

```
Doktor → Web Arayüzü → Dosya Seç/Sürükle Bırak
                              ↓
                    Validation (Format, Size)
                              ↓
                    Güvenli Kaydetme (UUID)
                              ↓
                    Önizleme Gösterimi
```

### 2. Model İnference

```
Yüklenen Görüntü
      ↓
Preprocessing
  - Resize: 224x224
  - RGB Conversion
  - Tensor Transform
  - Normalize (ImageNet stats)
      ↓
PyTorch Model
  - Forward Pass
  - Softmax
      ↓
Raw Output
  - [prob_benign, prob_melanoma]
```

### 3. Sonuç İşleme

```
Model Çıktısı
      ↓
Parse & Format
  - Sınıf: Benign/Melanoma
  - Güven: 0-100%
  - Risk: Low/Medium/High
      ↓
RAG Bağlamı Oluştur
  - İlgili tıbbi bilgiler
  - ABCDE kuralı
  - Model metrikleri
      ↓
LLM Promptu Oluştur
  - Persona: Dermatoloji profesörü
  - Bağlam: Model + RAG
  - Format: 5 bölüm
      ↓
LLM API Çağrısı
  - Gemini/OpenAI/Claude
  - Structured Output
      ↓
Sonuç Gösterimi
```

---

## 🎨 Web Arayüzü Kullanımı

### Adım 1: Sisteme Erişim
```
http://localhost:5005/analyze
```

### Adım 2: Görüntü Yükleme
**Yöntem A: Tıkla ve Seç**
1. Upload alanına tıklayın
2. Dosya seçiciden görüntü seçin
3. Önizleme belirecek

**Yöntem B: Sürükle Bırak**
1. Görüntüyü dosya gezgininden sürükleyin
2. Upload alanına bırakın
3. Otomatik yükleme başlar

### Adım 3: Analiz
1. **"Analiz Et"** butonuna basın
2. Loading göstergesi belirecek (5-8 saniye)
3. Sonuçlar ekranda görünecek

### Adım 4: Sonuçları İnceleme

**Sol Panel - Tahmin Sonuçları:**
- 🎯 **Sınıf**: BENIGN veya MELANOMA
- 📊 **Risk Badge**: Low/Medium/High
- 📈 **Güven Skoru**: Progress bar (0-100%)
- 📉 **Olasılıklar**: Benign % / Melanoma %
- ℹ️ **Model Metrikleri**: Accuracy, Precision, Recall

**Sağ Panel - Tıbbi Değerlendirme:**
- 💬 **Açıklama**: Model sonucunun yorumu
- 📋 **Öneriler**: Klinik öneriler (3-5 madde)
- ⚠️ **Risk Değerlendirmesi**: Hastanın risk profili
- 👣 **Sonraki Adımlar**: Dermoskopi, biyopsi vs.
- 🚨 **Uyarılar**: Kritik dikkat noktaları

---

## 🔍 Sonuç Yorumlama

### Benign (İyi Huylu) Sonucu

**Örnek Çıktı:**
```json
{
  "prediction": "benign",
  "confidence": 0.92,
  "risk_level": "low",
  "probabilities": {
    "benign": 0.92,
    "melanoma": 0.08
  }
}
```

**Ne Anlama Gelir?**
- ✅ Lezyon büyük olasılıkla iyi huylu
- ✅ Düşük risk seviyesi
- ✅ Rutin takip yeterli olabilir
- ⚠️ Değişim gözlenirse tekrar değerlendirin

**LLM Açıklaması Örneği:**
```
Açıklama: Model sonuçları benign (iyi huylu) lezyon lehine 
güçlü kanıt göstermektedir (%92 güven). Risk seviyesi düşüktür.

Öneriler:
- Periyodik kontrol önerilir (6-12 ay)
- Lezyon değişikliği izlenmeli
- Self-examination eğitimi verilebilir

Risk Değerlendirmesi: Düşük risk. Rutin takip yeterlidir.

Sonraki Adımlar:
- Hasta bilgilendirmesi
- Takip planı oluşturma
- Lezyon fotoğraflama (opsiyonel)

Dikkat Edilmesi Gerekenler:
- Bu sonuç kesin tanı değildir
- Lezyon değişiklik gösterirse tekrar değerlendirin
```

---

### Melanoma (Kötü Huylu) Sonucu

**Örnek Çıktı:**
```json
{
  "prediction": "melanoma",
  "confidence": 0.87,
  "risk_level": "high",
  "probabilities": {
    "benign": 0.13,
    "melanoma": 0.87
  }
}
```

**Ne Anlama Gelir?**
- 🚨 Lezyon melanoma olabilir (yüksek şüphe)
- ⚠️ Yüksek risk seviyesi
- 🏥 ACİL dermatolojik muayene gerekli
- 🔬 Biyopsi güçlü bir şekilde önerilir

**ÖNEMLİ NOT:**
> Model %47.51 precision ile çalışır. Bu, melanoma olarak 
> tahmin edilen vakaların yaklaşık yarısının aslında benign 
> olduğu anlamına gelir. **Her pozitif melanoma tahmini 
> mutlaka dermatolojik muayene ile doğrulanmalıdır!**

**LLM Açıklaması Örneği:**
```
Açıklama: Model sonuçları yüksek melanoma riski göstermektedir 
(%87 güven). Risk seviyesi yüksek olarak değerlendirilmiştir.

Öneriler:
- 🚨 ACİL: Dermatolojik muayene en kısa sürede
- Dermoskopik inceleme mutlaka yapılmalı
- Biyopsi güçlü bir şekilde düşünülmelidir
- Hasta ile acil görüşme ayarlanmalı
- Aile öyküsü sorgulanmalı

Risk Değerlendirmesi: Yüksek risk. Model yüksek melanoma 
olasılığı gösteriyor. Ancak, modelin false positive oranı 
yüksektir (%18.39). Kesin tanı için histopatolojik 
inceleme şarttır.

Sonraki Adımlar:
- Dermatolojik muayene (1-2 gün içinde)
- Dermoskopi
- Biyopsi planlaması
- Hasta bilgilendirmesi (endişe yönetimi)

Dikkat Edilmesi Gerekenler:
- Bu sonuç kesin tanı DEĞİLDİR
- Model %47.51 precision ile çalışır - false positive yüksek
- Klinik değerlendirme ZORUNLUDUR
- Acil olgularda model bekletilmeden müdahale edilmelidir
```

---

## 📊 Risk Seviyeleri

### 🟢 Low Risk (Düşük Risk)
- Benign tahmin + yüksek güven (>80%)
- **Eylem**: Rutin takip, 6-12 ay kontrol
- **Aciliyet**: Normal randevu

### 🟡 Medium Risk (Orta Risk)
- Benign düşük güven VEYA Melanoma düşük güven
- **Eylem**: Dermoskopi + 3-6 ay takip
- **Aciliyet**: 1-2 hafta içinde değerlendirme

### 🔴 High Risk (Yüksek Risk)
- Melanoma tahmin + orta/yüksek güven (>60%)
- **Eylem**: ACİL dermatolojik muayene + biyopsi
- **Aciliyet**: 1-2 gün içinde

---

## 💻 API Kullanımı (Gelişmiş)

### Python Örneği

```python
import requests

# 1. Görüntü Yükleme
with open('lezyon.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:5005/api/upload_image',
        files={'file': f}
    )
    file_id = response.json()['file_id']
    print(f"✅ Dosya yüklendi: {file_id}")

# 2. Analiz
response = requests.post(
    'http://localhost:5005/api/analyze',
    json={
        'file_id': file_id,
        'provider': 'gemini',  # veya 'openai', 'claude'
        'include_llm': True
    }
)

result = response.json()

# 3. Sonuçları Görüntüle
if result['success']:
    pred = result['prediction']
    llm = result['llm_explanation']
    
    print(f"\n🎯 Tahmin: {pred['class'].upper()}")
    print(f"📊 Güven: {pred['confidence_percent']}")
    print(f"⚠️ Risk: {pred['risk_level'].upper()}")
    
    print(f"\n💬 Açıklama:")
    print(llm['clinical_interpretation'])
    
    print(f"\n📋 Öneriler:")
    for rec in llm['recommendations']:
        print(f"  - {rec}")
```

### cURL Örneği

```bash
# 1. Görüntü Yükleme
curl -X POST \
  -F "file=@lezyon.jpg" \
  http://localhost:5005/api/upload_image

# Response: {"success": true, "file_id": "abc123.jpg"}

# 2. Analiz
curl -X POST \
  -H "Content-Type: application/json" \
  -d '{
    "file_id": "abc123.jpg",
    "provider": "gemini",
    "include_llm": true
  }' \
  http://localhost:5005/api/analyze
```

---

## ⚠️ Önemli Uyarılar ve Limitasyonlar

### Yasal Uyarı
🏥 **Bu sistem tıbbi cihaz DEĞİLDİR!**

- ❌ Kesin tanı aracı olarak kullanılamaz
- ❌ Doktor muayenesinin yerini ALMAZ
- ❌ Tedavi önerisi SUNAMAZ
- ✅ Sadece KARAR DESTEK aracıdır
- ✅ Klinik değerlendirmeyi DESTEKLER

### Model Limitasyonları

**1. Yüksek False Positive Oranı (%18.39)**
- Her 5 benign lezyondan ~1'i yanlışlıkla melanoma deniyor
- **Sonuç**: Gereksiz endişe ve biyopsiler

**2. Düşük Precision (%47.51)**
- Melanoma tahminlerinin sadece yarısı doğru
- **Sonuç**: Her pozitif tahmin doğrulanmalı

**3. İyi Recall (%85.95)**
- Melanoma vakalarının %85.95'i yakalanıyor
- **Sonuç**: Sadece %14.05 kaçırılıyor (iyi)

**4. Mükemmel AUC (0.9233)**
- Sınıflar arası ayırt etme gücü çok iyi
- **Sonuç**: Risk skorlaması güvenilir

### Görüntü Limitasyonları
- ❌ Dermoskopi görüntüleri için optimize edilmemiş
- ❌ Nadir melanoma tipleri için sınırlı veri
- ❌ Düşük kalite görüntüler sonucu etkiler
- ❌ Klinik bilgiler (yaş, lokasyon) dikkate alınmaz

### LLM Limitasyonları
- 💰 Maliyet: İstek başına $0.001-$0.015
- 🌐 Internet gerekli
- ⏱️ Yanıt süresi: 2-5 saniye
- 🔄 API limitleri: Provider'a bağlı

---

## 🔒 Gizlilik ve Güvenlik

### Veri Güvenliği
- ✅ Yüklenen görüntüler **24 saat sonra otomatik silinir**
- ✅ Hasta bilgileri **hiçbir zaman loglanmaz**
- ✅ Dosya isimleri **UUID ile şifrelenir**
- ✅ Magic number check (gerçek dosya tipi)
- ✅ Size limits (10 MB max)

### HTTPS Zorunlu (Production)
Gerçek ortamda mutlaka HTTPS kullanın:
```bash
# Nginx + Let's Encrypt örneği
sudo certbot --nginx -d yourdomain.com
```

### GDPR/KVKK Uyumluluğu
- Hasta onayı alınmalı
- Veri işleme süresi belirtilmeli (24 saat)
- Veri silme hakkı tanınmalı
- Log dosyaları düzenli temizlenmeli

---

## 📞 Destek ve Sorun Giderme

### Sık Sorulan Sorular

**S: Model ne kadar güvenilir?**
A: Model %82.31 accuracy ve 0.9233 AUC ile çalışır. İlk tarama için mükemmel, ancak kesin tanı için biyopsi şarttır.

**S: Her pozitif melanoma tahmini doğru mu?**
A: HAYIR! Model %47.51 precision ile çalışır. Melanoma tahminlerinin yaklaşık yarısı yanlış pozitif. Her pozitif sonuç mutlaka doğrulanmalıdır.

**S: Hangi LLM provider'ı kullanmalıyım?**
A: Gemini Flash önerilir (ucuz: $0.001/request, yeterli kalite).

**S: Görüntü formatı ne olmalı?**
A: PNG veya JPEG, RGB, en az 224x224 piksel, max 10 MB.

**S: Sistem ne kadar sürede sonuç veriyor?**
A: Model inference: 1-2 sn, LLM açıklaması: 2-5 sn, Toplam: ~5-8 sn.

---

## 🎓 Eğitim Materyalleri

### Doktorlar İçin
- 📹 [Video Eğitim] - Sistem kullanımı (yakında)
- 📄 [PDF Rehber] - Sonuçları yorumlama (yakında)
- 🎤 [Webinar] - Q&A oturumu (yakında)

### Teknik Ekip İçin
- 📚 `MIMARI_DOKUMANTASYON.md` - Teknik detaylar
- 🔧 `API_DOCUMENTATION.md` - API referansı (yakında)
- 🧪 `test_system.py` - Sistem testleri

---

**Son Güncelleme**: 17 Ekim 2025  
**Versiyon**: 1.0  
**Durum**: ✅ HAZIR

---

**🏥 Erken teşhis hayat kurtarır!**

