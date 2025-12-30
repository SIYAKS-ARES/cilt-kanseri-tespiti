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
- [Proje Yapısı](#-proje-yapısı)
- [Alt Projeler](#-alt-projeler)
- [Hızlı Başlangıç](#-hızlı-başlangıç)
- [Dokümantasyon](#-dokümantasyon)
- [Model Performansı](#-model-performansı)
- [Kullanım](#-kullanım)
- [Geliştirme](#-geliştirme)
- [Katkıda Bulunma](#-katkıda-bulunma)
- [Lisans](#-lisans)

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
- **Model**: PyTorch tabanlı CNN
- **Sınıflar**: Benign / Melanoma (Binary Classification)
- **Input**: 224x224 veya 299x299 RGB görüntüler
- **Output**: Sınıf tahmini + Güven skorları
- **Model Dosyaları**: 15 eğitilmiş model (Classic ve SC varyantları)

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

---

## 📁 Proje Yapısı

### Ana Proje (Organize Yapı)

```
cilt-kanseri-tespiti/
├── src/                    # 📦 Kaynak kod (13 Python dosyası)
│   ├── core/              # Çekirdek modüller
│   │   ├── model_handler.py
│   │   └── preprocessor.py
│   ├── api/               # Flask API
│   │   ├── app.py
│   │   ├── routes/
│   │   └── middleware/
│   ├── llm/               # LLM entegrasyonu
│   │   ├── services.py
│   │   ├── prompts.py
│   │   └── knowledge_base.py
│   ├── utils/             # Yardımcı fonksiyonlar
│   │   └── file_utils.py
│   └── web/               # Web arayüzü
│       ├── static/
│       └── templates/
│
├── models/                 # 🤖 Model dosyaları (15 model)
│   ├── trained/
│   │   ├── classic/      # Classic model varyantları
│   │   └── sc/           # Self-Certainty model varyantları
│   └── checkpoints/
│
├── data/                   # 📊 Veri dosyaları
│   ├── raw/              # Ham veri
│   ├── processed/        # İşlenmiş veri
│   └── external/         # Harici veri kaynakları
│
├── experiments/           # 🔬 Deneyler ve Notebook'lar (6 notebook)
│   ├── notebooks/
│   ├── scripts/
│   └── results/
│
├── tests/                  # 🧪 Test dosyaları
│   ├── unit/
│   ├── integration/
│   └── fixtures/
│
├── docs/                   # 📚 Dokümantasyon (16 MD dosyası)
│   ├── user_guide/
│   ├── technical/
│   ├── research/
│   └── project/
│
├── literature/             # 📖 Literatür ve referanslar
│   ├── papers/            # PDF makaleler (16 dosya)
│   ├── bibliography/      # BibTeX dosyaları (47 dosya)
│   ├── notes/
│   └── wos/              # Web of Science verileri
│
├── configs/                # ⚙️ Yapılandırma dosyaları
│   ├── default.yaml
│   ├── development.yaml
│   └── model_configs/
│
├── scripts/                # 🔧 Yardımcı scriptler
├── archive/                # 📦 Arşivlenmiş projeler
├── logs/                   # 📝 Log dosyaları
├── outputs/                # 📤 Çıktı dosyaları
└── uploads/                # 📥 Yüklenen dosyalar
```

### Alt Projeler

Bu repository ayrıca aşağıdaki alt projeleri içerir:

1. **`cilt-kanseri-tespit-sistemi/`** - Eski sistem implementasyonu (51 dosya)
2. **`Intuitor-main/`** - Self-Certainty tabanlı RL araştırma projesi (885 dosya)
3. **`transformer-signlang/`** - Türk İşaret Dili çeviri sistemi (320 dosya)
4. **`nexus/`** - Neo4j tabanlı bilimsel yayın ağı analiz sistemi (56,191 dosya)

Detaylı yapı için: [docs/project/PROJE_YAPISI_PLANI.md](docs/project/PROJE_YAPISI_PLANI.md)

---

## 🔬 Alt Projeler

### 1. cilt-kanseri-tespit-sistemi
Eski sistem implementasyonu. Tüm özellikler yeni yapıya (`src/`) taşınmıştır.

### 2. Intuitor-main
**Self-Certainty Based Reinforcement Learning for LLMs**

- **Açıklama**: LLM'ler için self-certainty tabanlı reinforcement learning araştırması
- **Teknoloji**: PyTorch, Hugging Face Transformers
- **İçerik**: Open-R1 ve VERL tabanlı implementasyonlar
- **Dokümantasyon**: [Intuitor-main/README_OLD.md](Intuitor-main/README_OLD.md)

### 3. transformer-signlang
**Türk İşaret Dili Çeviri Sistemi**

- **Açıklama**: Video görüntülerinden işaret dili kelimelerini tanıyan transformer modeli
- **Teknoloji**: PyTorch, MediaPipe, Transformer Architecture
- **Özellikler**: 3, 10, 226 kelime desteği
- **Dokümantasyon**: [transformer-signlang/README.md](transformer-signlang/README.md)

### 4. nexus
**Bilimsel Yayın Ağı Analiz Sistemi**

- **Açıklama**: Neo4j tabanlı citation network analiz ve görselleştirme sistemi
- **Teknoloji**: FastAPI, Neo4j, Next.js, TypeScript
- **Özellikler**: Web of Science veri import, graph analizi
- **Dokümantasyon**: [nexus/README.md](nexus/README.md)

---

## 🚀 Hızlı Başlangıç

### Ön Gereksinimler

- Python 3.9 veya üzeri
- pip (Python package manager)
- 8 GB RAM (minimum)
- 2 GB disk alanı

### Kurulum

```bash
# 1. Repoyu klonla
git clone <repo-url>
cd cilt-kanseri-tespiti

# 2. Virtual environment oluştur
python -m venv venv
source venv/bin/activate  # macOS/Linux
# veya
venv\Scripts\activate  # Windows

# 3. Bağımlılıkları yükle
pip install -r requirements.txt
# veya
pip install -e .

# 4. Environment variables ayarla
cp .env.example .env
# .env dosyasını düzenle ve API key'lerini ekle
```

### Çalıştırma

```bash
# Flask uygulamasını başlat
python -m src.api.app
# veya
flask --app src.api.app run
```

Tarayıcınızda açın: **http://localhost:5005**

**Detaylı kurulum için**: [docs/user_guide/installation.md](docs/user_guide/installation.md)

---

## 📚 Dokümantasyon

Proje kapsamlı dokümantasyona sahiptir:

| Kategori | Doküman | Açıklama |
|----------|---------|----------|
| **Kullanıcı** | [Kurulum](docs/user_guide/installation.md) | Adım adım kurulum rehberi |
| | [Hızlı Başlangıç](docs/user_guide/quick_start.md) | Hızlı başlangıç kılavuzu |
| | [Kullanım](docs/user_guide/usage.md) | Sistem kullanım rehberi |
| **Teknik** | [Mimari](docs/technical/architecture.md) | Sistem mimarisi ve tasarım |
| | [API Referansı](docs/technical/api_reference.md) | API endpoint dokümantasyonu |
| **Araştırma** | [Metodoloji](docs/research/methodology.md) | Araştırma metodolojisi |
| | [Sonuçlar](docs/research/results.md) | Model performans sonuçları |
| **Proje** | [Proje Planı](docs/project/project_plan.md) | Detaylı proje planı |
| | [Changelog](docs/project/changelog.md) | Değişiklik geçmişi |

Tüm dokümantasyon: [docs/README.md](docs/README.md)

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

### Klinik Yorum

✅ **Güçlü Yönler**:
- Yüksek Recall (85.95%): Melanoma vakalarının çoğunu yakalıyor
- Mükemmel AUC (0.9233): Güvenilir risk skorlaması
- İyi Specificity (81.61%): Benign vakaları doğru tanıyor

⚠️ **Dikkat Edilmesi Gerekenler**:
- Düşük Precision (47.51%): Yüksek false positive oranı
- Her pozitif melanoma tahmini için ikincil değerlendirme şart
- Kesin tanı için histopatolojik inceleme gerekli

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

Detaylı API dokümantasyonu için: [docs/technical/api_reference.md](docs/technical/api_reference.md)

---

## 🛠️ Geliştirme

### Geliştirme Ortamı

```bash
# Debug mode
export FLASK_DEBUG=1
python -m src.api.app
```

### Test Çalıştırma

```bash
pytest tests/
```

### Kod Standartları

- **Python**: PEP 8
- **Docstrings**: Google style
- **Type hints**: Encouraged

---

## 📈 Proje İstatistikleri

- **Python Dosyaları**: 13 (ana proje)
- **Model Dosyaları**: 15 eğitilmiş model
- **Dokümantasyon**: 16 MD dosyası
- **Notebook'lar**: 6 Jupyter notebook
- **Literatür**: 47 .bib dosyası, 16 makale
- **Test Dosyaları**: 14 Python test dosyası

---

## 🤝 Katkıda Bulunma

Katkılarınızı bekliyoruz! Lütfen şu adımları izleyin:

1. **Fork** edin
2. **Feature branch** oluşturun (`git checkout -b feature/amazing-feature`)
3. **Commit** edin (`git commit -m 'feat: amazing feature'`)
4. **Push** edin (`git push origin feature/amazing-feature`)
5. **Pull Request** açın

---

## 📄 Lisans

Bu proje [MIT License](LICENSE) altında lisanslanmıştır.

**NOT**: Model ve eğitim verisi farklı lisanslara sahip olabilir. Commercial use için lisans kontrolü yapılmalıdır.

---

## 📞 İletişim

### Proje Sahibi
**Sıya Aksareş**

### Destek
- 🐛 **Bug Report**: GitHub Issues
- 💡 **Feature Request**: GitHub Discussions
- 📚 **Docs**: [docs/](docs/)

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

## 🔗 İlgili Projeler

- [Intuitor](Intuitor-main/) - Self-Certainty based RL research
- [Transformer Sign Language](transformer-signlang/) - Turkish Sign Language translation
- [Nexus](nexus/) - Academic publication network analysis

---

**Made with ❤️ for better healthcare**

🏥 **Cilt kanseri erken tespiti hayat kurtarır!**

---

**Son Güncelleme**: 2025-01-28  
**Versiyon**: 1.0.0  
**Durum**: 🟡 Development
