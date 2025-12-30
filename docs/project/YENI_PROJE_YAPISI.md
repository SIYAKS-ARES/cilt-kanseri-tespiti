# 🌳 Cilt Kanseri Tespit Sistemi - Yeni Proje Yapısı

## 📊 Mevcut vs Hedef Yapı Karşılaştırması

### 🔴 Mevcut Durum (Karmaşık)
```
cilt-kanseri-tespiti/
├── Model/                    # Model dosyaları dağınık
├── cilt-kanseri-tespit-sistemi/  # Ana sistem
├── Intuitor-main/            # İlgisiz araştırma projesi
├── notebooks/                # Notebook'lar
├── notebook0f4ae31d21.ipynb  # Kök dizinde notebook
├── test/                     # Test dosyaları
├── Doc/                      # Dokümantasyon + literatür karışık
├── ai_skin_cancer/           # Literatür .bib dosyaları
├── Skin Cancer u Melanoma .bib/  # Daha fazla .bib
├── nexus/                    # İlgisiz Neo4j projesi
├── transformer-signlang/     # İlgisiz proje
└── ... (20+ farklı klasör)
```

### ✅ Hedef Yapı (Organize)
```
cilt-kanseri-tespiti/
├── src/                      # 📦 Tüm kaynak kod
│   ├── core/                 # Çekirdek modüller
│   ├── api/                  # Flask API
│   ├── llm/                  # LLM entegrasyonu
│   ├── utils/                # Yardımcı fonksiyonlar
│   └── web/                  # Web arayüzü
│
├── models/                   # 🤖 Tüm modeller (gitignore)
│   ├── trained/
│   │   ├── classic/
│   │   └── sc/
│   └── checkpoints/
│
├── data/                     # 📊 Veri dosyaları
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── experiments/              # 🔬 Deneyler
│   ├── notebooks/
│   ├── scripts/
│   └── results/
│
├── tests/                    # 🧪 Testler
│   ├── unit/
│   ├── integration/
│   └── fixtures/
│
├── docs/                     # 📚 Dokümantasyon
│   ├── user_guide/
│   ├── technical/
│   ├── research/
│   └── project/
│
├── literature/               # 📖 Literatür
│   ├── papers/
│   ├── bibliography/
│   └── notes/
│
├── configs/                  # ⚙️ Yapılandırma
├── scripts/                  # 🔧 Yardımcı scriptler
├── archive/                  # 📦 Eski/ilgisiz projeler
└── README.md                 # Ana dokümantasyon
```

---

## 🎯 Detaylı Klasör Yapısı

```
cilt-kanseri-tespiti/
│
├── 📄 README.md                    # Ana proje açıklaması
├── 📄 LICENSE                      # Lisans
├── 📄 requirements.txt             # Python bağımlılıkları
├── 📄 setup.py                     # Paket kurulumu
├── 📄 pyproject.toml               # Modern Python config
├── 📄 .gitignore                   # Git ignore kuralları
│
├── 📦 src/                         # ANA KAYNAK KOD
│   ├── __init__.py
│   │
│   ├── core/                       # Çekirdek işlevsellik
│   │   ├── __init__.py
│   │   ├── model_handler.py        # Model yükleme/inference
│   │   ├── preprocessor.py         # Görüntü ön işleme
│   │   └── config.py               # Yapılandırma yönetimi
│   │
│   ├── api/                        # Flask API katmanı
│   │   ├── __init__.py
│   │   ├── app.py                  # Ana Flask uygulaması
│   │   ├── routes/                 # API endpoint'leri
│   │   │   ├── __init__.py
│   │   │   ├── upload.py           # Görüntü yükleme
│   │   │   ├── analyze.py           # Analiz endpoint'i
│   │   │   └── health.py            # Health check
│   │   └── middleware/             # Middleware'ler
│   │       ├── __init__.py
│   │       ├── auth.py
│   │       └── rate_limit.py
│   │
│   ├── llm/                        # LLM entegrasyonu
│   │   ├── __init__.py
│   │   ├── services.py             # Multi-provider LLM
│   │   ├── prompts.py              # Prompt şablonları
│   │   └── knowledge_base.py       # RAG bilgi tabanı
│   │
│   ├── utils/                       # Yardımcı fonksiyonlar
│   │   ├── __init__.py
│   │   ├── file_utils.py           # Dosya işlemleri
│   │   ├── image_utils.py           # Görüntü yardımcıları
│   │   └── validators.py            # Validasyon
│   │
│   └── web/                         # Web arayüzü
│       ├── static/                  # Statik dosyalar
│       │   ├── css/
│       │   ├── js/
│       │   └── images/
│       └── templates/               # HTML şablonları
│           ├── base.html
│           ├── index.html
│           ├── analyze.html
│           └── about.html
│
├── 🤖 models/                       # MODEL DOSYALARI (gitignore)
│   ├── trained/                     # Eğitilmiş modeller
│   │   ├── classic/                 # Classic model varyantları
│   │   │   ├── best_model_fold_1.pth
│   │   │   ├── best_model_fold_2.pth
│   │   │   └── ...
│   │   └── sc/                      # Self-Certainty modelleri
│   │       ├── v4_attention_model_fold_1.pth
│   │       └── ...
│   ├── checkpoints/                 # Eğitim checkpoint'leri
│   └── README.md                    # Model açıklaması
│
├── 📊 data/                         # VERİ DOSYALARI
│   ├── raw/                         # Ham veri (gitignore)
│   │   ├── isic/                    # ISIC dataset
│   │   └── test_images/             # Test görüntüleri
│   ├── processed/                   # İşlenmiş veri (gitignore)
│   ├── external/                    # Harici veri kaynakları
│   └── README.md                    # Veri açıklaması
│
├── 🔬 experiments/                  # DENEYLER VE NOTEBOOK'LAR
│   ├── notebooks/                   # Jupyter notebook'lar
│   │   ├── 01_data_exploration.ipynb
│   │   ├── 02_model_training.ipynb
│   │   ├── 03_model_evaluation.ipynb
│   │   └── kaggle/                  # Kaggle notebook'ları
│   │
│   ├── scripts/                     # Deney scriptleri
│   │   ├── train_model.py
│   │   ├── evaluate_model.py
│   │   └── hyperparameter_search.py
│   │
│   └── results/                     # Deney sonuçları (gitignore)
│       ├── training_logs/
│       ├── evaluation_metrics/
│       └── visualizations/
│
├── 🧪 tests/                         # TEST DOSYALARI
│   ├── __init__.py
│   ├── unit/                        # Unit testler
│   │   ├── test_model_handler.py
│   │   ├── test_preprocessor.py
│   │   ├── test_llm_services.py
│   │   └── test_file_utils.py
│   │
│   ├── integration/                 # Integration testler
│   │   ├── test_api_endpoints.py
│   │   ├── test_full_pipeline.py
│   │   └── test_system.py
│   │
│   ├── fixtures/                    # Test verileri
│   │   └── sample_images/
│   │
│   └── conftest.py                  # Pytest konfigürasyonu
│
├── 📚 docs/                          # DOKÜMANTASYON
│   ├── README.md                    # Dokümantasyon indeksi
│   │
│   ├── user_guide/                  # Kullanıcı kılavuzu
│   │   ├── installation.md
│   │   ├── quick_start.md
│   │   ├── usage.md
│   │   └── troubleshooting.md
│   │
│   ├── technical/                   # Teknik dokümantasyon
│   │   ├── architecture.md
│   │   ├── api_reference.md
│   │   ├── model_details.md
│   │   └── deployment.md
│   │
│   ├── research/                    # Araştırma dokümantasyonu
│   │   ├── methodology.md
│   │   ├── experiments.md
│   │   ├── results.md
│   │   └── paper_draft.md
│   │
│   └── project/                     # Proje dokümantasyonu
│       ├── project_plan.md
│       ├── milestones.md
│       └── changelog.md
│
├── 📖 literature/                   # LİTERATÜR VE REFERANSLAR
│   ├── papers/                      # PDF makaleler
│   │   ├── 2505.19590v1.pdf
│   │   └── ...
│   │
│   ├── bibliography/                # BibTeX dosyaları
│   │   ├── main.bib                 # Birleştirilmiş bibliyografi
│   │   ├── skin_cancer.bib
│   │   ├── deep_learning.bib
│   │   └── medical_ai.bib
│   │
│   ├── notes/                       # Literatür notları
│   │   └── literature_review.md
│   │
│   └── README.md                    # Literatür açıklaması
│
├── ⚙️ configs/                       # YAPILANDIRMA DOSYALARI
│   ├── default.yaml                 # Varsayılan ayarlar
│   ├── development.yaml             # Geliştirme ortamı
│   ├── production.yaml              # Üretim ortamı
│   └── model_configs/                # Model yapılandırmaları
│       ├── classic_model.yaml
│       └── sc_model.yaml
│
├── 🔧 scripts/                       # YARDIMCI SCRIPTLER
│   ├── setup_environment.sh         # Ortam kurulumu
│   ├── download_data.sh             # Veri indirme
│   ├── train_model.sh               # Model eğitimi
│   ├── evaluate_model.sh            # Model değerlendirme
│   └── deploy.sh                     # Deployment
│
├── 📝 logs/                          # LOG DOSYALARI (gitignore)
│   ├── app.log
│   ├── training.log
│   └── errors.log
│
├── 📤 outputs/                       # ÇIKTI DOSYALARI (gitignore)
│   ├── predictions/
│   ├── reports/
│   └── visualizations/
│
├── 📦 archive/                       # ARŞİV (ESKİ PROJELER)
│   ├── old_models/                  # Eski model versiyonları
│   ├── old_code/                    # Eski kod versiyonları
│   │   ├── opencv_knn/              # SkinCancerDiagnosisSystem...
│   │   └── transformer_signlang/    # transformer-signlang
│   │
│   └── unrelated_projects/          # İlgisiz projeler
│       ├── nexus/                   # Neo4j projesi
│       └── intuitor/                # Intuitor araştırma projesi
│
└── 🔄 .github/                       # GITHUB WORKFLOWS
    ├── workflows/
    │   ├── ci.yml                   # Continuous Integration
    │   ├── tests.yml                # Otomatik testler
    │   └── deploy.yml               # Otomatik deployment
    │
    └── ISSUE_TEMPLATE/              # Issue şablonları
        ├── bug_report.md
        └── feature_request.md
```

---

## 📋 Dosya Taşıma Haritası

### Kaynak Kod Taşıma

| Mevcut Konum | Yeni Konum |
|--------------|------------|
| `cilt-kanseri-tespit-sistemi/main_app.py` | `src/api/app.py` |
| `cilt-kanseri-tespit-sistemi/model_handler.py` | `src/core/model_handler.py` |
| `cilt-kanseri-tespit-sistemi/medical_preprocessor.py` | `src/core/preprocessor.py` |
| `cilt-kanseri-tespit-sistemi/medical_llm_services.py` | `src/llm/services.py` |
| `cilt-kanseri-tespit-sistemi/knowledge_base.py` | `src/llm/knowledge_base.py` |
| `cilt-kanseri-tespit-sistemi/utils/file_utils.py` | `src/utils/file_utils.py` |
| `cilt-kanseri-tespit-sistemi/templates/` | `src/web/templates/` |
| `cilt-kanseri-tespit-sistemi/static/` | `src/web/static/` |

### Model Dosyaları Taşıma

| Mevcut Konum | Yeni Konum |
|--------------|------------|
| `Model/Classic Models/*.pth` | `models/trained/classic/` |
| `Model/SC Models/*.pth` | `models/trained/sc/` |
| `cilt-kanseri-tespit-sistemi/models/*.pth` | `models/trained/classic/` |

### Dokümantasyon Taşıma

| Mevcut Konum | Yeni Konum |
|--------------|------------|
| `cilt-kanseri-tespit-sistemi/README.md` | `docs/user_guide/README.md` |
| `cilt-kanseri-tespit-sistemi/HIZLI_BASLANGIC.md` | `docs/user_guide/quick_start.md` |
| `cilt-kanseri-tespit-sistemi/KURULUM_VE_CALISTIRMA.md` | `docs/user_guide/installation.md` |
| `cilt-kanseri-tespit-sistemi/KULLANIM_REHBERI.md` | `docs/user_guide/usage.md` |
| `cilt-kanseri-tespit-sistemi/MIMARI_DOKUMANTASYON.md` | `docs/technical/architecture.md` |
| `cilt-kanseri-tespit-sistemi/PROJE_OZET_RAPORU.md` | `docs/research/results.md` |
| `cilt-kanseri-tespit-sistemi/IS_PLANI.md` | `docs/project/project_plan.md` |
| `cilt-kanseri-tespit-sistemi/FINAL_SUMMARY.md` | `docs/project/changelog.md` |

### Literatür Taşıma

| Mevcut Konum | Yeni Konum |
|--------------|------------|
| `ai_skin_cancer/*.bib` | `literature/bibliography/` (birleştir) |
| `Doc/Literature Studies/*.bib` | `literature/bibliography/` (birleştir) |
| `Skin Cance u Artificial Intellgence/**/*.bib` | `literature/bibliography/` (birleştir) |
| `Skin Cancer u Melanoma .bib/**/*.bib` | `literature/bibliography/` (birleştir) |
| `Doc/*.pdf` | `literature/papers/` |

### Arşivleme

| Mevcut Konum | Yeni Konum |
|--------------|------------|
| `SkinCancerDiagnosisSystemwithOpenCV-PythonKNN-main/` | `archive/old_code/opencv_knn/` |
| `transformer-signlang/` | `archive/old_code/transformer_signlang/` |
| `nexus/` | `archive/unrelated_projects/nexus/` |
| `Intuitor-main/` | `archive/unrelated_projects/intuitor/` |

---

## ✅ Avantajlar

### 1. Akademik Standartlara Uygunluk
- ✅ Net ayrılmış kaynak kod, veri, deneyler, dokümantasyon
- ✅ Reproducible research için uygun yapı
- ✅ Literatür ve referansların organize edilmesi
- ✅ Paper submission için hazır yapı

### 2. Sektör Standartlarına Uygunluk
- ✅ Modüler kod yapısı
- ✅ Test edilebilir mimari
- ✅ Deployment için hazır yapı
- ✅ CI/CD entegrasyonu için uygun
- ✅ Production-ready yapı

### 3. Bakım Kolaylığı
- ✅ Her şeyin belirli bir yeri var
- ✅ Yeni geliştiriciler için anlaşılır
- ✅ Ölçeklenebilir yapı
- ✅ Kolay navigasyon

### 4. Git Yönetimi
- ✅ Büyük dosyalar `.gitignore`'da
- ✅ Sadece gerekli dosyalar takip ediliyor
- ✅ Clean commit history
- ✅ Efficient repository size

---

## 🚀 Sonraki Adımlar

1. **Planı İncele**: Bu dokümantasyonu gözden geçir
2. **Onay Al**: Yapıyı onayla veya önerilerde bulun
3. **Migrasyon Başlat**: `PROJE_YAPISI_PLANI.md` dosyasındaki adımları takip et
4. **Test Et**: Her fazdan sonra test et
5. **Dokümante Et**: Değişiklikleri dokümante et

---

**Hazırlayan**: AI Assistant  
**Tarih**: 2025-01-28  
**Versiyon**: 1.0

