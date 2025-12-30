# 🏗️ Cilt Kanseri Tespit Sistemi - Proje Yapısı Yeniden Organizasyon Planı

## 📋 Mevcut Durum Analizi

### 🔴 Tespit Edilen Sorunlar

1. **Dağınık Model Dosyaları**
   - `Model/Classic Models/` - 10 model dosyası
   - `Model/SC Models/` - 5 model dosyası
   - `cilt-kanseri-tespit-sistemi/models/` - 1 model dosyası
   - `Intuitor-main/models/` - Model dosyaları
   - `Intuitor-main/kaggle-notebooks/outputs/` - Eğitim çıktıları

2. **Dağınık Dokümantasyon**
   - `Doc/` - TÜBİTAK dokümanları + literatür
   - `cilt-kanseri-tespit-sistemi/` - Sistem dokümantasyonu (6 MD dosyası)
   - `Intuitor-main/` - Intuitor dokümantasyonu
   - `README.md` - Kök dizin README (çok kısa)

3. **Dağınık Notebook'lar**
   - `notebooks/` - 7 notebook
   - `notebook0f4ae31d21.ipynb` - Kök dizinde tek notebook
   - `Intuitor-main/kaggle-notebooks/` - Kaggle notebook'ları

4. **Dağınık Test Dosyaları**
   - `test/` - Test dosyaları
   - `cilt-kanseri-tespit-sistemi/test/` - Sistem testleri
   - `fuller_test.py` - Kök dizinde test dosyası

5. **Eski/İlgisiz Projeler**
   - `SkinCancerDiagnosisSystemwithOpenCV-PythonKNN-main/` - Eski OpenCV projesi
   - `transformer-signlang/` - İşaret dili projesi (ilgisiz)
   - `nexus/` - Neo4j projesi (ilgisiz)
   - `Intuitor-main/` - Intuitor araştırma projesi (ilgisiz)

6. **Dağınık Literatür Dosyaları**
   - `ai_skin_cancer/` - 6 .bib dosyası
   - `Doc/Literature Studies/` - 22 .bib dosyası
   - `Skin Cance u Artificial Intellgence/` - 7 .bib dosyası
   - `Skin Cancer u Melanoma .bib/` - 22 .bib dosyası
   - `wos/` - Web of Science verileri

7. **Dağınık Veri Dosyaları**
   - `uploads/` - Kök dizinde uploads
   - `cilt-kanseri-tespit-sistemi/uploads/` - Sistem uploads
   - `Intuitor-main/all-isic-data/` - ISIC veri dosyaları

---

## 🎯 Hedef: Akademik ve Sektör Standartlarına Uygun Yapı

### 📚 Referans Standartlar

1. **Akademik ML Projeleri** (Nature, ICML, NeurIPS standartları)
2. **Sektör Standartları** (Google Research, Microsoft Research yapıları)
3. **Python Proje Standartları** (Cookiecutter Data Science, PyScaffold)

---

## 🌳 Önerilen Yeni Klasör Yapısı

```
cilt-kanseri-tespiti/
│
├── README.md                          # Ana proje açıklaması
├── LICENSE                            # Lisans dosyası
├── .gitignore                         # Git ignore kuralları
├── requirements.txt                   # Python bağımlılıkları
├── setup.py                           # Paket kurulum scripti
├── pyproject.toml                     # Modern Python proje yapılandırması
│
├── src/                               # 📦 ANA KAYNAK KOD
│   ├── __init__.py
│   │
│   ├── core/                          # Çekirdek modüller
│   │   ├── __init__.py
│   │   ├── model_handler.py           # Model yükleme ve inference
│   │   ├── preprocessor.py            # Görüntü ön işleme
│   │   └── config.py                  # Yapılandırma yönetimi
│   │
│   ├── api/                           # Flask API katmanı
│   │   ├── __init__.py
│   │   ├── app.py                     # Ana Flask uygulaması
│   │   ├── routes/                    # API endpoint'leri
│   │   │   ├── __init__.py
│   │   │   ├── upload.py             # Görüntü yükleme endpoint'i
│   │   │   ├── analyze.py             # Analiz endpoint'i
│   │   │   └── health.py              # Health check endpoint'i
│   │   └── middleware/                # Middleware'ler
│   │       ├── __init__.py
│   │       ├── auth.py                # Kimlik doğrulama
│   │       └── rate_limit.py          # Rate limiting
│   │
│   ├── llm/                           # LLM entegrasyonu
│   │   ├── __init__.py
│   │   ├── services.py                # Multi-provider LLM servisleri
│   │   ├── prompts.py                 # Prompt şablonları
│   │   └── knowledge_base.py         # RAG bilgi tabanı
│   │
│   ├── utils/                         # Yardımcı fonksiyonlar
│   │   ├── __init__.py
│   │   ├── file_utils.py              # Dosya işlemleri
│   │   ├── image_utils.py             # Görüntü işleme yardımcıları
│   │   └── validators.py              # Validasyon fonksiyonları
│   │
│   └── web/                           # Web arayüzü
│       ├── static/                    # Statik dosyalar
│       │   ├── css/
│       │   │   └── style.css
│       │   ├── js/
│       │   │   └── main.js
│       │   └── images/
│       └── templates/                 # HTML şablonları
│           ├── base.html
│           ├── index.html
│           ├── analyze.html
│           └── about.html
│
├── data/                              # 📊 VERİ DOSYALARI
│   ├── raw/                           # Ham veri (gitignore)
│   │   ├── isic/                      # ISIC dataset
│   │   └── test_images/               # Test görüntüleri
│   ├── processed/                     # İşlenmiş veri (gitignore)
│   ├── external/                      # Harici veri kaynakları
│   └── README.md                      # Veri açıklaması
│
├── models/                            # 🤖 MODEL DOSYALARI (gitignore)
│   ├── trained/                       # Eğitilmiş modeller
│   │   ├── classic/                   # Classic model varyantları
│   │   │   ├── best_model_fold_1.pth
│   │   │   ├── best_model_fold_2.pth
│   │   │   └── ...
│   │   └── sc/                        # Self-Certainty model varyantları
│   │       ├── v4_attention_model_fold_1.pth
│   │       └── ...
│   ├── checkpoints/                   # Eğitim checkpoint'leri
│   └── README.md                      # Model açıklaması ve performans
│
├── experiments/                       # 🔬 DENEYLER VE NOTEBOOK'LAR
│   ├── notebooks/                     # Jupyter notebook'lar
│   │   ├── 01_data_exploration.ipynb
│   │   ├── 02_model_training.ipynb
│   │   ├── 03_model_evaluation.ipynb
│   │   └── 04_ablation_studies.ipynb
│   │
│   ├── scripts/                       # Deney scriptleri
│   │   ├── train_model.py
│   │   ├── evaluate_model.py
│   │   └── hyperparameter_search.py
│   │
│   └── results/                       # Deney sonuçları (gitignore)
│       ├── training_logs/
│       ├── evaluation_metrics/
│       └── visualizations/
│
├── tests/                             # 🧪 TEST DOSYALARI
│   ├── __init__.py
│   ├── unit/                          # Unit testler
│   │   ├── test_model_handler.py
│   │   ├── test_preprocessor.py
│   │   ├── test_llm_services.py
│   │   └── test_file_utils.py
│   │
│   ├── integration/                   # Integration testler
│   │   ├── test_api_endpoints.py
│   │   └── test_full_pipeline.py
│   │
│   ├── fixtures/                      # Test verileri
│   │   └── sample_images/
│   │
│   └── conftest.py                    # Pytest konfigürasyonu
│
├── docs/                              # 📚 DOKÜMANTASYON
│   ├── README.md                      # Dokümantasyon indeksi
│   │
│   ├── user_guide/                    # Kullanıcı kılavuzu
│   │   ├── installation.md
│   │   ├── quick_start.md
│   │   ├── usage.md
│   │   └── troubleshooting.md
│   │
│   ├── technical/                     # Teknik dokümantasyon
│   │   ├── architecture.md
│   │   ├── api_reference.md
│   │   ├── model_details.md
│   │   └── deployment.md
│   │
│   ├── research/                      # Araştırma dokümantasyonu
│   │   ├── methodology.md
│   │   ├── experiments.md
│   │   ├── results.md
│   │   └── paper_draft.md
│   │
│   └── project/                       # Proje dokümantasyonu
│       ├── project_plan.md
│       ├── milestones.md
│       └── changelog.md
│
├── literature/                        # 📖 LİTERATÜR VE REFERANSLAR
│   ├── papers/                        # PDF makaleler
│   │   ├── 2505.19590v1.pdf
│   │   └── ...
│   │
│   ├── bibliography/                  # BibTeX dosyaları
│   │   ├── main.bib                   # Birleştirilmiş bibliyografi
│   │   ├── skin_cancer.bib
│   │   ├── deep_learning.bib
│   │   └── medical_ai.bib
│   │
│   ├── notes/                         # Literatür notları
│   │   └── literature_review.md
│   │
│   └── README.md                      # Literatür açıklaması
│
├── configs/                           # ⚙️ YAPILANDIRMA DOSYALARI
│   ├── default.yaml                   # Varsayılan ayarlar
│   ├── development.yaml               # Geliştirme ortamı
│   ├── production.yaml                # Üretim ortamı
│   └── model_configs/                 # Model yapılandırmaları
│       ├── classic_model.yaml
│       └── sc_model.yaml
│
├── scripts/                            # 🔧 YARDIMCI SCRIPTLER
│   ├── setup_environment.sh           # Ortam kurulumu
│   ├── download_data.sh              # Veri indirme
│   ├── train_model.sh                 # Model eğitimi
│   ├── evaluate_model.sh              # Model değerlendirme
│   └── deploy.sh                      # Deployment scripti
│
├── logs/                              # 📝 LOG DOSYALARI (gitignore)
│   ├── app.log
│   ├── training.log
│   └── errors.log
│
├── outputs/                           # 📤 ÇIKTI DOSYALARI (gitignore)
│   ├── predictions/
│   ├── reports/
│   └── visualizations/
│
├── archive/                           # 📦 ARŞİV (ESKİ PROJELER)
│   ├── old_models/                    # Eski model versiyonları
│   ├── old_code/                      # Eski kod versiyonları
│   │   ├── opencv_knn/                # SkinCancerDiagnosisSystem...
│   │   └── transformer_signlang/       # transformer-signlang
│   │
│   └── unrelated_projects/            # İlgisiz projeler
│       ├── nexus/                     # Neo4j projesi
│       └── intuitor/                  # Intuitor araştırma projesi
│
└── .github/                           # 🔄 GITHUB WORKFLOWS
    ├── workflows/
    │   ├── ci.yml                     # Continuous Integration
    │   ├── tests.yml                  # Otomatik testler
    │   └── deploy.yml                 # Otomatik deployment
    │
    └── ISSUE_TEMPLATE/                # Issue şablonları
        ├── bug_report.md
        └── feature_request.md
```

---

## 📋 Migrasyon Planı

### Faz 1: Temel Yapı Oluşturma (1-2 saat)

1. ✅ Yeni klasör yapısını oluştur
2. ✅ `src/` klasörünü oluştur ve modülleri taşı
3. ✅ `docs/` klasörünü oluştur ve dokümantasyonu organize et
4. ✅ `tests/` klasörünü oluştur ve test dosyalarını taşı
5. ✅ `configs/` klasörünü oluştur

### Faz 2: Dosya Taşıma (2-3 saat)

#### 2.1. Kaynak Kod Taşıma
- `cilt-kanseri-tespit-sistemi/main_app.py` → `src/api/app.py`
- `cilt-kanseri-tespit-sistemi/model_handler.py` → `src/core/model_handler.py`
- `cilt-kanseri-tespit-sistemi/medical_preprocessor.py` → `src/core/preprocessor.py`
- `cilt-kanseri-tespit-sistemi/medical_llm_services.py` → `src/llm/services.py`
- `cilt-kanseri-tespit-sistemi/knowledge_base.py` → `src/llm/knowledge_base.py`
- `cilt-kanseri-tespit-sistemi/utils/file_utils.py` → `src/utils/file_utils.py`
- `cilt-kanseri-tespit-sistemi/templates/` → `src/web/templates/`
- `cilt-kanseri-tespit-sistemi/static/` → `src/web/static/`

#### 2.2. Model Dosyaları Taşıma
- `Model/Classic Models/*.pth` → `models/trained/classic/`
- `Model/SC Models/*.pth` → `models/trained/sc/`
- `cilt-kanseri-tespit-sistemi/models/*.pth` → `models/trained/classic/`
- `Intuitor-main/models/*.pth` → `models/trained/sc/` (eğer ilgiliyse)

#### 2.3. Dokümantasyon Taşıma
- `cilt-kanseri-tespit-sistemi/README.md` → `docs/user_guide/README.md`
- `cilt-kanseri-tespit-sistemi/HIZLI_BASLANGIC.md` → `docs/user_guide/quick_start.md`
- `cilt-kanseri-tespit-sistemi/KURULUM_VE_CALISTIRMA.md` → `docs/user_guide/installation.md`
- `cilt-kanseri-tespit-sistemi/KULLANIM_REHBERI.md` → `docs/user_guide/usage.md`
- `cilt-kanseri-tespit-sistemi/MIMARI_DOKUMANTASYON.md` → `docs/technical/architecture.md`
- `cilt-kanseri-tespit-sistemi/PROJE_OZET_RAPORU.md` → `docs/research/results.md`
- `cilt-kanseri-tespit-sistemi/IS_PLANI.md` → `docs/project/project_plan.md`
- `cilt-kanseri-tespit-sistemi/FINAL_SUMMARY.md` → `docs/project/changelog.md`

#### 2.4. Notebook'lar Taşıma
- `notebooks/*.ipynb` → `experiments/notebooks/`
- `notebook0f4ae31d21.ipynb` → `experiments/notebooks/00_legacy.ipynb`
- `Intuitor-main/kaggle-notebooks/*.ipynb` → `experiments/notebooks/kaggle/` (eğer ilgiliyse)

#### 2.5. Test Dosyaları Taşıma
- `cilt-kanseri-tespit-sistemi/test_system.py` → `tests/integration/test_system.py`
- `fuller_test.py` → `tests/integration/test_full_pipeline.py`
- `test/` içeriği → `tests/fixtures/` veya `tests/integration/`

#### 2.6. Literatür Taşıma
- `ai_skin_cancer/*.bib` → `literature/bibliography/` (birleştir)
- `Doc/Literature Studies/*.bib` → `literature/bibliography/` (birleştir)
- `Skin Cance u Artificial Intellgence/**/*.bib` → `literature/bibliography/` (birleştir)
- `Skin Cancer u Melanoma .bib/**/*.bib` → `literature/bibliography/` (birleştir)
- `Doc/*.pdf` → `literature/papers/`
- `Doc/2505.19590v1.pdf` → `literature/papers/`

#### 2.7. Arşivleme
- `SkinCancerDiagnosisSystemwithOpenCV-PythonKNN-main/` → `archive/old_code/opencv_knn/`
- `transformer-signlang/` → `archive/old_code/transformer_signlang/`
- `nexus/` → `archive/unrelated_projects/nexus/`
- `Intuitor-main/` → `archive/unrelated_projects/intuitor/`

### Faz 3: Yapılandırma ve Bağımlılıklar (1 saat)

1. ✅ `requirements.txt` güncelle (tüm bağımlılıkları birleştir)
2. ✅ `setup.py` oluştur
3. ✅ `pyproject.toml` oluştur
4. ✅ `configs/default.yaml` oluştur
5. ✅ `.gitignore` güncelle (yeni yapıya göre)

### Faz 4: Dokümantasyon Güncelleme (1-2 saat)

1. ✅ Ana `README.md` oluştur (kapsamlı)
2. ✅ `docs/README.md` oluştur (dokümantasyon indeksi)
3. ✅ Her klasör için `README.md` oluştur
4. ✅ API referans dokümantasyonu oluştur
5. ✅ Model dokümantasyonu oluştur

### Faz 5: Test ve Doğrulama (1 saat)

1. ✅ Tüm import path'lerini güncelle
2. ✅ Testleri çalıştır
3. ✅ Uygulamayı başlat ve test et
4. ✅ Broken link'leri düzelt

---

## 🔧 Teknik Detaylar

### Import Path Güncellemeleri

**Önceki:**
```python
from model_handler import MelanomaClassifier
from medical_llm_services import get_medical_explanation
```

**Sonraki:**
```python
from src.core.model_handler import MelanomaClassifier
from src.llm.services import get_medical_explanation
```

### Yapılandırma Yönetimi

**configs/default.yaml:**
```yaml
model:
  path: models/trained/classic/best_model_fold_1.pth
  device: auto
  confidence_threshold: 0.5

api:
  host: 0.0.0.0
  port: 5005
  debug: false

llm:
  default_provider: gemini
  providers:
    openai:
      api_key: ${OPENAI_API_KEY}
    anthropic:
      api_key: ${ANTHROPIC_API_KEY}
    gemini:
      api_key: ${GEMINI_API_KEY}
```

### Setup.py Örneği

```python
from setuptools import setup, find_packages

setup(
    name="cilt-kanseri-tespiti",
    version="1.0.0",
    description="Yapay Zeka Destekli Cilt Kanseri Tespit Sistemi",
    author="Sıya Aksareş",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "flask>=3.0.0",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        # ... diğer bağımlılıklar
    ],
    python_requires=">=3.9",
)
```

---

## ✅ Avantajlar

### 1. **Akademik Standartlara Uygunluk**
- ✅ Net ayrılmış kaynak kod, veri, deneyler, dokümantasyon
- ✅ Reproducible research için uygun yapı
- ✅ Literatür ve referansların organize edilmesi

### 2. **Sektör Standartlarına Uygunluk**
- ✅ Modüler kod yapısı
- ✅ Test edilebilir mimari
- ✅ Deployment için hazır yapı
- ✅ CI/CD entegrasyonu için uygun

### 3. **Bakım Kolaylığı**
- ✅ Her şeyin belirli bir yeri var
- ✅ Yeni geliştiriciler için anlaşılır
- ✅ Ölçeklenebilir yapı

### 4. **Git Yönetimi**
- ✅ Büyük dosyalar `.gitignore`'da
- ✅ Sadece gerekli dosyalar takip ediliyor
- ✅ Clean commit history

---

## 📊 Migrasyon Checklist

### Ön Hazırlık
- [ ] Git repository'yi yedekle
- [ ] Mevcut çalışan sistemi test et
- [ ] Tüm dosyaların listesini çıkar

### Faz 1: Temel Yapı
- [ ] Yeni klasör yapısını oluştur
- [ ] `__init__.py` dosyalarını ekle
- [ ] `.gitignore` güncelle

### Faz 2: Dosya Taşıma
- [ ] Kaynak kodları taşı
- [ ] Model dosyalarını taşı
- [ ] Dokümantasyonu taşı
- [ ] Notebook'ları taşı
- [ ] Test dosyalarını taşı
- [ ] Literatürü taşı
- [ ] Eski projeleri arşivle

### Faz 3: Yapılandırma
- [ ] `requirements.txt` güncelle
- [ ] `setup.py` oluştur
- [ ] `pyproject.toml` oluştur
- [ ] Config dosyalarını oluştur

### Faz 4: Kod Güncellemeleri
- [ ] Import path'lerini güncelle
- [ ] Config dosyalarını kullan
- [ ] Relative import'ları düzelt

### Faz 5: Dokümantasyon
- [ ] Ana README oluştur
- [ ] Klasör README'leri oluştur
- [ ] API dokümantasyonu oluştur

### Faz 6: Test ve Doğrulama
- [ ] Unit testleri çalıştır
- [ ] Integration testleri çalıştır
- [ ] Uygulamayı başlat ve test et
- [ ] Broken link'leri düzelt

### Faz 7: Temizlik
- [ ] Eski dosyaları sil (git history'de kalır)
- [ ] Git commit yap
- [ ] Yeni yapıyı dokümante et

---

## 🚀 Hızlı Başlangıç (Yeni Yapıda)

```bash
# 1. Projeyi klonla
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

# 4. Yapılandırmayı ayarla
cp configs/default.yaml configs/local.yaml
# configs/local.yaml dosyasını düzenle

# 5. Model dosyasını kontrol et
ls models/trained/classic/

# 6. Uygulamayı başlat
python -m src.api.app
# veya
flask --app src.api.app run
```

---

## 📝 Notlar

1. **Git History**: Eski dosyalar git history'de kalacak, sadece yeni konumlarına taşınacak
2. **Backward Compatibility**: Eski import'lar için bir süre alias'lar tutulabilir
3. **Incremental Migration**: Tüm dosyaları bir anda taşımak yerine faz faz ilerlenebilir
4. **Documentation**: Her adım dokümante edilmeli

---

## 🎯 Sonuç

Bu yapı ile proje:
- ✅ Akademik standartlara uygun hale gelir
- ✅ Sektör standartlarına uygun hale gelir
- ✅ Bakımı kolay hale gelir
- ✅ Ölçeklenebilir hale gelir
- ✅ Yeni geliştiriciler için anlaşılır hale gelir

**Tahmini Süre**: 6-8 saat (dikkatli ve test ederek)

**Önerilen Yaklaşım**: Incremental migration (faz faz ilerleme)

