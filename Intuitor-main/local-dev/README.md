# Skin Cancer Intuitor - Local Development

Bu dizin lokal geliştirme için kullanılacak kodları içerir. Kodlar burada yazılıp test edildikten sonra Kaggle notebook'larına taşınacak.

## 📁 Dizin Yapısı

```
local-dev/
├── data/                    # Veri preprocessing scriptleri
│   ├── download_datasets.py
│   ├── preprocess.py
│   └── augmentation.py
│
├── models/                  # Model tanımlamaları
│   ├── vit_baseline.py
│   ├── ssl_dino.py
│   └── intuitor_vision.py
│
├── metrics/                 # Öz-kesinlik ve evaluation metrikleri
│   ├── self_certainty.py
│   ├── calibration.py
│   └── fairness.py
│
├── training/                # Training loop'ları
│   ├── ssl_trainer.py
│   ├── intuitor_trainer.py
│   └── finetune_trainer.py
│
├── evaluation/              # Model evaluation
│   ├── evaluate.py
│   └── visualizations.py
│
├── configs/                 # YAML config dosyaları
│   ├── ssl_config.yaml
│   ├── intuitor_config.yaml
│   └── finetune_config.yaml
│
├── scripts/                 # Run scriptleri
│   ├── run_ssl.py
│   ├── run_intuitor.py
│   └── run_eval.py
│
├── notebooks/               # Lokal test notebook'ları
│   └── 00_environment_test.ipynb
│
└── utils/                   # Yardımcı fonksiyonlar
    ├── checkpoint.py
    ├── logger.py
    └── helpers.py
```

## 🔄 Workflow

1. **Lokal Geliştirme**: Bu dizinde kodları yaz ve test et
2. **Kaggle'a Taşıma**: Çalışan kodları `../kaggle-notebooks/` dizinine adapt et
3. **Kaggle Execution**: Kaggle'da GPU ile training yap
4. **Checkpoint Management**: Checkpoint'leri Kaggle Dataset olarak kaydet

## 🚀 Kullanım

```bash
# Conda environment'ı aktif et
conda activate intuitor

# Test scripti çalıştır
cd /Users/siyaksares/Developer/GitHub/cilt-kanseri-tespiti/Intuitor-main/local-dev
python scripts/test_environment.py
```

## 📝 Notlar

- Lokal'de **MPS (Apple Silicon GPU)** kullanılabilir (test için)
- Büyük training Kaggle'da yapılacak
- Kodlar Kaggle'a taşınırken path'leri `/kaggle/input/` ve `/kaggle/working/` olarak güncellenecek

