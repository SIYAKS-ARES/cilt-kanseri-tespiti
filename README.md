# Skin Cancer Detection System (TUBITAK 2209-A)

AI-powered melanoma detection and clinical decision-support system developed under **TUBITAK 2209-A**.

> **Medical Disclaimer:** This software is a research and decision-support tool. It is **not** a medical device and cannot be used for definitive diagnosis. Every positive screening result must be evaluated by a dermatologist and confirmed histopathologically.

## Overview

- **Model Architecture:** **Ultra-Hybrid Attention Network**, an ensemble fusing **EfficientNet-B4**, **Swin Transformer**, and **ConvNeXt** through a dynamic Attention Gate mechanism to capture both local lesion textures and global context.
- **Training Strategy:** Hybrid Loss (Focal Loss + Label Smoothing) with Weighted Sampling to handle severe class imbalance in dermoscopic screening.
- **Data Pipeline:** Designed after analysing **81,722 ISIC metadata records** ([Intuitor-main/all-isic-dataset-analysis.md](./Intuitor-main/all-isic-dataset-analysis.md)) and evaluated on a **45,534-image** binary test set (Benign vs. Melanoma).
- **Web & LLM Decision Support:** Flask API and web interface (`src/api/`, `src/web/`) with optional multi-provider LLM explanations (`src/llm/`).

## Evaluation Results (45,534 Test Images)

Documented test results ([docs/research/results.md](./docs/research/results.md); test set size also referenced in [src/core/preprocessor.py](./src/core/preprocessor.py)):

| Metric | Value | Notes |
|---|---|---|
| **AUC** | **0.9233** | Discrimination across thresholds |
| **Recall (Sensitivity)** | **85.95%** | Recall-first operating point for melanoma screening |
| **Accuracy** | **82.31%** | Overall test accuracy |
| **Specificity** | **81.61%** | Benign classification rate |
| **Precision** | **47.51%** | Reflects class imbalance and recall-first threshold |
| **F1-Score** | **61.19%** | Harmonic mean of precision and recall |

**Reproducibility note:** Raw per-image prediction files and trained model weights are not tracked in this repository. The metrics above are documented results from [docs/research/results.md](./docs/research/results.md).

## Repository Structure

```text
cilt-kanseri-tespiti/
├── src/                         # Main Flask application, preprocessing, model handler, LLM services
│   ├── core/                    # model_handler.py, preprocessor.py
│   ├── api/                     # Flask app, routes, middleware
│   ├── llm/                     # LLM services, prompts, knowledge base
│   └── web/                     # Templates and static assets
├── configs/                     # Default, development, and model YAML configs
├── experiments/                 # Training and analysis notebooks
├── docs/                        # Project documentation (Turkish) and results summary
├── literature/                  # Reference papers and BibTeX bibliography
├── tests/                       # Unit and integration tests
├── cilt-kanseri-tespit-sistemi/ # Legacy implementation superseded by src/
├── Intuitor-main/               # Reference RL research code and ISIC metadata analysis
├── requirements.txt
└── LICENSE                      # MIT License
```

*Note:* The citation network analysis project (`nexus`) referenced in earlier internal notes is maintained separately and is not hosted in this repository.

## Quick Start

```bash
git clone https://github.com/SIYAKS-ARES/cilt-kanseri-tespiti.git
cd cilt-kanseri-tespiti
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # if using optional LLM explanation providers
python -m src.api.app
```

Open `http://localhost:5005` in your browser. See [docs/README.md](./docs/README.md) for detailed Turkish guides and API documentation.

## License

Licensed under the [MIT License](./LICENSE). External datasets (ISIC) and pretrained weights remain subject to their respective licenses.
