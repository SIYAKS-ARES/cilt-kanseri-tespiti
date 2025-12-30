# Cilt Kanseri Tespiti için Intuitor Tabanlı Kendi Kendine Öğrenen Sistem - Detaylı İş ve İlerleme Planı

> **İçsel Ödüllerden Klinik Anlayışa: Intuitor Paradigmasını Cilt Kanseri Tespitine Uyarlama**

---

## 📋 İçindekiler

- [1. Proje Özeti ve Vizyon](#1-proje-özeti-ve-vizyon)
- [2. Teorik Temel](#2-teorik-temel)
- [3. Mevcut Durum Analizi](#3-mevcut-durum-analizi)
- [4. Üç Aşamalı Ana Strateji](#4-üç-aşamalı-ana-strateji)
- [5. Aşama I: SSL ile Temel Oluşturma](#5-aşama-i-ssl-ile-temel-oluşturma)
- [6. Aşama II: Intuitor Döngüsü](#6-aşama-ii-intuitor-döngüsü)
- [7. Aşama III: İnce Ayar ve Kalibrasyon](#7-aşama-iii-i̇nce-ayar-ve-kalibrasyon)
- [8. Teknik Gereksinimler](#8-teknik-gereksinimler)
- [9. Veri Stratejisi](#9-veri-stratejisi)
- [10. Zaman Çizelgesi](#10-zaman-çizelgesi)
- [11. Risk Analizi ve Azaltma Stratejileri](#11-risk-analizi-ve-azaltma-stratejileri)
- [12. Başarı Metrikleri ve Değerlendirme](#12-başarı-metrikleri-ve-değerlendirme)
- [13. Klinik Entegrasyon ve Doğrulama](#13-klinik-entegrasyon-ve-doğrulama)
- [14. Kaynaklar ve Referanslar](#14-kaynaklar-ve-referanslar)

---

## 1. Proje Özeti ve Vizyon

### 1.1. Proje Amacı

Bu proje, **Intuitor** paradigmasının (Reinforcement Learning from Internal Feedback - RLIF) tıbbi görüntü sınıflandırmasına, özellikle cilt kanseri tespitine adaptasyonunu gerçekleştirecektir. Temel amaç:

-**Veri Verimliliği**: Minimal etiketlenmiş veriyle yüksek performanslı model oluşturma

-**Kendi Kendine Öğrenme**: Modelin kendi güven skorlarıyla sürekli iyileşmesi

-**Klinik Güvenilirlik**: Belirsizlik ölçümü entegreli, yorumlanabilir bir sistem

-**Uzun Kuyruk Problemi**: Nadir melanoma vakalarında yüksek performans

### 1.2. Temel Hipotez

> "Modelin içsel güvenini (self-certainty) bir eğitim sinyali olarak kullanarak, sadece yüksek doğrulukta değil, aynı zamanda daha veri-verimli, sınıf dengesizliğine karşı daha dayanıklı ve doğası gereği daha yorumlanabilir bir cilt kanseri tespit modeli oluşturulabilir."

### 1.3. Temel Yenilikler

1.**İlk Kez**: RLIF paradigmasının tıbbi görüntülemeye uyarlanması

2.**Öz-Kesinlik Metriği**: Görsel modeller için yeni bir güven ölçütü tanımı

3.**Dinamik Öğrenme**: Kuyruk sınıflarına otomatik odaklanma

4.**Entegre UQ**: Pasif belirsizlik ölçümünden aktif öğrenme mekanizmasına

### 1.4. Beklenen Çıktılar

-**Bilimsel**: Uluslararası konferans/dergi makalesi

-**Teknik**: Açık kaynak, üretilebilir model ve kod

-**Klinik**: Klinik validasyon raporu

-**Sosyal**: Erken cilt kanseri tespitine katkı

---

## 2. Teorik Temel

### 2.1. Intuitor Paradigması

**Intuitor**, LLM'leri harici ödül olmadan, yalnızca **öz-kesinlik** (self-certainty) adlı içsel bir sinyalle eğiten çığır açıcı bir yöntemdir.

#### 2.1.1. Temel Kavramlar

-**RLIF (Reinforcement Learning from Internal Feedback)**: Modelin kendi içsel sinyallerinden öğrenmesi

-**Öz-Kesinlik**: Modelin çıktı dağılımının düzgün dağılıma KL ıraksaması

-**GRPO (Group Relative Policy Optimization)**: Görece ödüllerle politika optimizasyonu

#### 2.1.2. LLM'den Vizyona Geçiş

| Aspect | LLM (Orijinal) | Vision (Bizim Adaptasyon) |

|--------|----------------|---------------------------|

| **Çıktı Uzayı** | Sıralı token dizileri | Sınıf olasılık dağılımları |

| **Öz-Kesinlik** | Token-wise KL divergence | Softmax çıktısının entropisi / MC-Dropout varyansı |

| **Öğrenme Süreci** | Üretken yörünge | İleri geçiş = akıl yürütme süreci |

| **Ödül Sinyali** | Göreceli token güveni | Göreceli tahmin güveni |

### 2.2. Tıbbi Görüntülemede Mevcut Sorunlar

1.**Veri Kıtlığı**: Uzman etiketli veri çok az ve pahalı

2.**Uzun Kuyruk**: Nadir melanoma vakaları yetersiz temsil ediliyor

3.**Güven Açığı**: Modeller ne zaman hata yaptığını bilmiyor

4.**Kara Kutu**: Klinik kullanım için yeterli açıklama yok

### 2.3. Intuitor'un Avantajları

- ✅ **Etiketlenmemiş Veri**: Büyük miktarda etiketlenmemiş ISIC verisini kullanabilir
- ✅ **Dinamik Odaklanma**: Belirsiz örneklere (kuyruk sınıflar) doğal odaklanma
- ✅ **İçsel UQ**: Belirsizlik ölçümü öğrenme sürecinin parçası
- ✅ **Ölçeklenebilir**: Yeni veri geldiğinde sürekli öğrenebilir

---

## 3. Mevcut Durum Analizi

### 3.1. Mevcut Sistem (Baseline)

**Lokasyon**: `/cilt-kanseri-tespit-sistemi/`

#### 3.1.1. Teknik Özellikler

```

Model: PyTorch CNN (best_model.pth)

Mimari: [Detay bilinmiyor - inceleme gerekli]

Eğitim: Denetimli öğrenme (supervised)

Veri: ISIC 2024 Dataset (etiketli)

```

#### 3.1.2. Performans Metrikleri

| Metrik | Değer | Yorum |

|--------|-------|-------|

| Accuracy | 82.31% | İyi genel performans |

| Precision | 47.51% | ⚠️ **Yüksek false positive** |

| Recall | 85.95% | ✅ Melanoma yakalama iyi |

| F1-Score | 61.19% | Dengelenmemiş |

| AUC | 0.9233 | ✅ Mükemmel ayrım gücü |

#### 3.1.3. Confusion Matrix Analizi

```

Gerçek Benign → Tahmin Melanoma: 7,016 (False Positive)

Gerçek Melanoma → Tahmin Benign: 1,038 (False Negative - kritik!)

```

**Çıkarım**: Model melanoma'yı yakalama konusunda iyi ama aşırı duyarlı (over-sensitive).

### 3.2. İyileştirme Fırsatları

1.**Threshold Optimizasyonu**: Precision/Recall dengesini iyileştir

2.**Sınıf Dengesizliği**: Uzun kuyruk problemini çöz

3.**Belirsizlik Ölçümü**: Modelin ne zaman emin olmadığını öğren

4.**Veri Verimliliği**: Etiketlenmemiş veriyi değerlendir

### 3.3. Intuitor ile Beklenen İyileştirmeler

| Aspect | Mevcut | Intuitor ile Beklenen |

|--------|--------|----------------------|

| **Etiketli Veri** | ~45K etiketli | ~5K etiketli + 100K+ etiketlenmemiş |

| **Recall** | 85.95% | **>90%** (kuyruk odaklı öğrenme) |

| **Precision** | 47.51% | **>65%** (güven bazlı filtreleme) |

| **F1-Score** | 61.19% | **>75%** |

| **Belirsizlik** | ❌ Yok | ✅ Entegre UQ |

| **Açıklanabilirlik** | ⚠️ Kısıtlı | ✅ Güven skorları + Grad-CAM |

---

## 4. Üç Aşamalı Ana Strateji

Bu proje, araştırma belgesindeki (Bölüm 3.2) çok aşamalı çerçeveyi takip edecektir:

```

┌─────────────────────────────────────────────────────────────┐

│                        AŞAMA I                               │

│           Kendi Kendine Denetimli Ön Eğitim (SSL)            │

│                                                              │

│  Amaç: Etiketlenmemiş veriden güçlü özellikler öğren        │

│  Veri: 100K+ etiketlenmemiş ISIC görüntüsü                  │

│  Metod: DINO (Vision Transformer)                           │

│  Çıktı: Güçlü omurga modeli (backbone)                      │

└─────────────────────────────────────────────────────────────┘

                            ↓

┌─────────────────────────────────────────────────────────────┐

│                        AŞAMA II                              │

│        Güven Tabanlı Kendi Kendine Eğitim Döngüsü           │

│                   (Intuitor Loop)                            │

│                                                              │

│  Amaç: Modelin kendi güveniyle iyileşmesi                   │

│  Veri: Aynı 100K+ etiketlenmemiş veri                       │

│  Metod: Öz-kesinlik skorlarıyla ağırlıklı eğitim            │

│  Çıktı: Kuyruk sınıflarda güçlenmiş model                   │

└─────────────────────────────────────────────────────────────┘

                            ↓

┌─────────────────────────────────────────────────────────────┐

│                        AŞAMA III                             │

│            Denetimli İnce Ayar ve Kalibrasyon                │

│                                                              │

│  Amaç: Klinik etiketlere hizalama ve kalibrasyon            │

│  Veri: ~5K yüksek kaliteli etiketli veri                    │

│  Metod: LP-FT (Linear Probe then Fine-Tune)                 │

│  Çıktı: Klinik kullanıma hazır model                        │

└─────────────────────────────────────────────────────────────┘

```

---

## 5. Aşama I: SSL ile Temel Oluşturma

### 5.1. Genel Bakış

**Süre**: 3-4 hafta

**Ana Görev**: Büyük etiketlenmemiş veri setinden zengin görsel özellikler öğrenme

**Başarı Kriteri**: Doğrusal sonda ile >75% doğruluk

### 5.2. Detaylı Alt Görevler

#### 5.2.1. Veri Toplama ve Hazırlama (1 hafta)

**Görev 1.1: Veri Setlerini Toplama**

```bash

# Hedef veri setleri:

# 1. ISIC Archive (https://www.isic-archive.com/)

#    - 2016-2024 tüm yıllar

#    - Etiketli + Etiketlenmemiş

#    - Hedef: ~150,000 görüntü


# 2. HAM10000 (backup)

#    - 10,015 dermoskopik görüntü


# 3. Fitzpatrick17k (adalet için)

#    - Farklı cilt tonları

```

**Adımlar**:

```python

# 1. ISIC API ile veri indirme

# scripts/download_isic_data.py


import requests

from tqdm import tqdm


defdownload_isic_archive():

"""

    ISIC arşivinden etiketli ve etiketlenmemiş veriyi indir

    """

# API endpoints

ISIC_API="https://api.isic-archive.com/api/v2"


# Kategoriler

    categories = {

'labeled': '/images?limit=50000&hasLabels=true',

'unlabeled': '/images?limit=150000',  # Tüm veri

    }


# İndirme mantığı

pass


# 2. Veri organizasyonu

# data/

#   raw/

#     labeled/

#       benign/

#       melanoma/

#     unlabeled/

#   processed/

#     train_ssl/  # Tüm etiketlenmemiş

#     val_ssl/

#     train_supervised/  # Az miktarda etiketli

#     val_supervised/

#     test/

```

**Çıktılar**:

- [ ] `data/raw/` klasörü dolu
- [ ] Veri istatistikleri raporu (`data_stats.json`)
- [ ] Sınıf dağılımı analizi

**Görev 1.2: Veri Kalite Kontrolü**

```python

# scripts/data_quality_check.py


defquality_checks():

"""

    - Bozuk dosya kontrolü

    - Boyut normalizasyonu

    - Metadata eksiği kontrolü

    - Duplicate tespit

    """


    issues = {

'corrupt_images': [],

'too_small': [],  # < 224x224

'duplicates': [],

    }


# Kontroller...


return issues

```

**Çıktılar**:

- [ ] Kalite raporu (`data/quality_report.md`)
- [ ] Temizlenmiş veri seti

**Görev 1.3: SSL Veri Artırma Pipeline'ı**

```python

# src/data/ssl_augmentation.py


import albumentations as A

from albumentations.pytorch import ToTensorV2


classDINOAugmentation:

"""

    DINO için multi-crop augmentation stratejisi


    Referans: Bölüm 4.1 - DINO artırmaları

    - Multi-crop (2 global + 8 local)

    - Renk titremesi (color jitter)

    - Gauss bulanıklığı

    - Solarization

    - Random flip/rotate

    """


def__init__(self):

# Global crops (224x224)

self.global_transform = A.Compose([

            A.RandomResizedCrop(224, 224, scale=(0.4, 1.0)),

            A.ColorJitter(brightness=0.4, contrast=0.4, 

saturation=0.2, hue=0.1, p=0.8),

            A.GaussianBlur(blur_limit=(3, 7), p=0.5),

            A.Solarize(threshold=128, p=0.2),

            A.HorizontalFlip(p=0.5),

            A.Normalize(mean=[0.485, 0.456, 0.406], 

std=[0.229, 0.224, 0.225]),

            ToTensorV2(),

        ])


# Local crops (96x96)

self.local_transform = A.Compose([

            A.RandomResizedCrop(96, 96, scale=(0.05, 0.4)),

# ... (same augmentations)

        ])


def__call__(self, image):

# 2 global + 8 local crops

        crops = []

        crops.append(self.global_transform(image=image)['image'])

        crops.append(self.global_transform(image=image)['image'])


for _ inrange(8):

            crops.append(self.local_transform(image=image)['image'])


return crops

```

**Kritik Not**: Tıbbi görüntülerde artırma dikkatle seçilmeli:

- ✅ **Güvenli**: Flip, rotate, color jitter (az miktarda)
- ⚠️ **Dikkatli**: Crop (lezyonu kesmeyin), blur
- ❌ **Tehlikeli**: Elastic deformation (tanısal özellikleri bozar)

**Çıktılar**:

- [ ] Augmentation pipeline (`src/data/ssl_augmentation.py`)
- [ ] Augmentation testi (`notebooks/test_augmentations.ipynb`)

#### 5.2.2. Model Mimarisi Seçimi (2 gün)

**Görev 1.4: Vision Transformer (ViT) Konfigürasyonu**

```python

# src/models/vit_backbone.py


import timm

import torch.nn as nn


classViTBackbone(nn.Module):

"""

    Vision Transformer omurgası


    Seçenekler:

    1. ViT-Base/16 (86M params) - Ana seçenek

    2. ViT-Small/16 (22M params) - Kaynak kısıtlıysa

    3. ViT-Base/8 (86M params) - Daha ince detay gerekirse


    Referans: Bölüm 4.1 - Tablo 2

    """


def__init__(self, 

                 model_name='vit_base_patch16_224',

                 pretrained=False,  # ImageNet pretraining'siz başla

                 img_size=224,

                 patch_size=16,

                 num_classes=0):  # Feature extractor


super().__init__()


# ViT modelini yükle

self.vit = timm.create_model(

            model_name,

pretrained=pretrained,

img_size=img_size,

patch_size=patch_size,

num_classes=num_classes,  # 0 = sadece features

        )


self.embed_dim =self.vit.embed_dim


defforward(self, x):

# [B, 3, 224, 224] -> [B, 768] (ViT-Base)

returnself.vit(x)


defget_intermediate_layers(self, x, n=1):

"""Son n katmanın çıktısını al (DINO için)"""

returnself.vit.get_intermediate_layers(x, n)

```

**Hiperparametre Kararları**:

| Parametre | Seçenek 1 (Hızlı) | Seçenek 2 (Kaliteli) | Öneri |

|-----------|--------------------|-----------------------|--------|

| Model | ViT-Small/16 | ViT-Base/16 | **ViT-Base/16** |

| Patch Size | 16x16 | 8x8 | **16x16** (başlangıç) |

| Image Size | 224x224 | 384x384 | **224x224** |

| Batch Size | 64 | 128 | **GPU'ya bağlı** |

**Çıktılar**:

- [ ] Model kodu (`src/models/vit_backbone.py`)
- [ ] Benchmark testi (`scripts/benchmark_vit.py`)

#### 5.2.3. DINO Ön Eğitimi (2-3 hafta)

**Görev 1.5: DINO Framework Kurulumu**

DINO'yu sıfırdan implement etmek yerine, mevcut implementasyonları kullanacağız:

**Seçenek A: VISSL (Facebook Research)**

```bash

# Kurulum

pipinstallvissl


# DINO config

# configs/dino_vit_base_16.yaml

```

**Seçenek B: lightly.ai** (Önerilen - Daha basit)

```bash

# Kurulum

pipinstalllightly


# DINO training script

# scripts/train_dino.py

```

**Görev 1.6: DINO Eğitim Script'i**

```python

# scripts/train_dino.py


import torch

import lightly

from lightly.models.modules import DINOProjectionHead

from lightly.models import utils

from lightly.transforms import DINOTransform


classDINO_ViT(nn.Module):

def__init__(self, backbone, output_dim=256):

super().__init__()

self.backbone = backbone

self.head = DINOProjectionHead(

input_dim=backbone.embed_dim,  # 768 for ViT-Base

hidden_dim=2048,

bottleneck_dim=256,

output_dim=output_dim,

        )


defforward(self, x):

        features =self.backbone(x)

returnself.head(features)


deftrain_dino():

"""

    DINO ön eğitim ana fonksiyonu


    Hiperparametreler (Referans: DINO makalesi):

    - Epochs: 100 (ilk iterasyon için)

    - Batch size: 128 (8 GPU x 16 per GPU)

    - Learning rate: 0.0005 (base) * batch_size / 256

    - Weight decay: 0.04

    - Warmup epochs: 10

    - Teacher momentum: 0.996 -> 1.0 (cosine schedule)

    - Optimizer: AdamW

    """


# Model setup

    backbone = ViTBackbone()

    student = DINO_ViT(backbone)

    teacher = DINO_ViT(backbone)


# Teacher başlangıçta student'ın kopyası

    teacher.load_state_dict(student.state_dict())


# Teacher parametreleri donuk (no gradient)

for param in teacher.parameters():

        param.requires_grad =False


# Data loading

    transform = DINOTransform()  # Multi-crop

    dataset = ISICUnlabeledDataset(transform=transform)

    dataloader = torch.utils.data.DataLoader(

        dataset,

batch_size=16,  # per GPU

num_workers=8,

shuffle=True,

pin_memory=True,

    )


# Training loop

    optimizer = torch.optim.AdamW(

        student.parameters(),

lr=0.0005,

weight_decay=0.04,

    )


    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(

        optimizer,

T_max=100,

    )


for epoch inrange(100):

for batch in dataloader:

# Multi-crop: 2 global + 8 local

            global_crops = batch[:2]  # Student ve Teacher

            local_crops = batch[2:]   # Sadece Student


# Forward pass

            student_output_global = student(global_crops[0])

            student_output_local = [student(crop) for crop in local_crops]


with torch.no_grad():

                teacher_output = teacher(global_crops[1])


# DINO loss (cross-entropy with temperature)

            loss = dino_loss(

                student_output_global,

                student_output_local,

                teacher_output,

                epoch,

            )


# Backward

            optimizer.zero_grad()

            loss.backward()

# Gradient clipping

            torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)

            optimizer.step()


# EMA update of teacher

            momentum = cosine_schedule(epoch, base=0.996, final=1.0)

            utils.update_momentum(student, teacher, m=momentum)


        scheduler.step()


# Validation & Checkpoint

if epoch %10==0:

            validate_and_save(student, epoch)


defdino_loss(student_global, student_local, teacher, epoch):

"""

    DINO loss function


    - Student çıktısı: softmax with temp=0.1

    - Teacher çıktısı: softmax with temp=0.04 (sharper)

    - Cross-entropy loss

    - Center update (teacher çıktısının ortalaması)

    """

pass# Implementation...

```

**Eğitim Konfigürasyonu**:

```yaml

# configs/dino_config.yaml


model:

name: vit_base_patch16_224

output_dim: 65536# DINO projection head output


data:

train_path: data/processed/train_ssl/

val_path: data/processed/val_ssl/

num_workers: 8

prefetch_factor: 2


training:

epochs: 100

batch_size: 128# Global (8 GPUs x 16)

learning_rate: 0.0005

weight_decay: 0.04

warmup_epochs: 10


# DINO specific

teacher_temp: 0.04

student_temp: 0.1

teacher_momentum: 

start: 0.996

end: 1.0

centering_momentum: 0.9


hardware:

gpus: 8# veya mevcut olan

mixed_precision: true# bf16 or fp16

gradient_checkpointing: true

```

**Görev 1.7: Eğitim İzleme**

```python

# scripts/monitor_dino_training.py


import wandb


deflog_metrics(epoch, loss, lr, teacher_momentum):

"""WandB'ye metrik gönder"""

    wandb.log({

'epoch': epoch,

'loss/total': loss,

'lr': lr,

'teacher_momentum': teacher_momentum,

    })


defvisualize_attention_maps(model, epoch):

"""

    DINO'nun ortaya çıkan attention map'lerini görselleştir


    Beklenti: Lezyona odaklı attention (segmentasyon benzeri)

    """

# Test görüntüsü al

    img = get_test_image()


# Attention weights'i çıkar

    attentions = model.get_last_selfattention(img)


# Görselleştir

    plot_attention_map(img, attentions)

    wandb.log({'attention_map': wandb.Image(plot)}, step=epoch)

```

**Doğrulama Metrikleri** (Eğitim sırasında):

1.**k-NN Evaluation** (Her 10 epoch):

```python

# Etiketli validation set üzerinde

# Frozen features ile k-NN classifier

# Hedef: >70% accuracy (epoch 100'de)

```

2.**Attention Visualization**:

- Modelin lezyona odaklanıp odaklanmadığını kontrol et

3.**Feature Quality**:

- t-SNE ile feature space'i görselleştir
- Benign/Melanoma ayrımı görünmeli

**Çıktılar**:

- [ ] Eğitilmiş DINO modeli (`checkpoints/dino_vit_base_epoch100.pth`)
- [ ] Eğitim log'ları (`logs/dino_training.log`)
- [ ] WandB dashboard
- [ ] Feature quality raporu (`reports/dino_feature_analysis.md`)

#### 5.2.4. Feature Kalite Değerlendirmesi (2 gün)

**Görev 1.8: Doğrusal Sonda (Linear Probing)**

```python

# scripts/linear_probe.py


deflinear_probing_evaluation():

"""

    DINO backbone'u dondur, sadece linear classifier eğit


    Amaç: Öğrenilen featureların kalitesini ölçmek

    """


# Frozen DINO backbone

    dino_model = load_dino_checkpoint('checkpoints/dino_vit_base_epoch100.pth')

for param in dino_model.parameters():

        param.requires_grad =False

    dino_model.eval()


# Basit linear classifier

    classifier = nn.Linear(768, 2)  # 768 -> 2 (Benign/Melanoma)


# Etiketli veri ile eğit (sadece 5K görüntü)

    train_loader = get_labeled_dataloader(split='train', num_samples=5000)

    val_loader = get_labeled_dataloader(split='val')


    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)

    criterion = nn.CrossEntropyLoss()


for epoch inrange(20):

for images, labels in train_loader:

# Feature extraction (frozen)

with torch.no_grad():

                features = dino_model(images)


# Classification (learnable)

            logits = classifier(features)

            loss = criterion(logits, labels)


            optimizer.zero_grad()

            loss.backward()

            optimizer.step()


# Validation

        accuracy, auc = evaluate(dino_model, classifier, val_loader)

print(f'Epoch {epoch}: Acc={accuracy:.2f}%, AUC={auc:.4f}')


return accuracy, auc


# Başarı kriteri:

# - Accuracy > 75%

# - AUC > 0.85

# Bu değerlere ulaşılamazsa DINO eğitimini gözden geçir

```

**Çıktılar**:

- [ ] Linear probe sonuçları (`results/linear_probe_results.json`)
- [ ] Karşılaştırma raporu (Random init vs DINO init)

#### 5.2.5. Checkpoint ve Dokümantasyon (1 gün)

**Görev 1.9: Model Checkpointing**

```python

# scripts/save_checkpoint.py


defsave_checkpoint(model, epoch, metrics):

"""

    Model checkpointi kaydet


    Kaydedilecekler:

    - Model weights

    - Training config

    - Metrics (k-NN accuracy, etc.)

    - Git commit hash (reproducibility için)

    """


    checkpoint = {

'epoch': epoch,

'model_state_dict': model.state_dict(),

'metrics': metrics,

'config': load_config('configs/dino_config.yaml'),

'git_hash': get_git_hash(),

    }


    path =f'checkpoints/dino_vit_base_epoch{epoch}.pth'

    torch.save(checkpoint, path)


# En iyi modeli ayrıca kaydet

if metrics['knn_accuracy'] > best_accuracy:

        torch.save(checkpoint, 'checkpoints/dino_best.pth')

```

**Görev 1.10: Aşama I Raporu**

```markdown

# Aşama I: SSL Ön Eğitim - Sonuç Raporu


## Özet

- Eğitim süresi: X gün

- Toplam epoch: 100

- Veri: 150K etiketlenmemiş görüntü


## Sonuçlar

- k-NN Accuracy: XX%

- k-NN AUC: 0.XX

- Linear Probe Accuracy: XX%

- Linear Probe AUC: 0.XX


## Gözlemler

- Attention maps lezyona odaklanıyor mu? [Evet/Hayır]

- Feature space'te sınıf ayrımı var mı? [t-SNE görselinden]


## Sonraki Adımlar

- Aşama II'ye geçiş

- Öz-kesinlik metriği tanımla

- Intuitor döngüsünü başlat

```

**Çıktılar**:

- [ ] Checkpoint dosyaları
- [ ] Aşama I raporu (`reports/stage1_ssl_report.md`)

### 5.3. Aşama I: Başarı Kriterleri

✅ **Minimum Gereksinimler** (Aşama II'ye geçmek için):

1. k-NN Accuracy > 70%
2. Linear Probe Accuracy > 75%
3. AUC > 0.85
4. Attention maps lezyonu vurguluyor

⚠️ **Bu kriterlere ulaşılamazsa**:

- Daha fazla epoch eğit (200 epoch'a kadar)
- Augmentation stratejisini gözden geçir
- Learning rate tuning
- Veri kalitesini kontrol et

---

## 6. Aşama II: Intuitor Döngüsü

### 6.1. Genel Bakış

**Süre**: 4-5 hafta

**Ana Görev**: Modelin kendi güveniyle performansını artırması

**Başarı Kriteri**: Etiketli veri değerlendirmesinde >80% F1-Score

### 6.2. Teorik Temel: Öz-Kesinlik Metriği

Araştırma belgesinin Bölüm 3.3'te üç öneri sunulmuştu. Hepsini implement edip karşılaştıracağız:

#### 6.2.1. Öneri 1: Çıktı Tabanlı Öz-Kesinlik

```python

# src/metrics/self_certainty.py


import torch

import torch.nn.functional as F

import numpy as np


classOutputBasedCertainty:

"""

    Çıktı olasılık dağılımının keskinliği/belirsizliği


    Metrikler:

    1. Negatif Entropi (yüksek = kesin)

    2. KL divergence to uniform (yüksek = kesin)

    3. Max probability (yüksek = kesin)

    """


@staticmethod

defnegative_entropy(logits):

"""

        H = -Σ p(x) log p(x)

        Certainty = -H (yüksek entropi = düşük kesinlik)


        Args:

            logits: [B, C] raw logits

        Returns:

            certainty: [B] certainty score (higher = more certain)

        """

        probs = F.softmax(logits, dim=1)

        entropy =-(probs * torch.log(probs +1e-10)).sum(dim=1)

        certainty =-entropy  # Negatif entropi


# Normalize to [0, 1]

        max_entropy = np.log(logits.size(1))  # log(C)

        certainty_normalized =1+ certainty / max_entropy


return certainty_normalized


@staticmethod

defkl_to_uniform(logits):

"""

        KL(P || U) = Σ p(x) log(p(x) / u(x))


        P: Model çıktısı

        U: Uniform distribution [1/C, 1/C, ..., 1/C]


        Yüksek KL = keskin distribution = yüksek kesinlik

        """

        probs = F.softmax(logits, dim=1)

        C = probs.size(1)

        uniform = torch.ones_like(probs) / C


        kl = (probs * torch.log(probs / uniform +1e-10)).sum(dim=1)


# Normalize

        max_kl = np.log(C)  # When P = [1, 0, ..., 0]

        certainty = kl / max_kl


return certainty


@staticmethod

defmax_probability(logits):

"""

        En basit metrik: max(softmax(logits))

        """

        probs = F.softmax(logits, dim=1)

        max_prob, _ = torch.max(probs, dim=1)

return max_prob

```

**Karşılaştırma Testi**:

```python

# Test: Hangi metrik daha iyi ayırıyor?

# Etiketli validation set'te:

# - Doğru tahminlerin avg certainty'si

# - Yanlış tahminlerin avg certainty'si

# İyi bir metrik: büyük gap olmalı


defcompare_certainty_metrics():

    results = {}


for metric_name, metric_fn in [

        ('neg_entropy', OutputBasedCertainty.negative_entropy),

        ('kl_uniform', OutputBasedCertainty.kl_to_uniform),

        ('max_prob', OutputBasedCertainty.max_probability),

    ]:

        correct_certainties = []

        incorrect_certainties = []


for images, labels in val_loader:

            logits = model(images)

            preds = logits.argmax(dim=1)

            certainty = metric_fn(logits)


            correct_mask = (preds == labels)

            correct_certainties.extend(certainty[correct_mask].tolist())

            incorrect_certainties.extend(certainty[~correct_mask].tolist())


        gap = np.mean(correct_certainties) - np.mean(incorrect_certainties)

        results[metric_name] = {

'gap': gap,

'correct_mean': np.mean(correct_certainties),

'incorrect_mean': np.mean(incorrect_certainties),

        }


return results


# Beklenen sonuç:

# En büyük gap'e sahip metriği seç

```

#### 6.2.2. Öneri 2: MC-Dropout Tabanlı Öz-Kesinlik

```python

classMCDropoutCertainty:

"""

    Monte-Carlo Dropout ile epistemik belirsizlik ölçümü


    Prensip:

    - Aynı input'u N kez geçir (dropout aktif)

    - N tahmin elde et

    - Tahminlerin varyansı = belirsizlik

    - Düşük varyans = yüksek kesinlik

    """


def__init__(self, model, n_samples=10, dropout_rate=0.1):

self.model = model

self.n_samples = n_samples

self.dropout_rate = dropout_rate


# Model'e dropout ekle (eğer yoksa)

self.add_dropout_to_model()


defadd_dropout_to_model(self):

"""ViT attention katmanlarına dropout ekle"""

for module inself.model.modules():

ifisinstance(module, nn.MultiheadAttention):

# Dropout zaten var, sadece aktif et

                module.train()  # Dropout'u inference'ta da kullan


defcompute_certainty(self, x):

"""

        Args:

            x: [B, 3, 224, 224] input images

        Returns:

            certainty: [B] certainty scores

        """

        B = x.size(0)


# N kez forward pass (dropout aktif)

        predictions = []

for _ inrange(self.n_samples):

with torch.no_grad():

                logits =self.model(x)  # [B, C]

                probs = F.softmax(logits, dim=1)

                predictions.append(probs)


        predictions = torch.stack(predictions, dim=0)  # [N, B, C]


# Varyans hesapla

        mean_pred = predictions.mean(dim=0)  # [B, C]

        variance = predictions.var(dim=0)     # [B, C]


# Aggregate variance (toplam belirsizlik)

        total_variance = variance.sum(dim=1)  # [B]


# Certainty = 1 / (1 + variance)

        certainty =1.0/ (1.0+ total_variance)


return certainty, mean_pred

```

**Avantajları**:

- Epistemik belirsizliği yakalar (model bilgisizliği)
- Kuyruk sınıflarda (nadir melanoma) yüksek belirsizlik beklenir

**Dezavantajları**:

- N kat daha yavaş (N=10 için 10x)
- Dropout rate tuning gerekir

#### 6.2.3. Öneri 3: ViT-Specific Öz-Kesinlik

```python

classViTAttentionCertainty:

"""

    Vision Transformer'ın attention mekanizmasından kesinlik çıkar


    Hipotez:

    - Lezyonla ilgili patch'ler yüksek attention almalı

    - Bu patch'lerin feature'ları tutarlı olmalı

    - Tutarsızlık = belirsizlik

    """


def__init__(self, model):

self.model = model


defcompute_certainty(self, x):

"""

        Args:

            x: [B, 3, 224, 224]

        Returns:

            certainty: [B]

        """

# Intermediate features ve attention weights al

        features, attentions =self.model.get_intermediate_layers(

            x, 

n=4,  # Son 4 katman

return_attention=True

        )


# Attention maps: [B, num_heads, num_patches, num_patches]

# Her patch'in diğer patch'lere attention'ı


# Strateji 1: Top-k patch'lerin feature tutarlılığı

        top_k_patches =self.get_top_k_attended_patches(attentions, k=20)


# Bu patch'lerin feature'ları

        top_features =self.extract_patch_features(features, top_k_patches)


# Tutarlılık = feature'ların std dev'i (düşük = tutarlı = kesin)

        consistency =-top_features.std(dim=1).mean(dim=1)  # [B]


# Strateji 2: Attention entropy

# Eğer attention çok dağılmışsa (yüksek entropi) = belirsiz

        attention_entropy =self.compute_attention_entropy(attentions)


# Combine

        certainty =0.5* consistency +0.5* (-attention_entropy)


return certainty


defget_top_k_attended_patches(self, attentions, k=20):

"""En çok attention alan k patch'i bul"""

# CLS token'ın diğer patch'lere attention'ı

        cls_attention = attentions[:, :, 0, 1:]  # [B, heads, patches]

        avg_attention = cls_attention.mean(dim=1)  # [B, patches]


        top_k_indices = avg_attention.topk(k, dim=1).indices

return top_k_indices


defcompute_attention_entropy(self, attentions):

"""Attention dağılımının entropisi"""

# Average over heads

        avg_attn = attentions.mean(dim=1)  # [B, patches, patches]


# CLS token attention

        cls_attn = avg_attn[:, 0, 1:]  # [B, patches]


# Entropy

        entropy =-(cls_attn * torch.log(cls_attn +1e-10)).sum(dim=1)

return entropy

```

**Avantajları**:

- ViT'nin doğasından faydalanır
- Attention görselleştirme ile ilişkilendirilebilir
- Tıbbi anlamlılık: Lezyona odaklanma = kesinlik

**Dezavantajları**:

- Daha karmaşık
- Daha az test edilmiş

### 6.3. Detaylı Alt Görevler

#### 6.3.1. Öz-Kesinlik Metriği Seçimi ve Validasyonu (1 hafta)

**Görev 2.1: Üç Metriği Test Et**

```python

# scripts/compare_certainty_metrics.py


defcomprehensive_certainty_evaluation():

"""

    Tüm metrikleri karşılaştır:


    Test 1: Separation Power

    - Doğru vs yanlış tahminlerde gap


    Test 2: Correlation with Accuracy

    - Yüksek certainty → yüksek accuracy?


    Test 3: Class Balance Awareness

    - Benign'de aşırı kesin olup melanoma'da belirsiz mi?


    Test 4: Calibration

    - Certainty = 0.9 → %90 doğru mu?

    """


    metrics = {

'output_neg_entropy': OutputBasedCertainty.negative_entropy,

'output_kl_uniform': OutputBasedCertainty.kl_to_uniform,

'output_max_prob': OutputBasedCertainty.max_probability,

'mc_dropout': MCDropoutCertainty(model, n_samples=10),

'vit_attention': ViTAttentionCertainty(model),

    }


    results = {}


for metric_name, metric_fn in metrics.items():

print(f"\n=== Testing {metric_name} ===")


# Test 1: Separation

        separation = test_separation(metric_fn)


# Test 2: Correlation

        correlation = test_correlation_with_accuracy(metric_fn)


# Test 3: Class balance

        class_balance = test_class_balance(metric_fn)


# Test 4: Calibration

        calibration_error = test_calibration(metric_fn)


        results[metric_name] = {

'separation_gap': separation,

'accuracy_correlation': correlation,

'class_balance_score': class_balance,

'calibration_error': calibration_error,

        }


# Karar: En iyi metriği seç

    best_metric = select_best_metric(results)


return best_metric, results

```

**Karar Kriterleri**:

| Metrik | Separation | Correlation | Balance | Calibration | Speed | **Toplam** |

|--------|-----------|-------------|---------|-------------|-------|-----------|

| Neg Entropy | ? | ? | ? | ? | ⚡⚡⚡ | ? |

| KL Uniform | ? | ? | ? | ? | ⚡⚡⚡ | ? |

| Max Prob | ? | ? | ? | ? | ⚡⚡⚡ | ? |

| MC-Dropout | ? | ? | ? | ? | ⚡ | ? |

| ViT Attention | ? | ? | ? | ? | ⚡⚡ | ? |

**Çıktılar**:

- [ ] Metrik karşılaştırma raporu (`reports/certainty_metric_comparison.md`)
- [ ] Seçilen metrik implementasyonu

#### 6.3.2. Self-Training Döngüsü Tasarımı (3 gün)

**Görev 2.2: Intuitor Döngüsü Algoritması**

```python

# src/training/intuitor_loop.py


classIntuitorTrainingLoop:

"""

    Kendi kendine eğitim döngüsü


    Pseudo-code:

    1. Tüm etiketlenmemiş veriyi tahmin et

    2. Her tahmin için öz-kesinlik hesapla

    3. Yüksek kesinlikli örnekleri ağırlıkla, düşük kesinliklileri azalt

    4. Ağırlıklı loss ile model güncelle

    5. Tekrarla


    Referans: Bölüm 3.2 - Aşama II

    """


def__init__(self,

                 model,

                 certainty_metric,

                 unlabeled_loader,

                 labeled_loader,  # Validasyon için

                 num_iterations=10,

                 ):

self.model = model

self.certainty_metric = certainty_metric

self.unlabeled_loader = unlabeled_loader

self.labeled_loader = labeled_loader

self.num_iterations = num_iterations


# Momentum teacher (DINO'dan esinle)

self.teacher_model =self.create_teacher()


defcreate_teacher(self):

"""

        Momentum teacher model


        Amaç: Daha kararlı pseudo-labels

        Güncelleme: EMA (Exponential Moving Average)

        """

        teacher = copy.deepcopy(self.model)

for param in teacher.parameters():

            param.requires_grad =False

return teacher


deftrain(self):

"""Ana eğitim döngüsü"""


for iteration inrange(self.num_iterations):

print(f"\n=== Intuitor Iteration {iteration+1}/{self.num_iterations} ===")


# 1. Pseudo-label generation (teacher ile)

            pseudo_dataset =self.generate_pseudo_labels()


# 2. Student model training (ağırlıklı)

self.train_one_iteration(pseudo_dataset)


# 3. Update teacher (EMA)

self.update_teacher(momentum=0.99)


# 4. Validation

            val_metrics =self.validate()


# 5. Checkpoint

self.save_checkpoint(iteration, val_metrics)


# 6. Logging

            wandb.log({

f'intuitor/iteration': iteration,

**val_metrics,

            })


defgenerate_pseudo_labels(self):

"""

        Tüm etiketlenmemiş veri için:

        - Tahmin yap (teacher ile)

        - Öz-kesinlik hesapla

        - Pseudo-label + certainty weight

        """

self.teacher_model.eval()


        pseudo_dataset = []


for images, _ in tqdm(self.unlabeled_loader, desc="Generating pseudo-labels"):

with torch.no_grad():

# Teacher prediction

                logits =self.teacher_model(images)


# Pseudo label (argmax)

                pseudo_labels = logits.argmax(dim=1)


# Certainty score

                certainty =self.certainty_metric(logits)


# Store

for img, label, cert inzip(images, pseudo_labels, certainty):

                    pseudo_dataset.append({

'image': img,

'pseudo_label': label,

'certainty': cert,

                    })


return pseudo_dataset


deftrain_one_iteration(self, pseudo_dataset):

"""

        Pseudo-labeled veri ile bir epoch eğitim


        Loss: Σ (certainty_i * CrossEntropy(pred_i, pseudo_label_i))

        """

self.model.train()


# Dataloader oluştur

        pseudo_loader =self.create_weighted_dataloader(pseudo_dataset)


        optimizer = torch.optim.AdamW(

self.model.parameters(),

lr=1e-5,  # Küçük LR (ince ayar)

weight_decay=0.01,

        )


for batch in tqdm(pseudo_loader, desc="Training"):

            images = batch['image']

            pseudo_labels = batch['pseudo_label']

            certainties = batch['certainty']


# Forward

            logits =self.model(images)


# Unweighted loss

            loss_per_sample = F.cross_entropy(

                logits, 

                pseudo_labels, 

reduction='none'

            )


# Weighted loss

            weighted_loss = (certainties * loss_per_sample).mean()


# Backward

            optimizer.zero_grad()

            weighted_loss.backward()

            optimizer.step()


defupdate_teacher(self, momentum=0.99):

"""

        Teacher = momentum * Teacher + (1 - momentum) * Student

        """

for teacher_param, student_param inzip(

self.teacher_model.parameters(),

self.model.parameters()

        ):

            teacher_param.data = (

                momentum * teacher_param.data +

                (1- momentum) * student_param.data

            )


defvalidate(self):

"""Etiketli validation set üzerinde değerlendir"""

self.model.eval()


        all_preds = []

        all_labels = []

        all_certainties = []


for images, labels inself.labeled_loader:

with torch.no_grad():

                logits =self.model(images)

                preds = logits.argmax(dim=1)

                certainties =self.certainty_metric(logits)


            all_preds.extend(preds.cpu().numpy())

            all_labels.extend(labels.cpu().numpy())

            all_certainties.extend(certainties.cpu().numpy())


# Metrics

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


        metrics = {

'accuracy': accuracy_score(all_labels, all_preds),

'f1_score': f1_score(all_labels, all_preds, average='macro'),

'precision': precision_score(all_labels, all_preds, average='macro'),

'recall': recall_score(all_labels, all_preds, average='macro'),

'avg_certainty': np.mean(all_certainties),

        }


return metrics

```

**Görev 2.3: Confirmation Bias Azaltma**

Araştırma belgesinin Bölüm 4.2'sinde belirtilen stratejiler:

```python

classConfirmationBiasReduction:

"""

    Modelin kendi hatalarını pekiştirmesini önle


    Stratejiler:

    1. Label smoothing

    2. Momentum teacher

    3. Uncertainty thresholding

    """


@staticmethod

defsoft_pseudo_labels(logits, temperature=2.0):

"""

        Sert argmax yerine yumuşak probability distribution kullan


        Temperature > 1: daha yumuşak (belirsizliği koru)

        """

        soft_labels = F.softmax(logits / temperature, dim=1)

return soft_labels


@staticmethod

defuncertainty_based_filtering(pseudo_dataset, percentile=80):

"""

        Sadece en emin pseudo-label'ları kullan


        Strateji:

        - İlk iterasyonlarda: sadece %80+ kesin olanları kullan

        - Sonraki iterasyonlarda: threshold'u düşür

        """

        certainties = [sample['certainty'] for sample in pseudo_dataset]

        threshold = np.percentile(certainties, 100- percentile)


        filtered_dataset = [

            sample for sample in pseudo_dataset 

if sample['certainty'] >= threshold

        ]


return filtered_dataset


@staticmethod

defclass_balanced_sampling(pseudo_dataset):

"""

        Her sınıftan eşit sayıda örnek al


        Amaç: Benign sınıfının dominance'ını kır

        """

from collections import defaultdict


        by_class = defaultdict(list)

for sample in pseudo_dataset:

            by_class[sample['pseudo_label'].item()].append(sample)


# En küçük sınıf kadar al

        min_count =min(len(samples) for samples in by_class.values())


        balanced_dataset = []

for label, samples in by_class.items():

            balanced_dataset.extend(random.sample(samples, min_count))


return balanced_dataset

```

**Çıktılar**:

- [ ] Intuitor loop implementation (`src/training/intuitor_loop.py`)
- [ ] Bias reduction utilities (`src/training/bias_reduction.py`)

#### 6.3.3. Intuitor Eğitimi (2-3 hafta)

**Görev 2.4: Tam Eğitim Pipeline'ı**

```bash

# scripts/run_intuitor_training.sh


#!/bin/bash


set-x


export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

export WANDB_PROJECT=cilt-kanseri-intuitor

export WANDB_API_KEY=your_key_here


# Intuitor training

python-msrc.training.intuitor_loop\

    --config configs/intuitor_config.yaml \

--dino_checkpointcheckpoints/dino_best.pth\

    --unlabeled_data data/processed/train_ssl/ \

--labeled_datadata/processed/val_supervised/\

    --num_iterations 10 \

--certainty_metrickl_uniform\

    --use_momentum_teacher true \

--teacher_momentum0.99\

    --learning_rate 1e-5 \

--batch_size64\

    --save_dir checkpoints/intuitor/ \

--log_every100\

    --eval_every 1

```

**Eğitim Konfigürasyonu**:

```yaml

# configs/intuitor_config.yaml


model:

backbone: checkpoints/dino_best.pth

num_classes: 2


data:

unlabeled_path: data/processed/train_ssl/

labeled_val_path: data/processed/val_supervised/

batch_size: 64

num_workers: 8


intuitor:

num_iterations: 10

certainty_metric: kl_uniform# Seçilen metrik


# Pseudo-labeling

use_momentum_teacher: true

teacher_momentum: 0.99

soft_labels: true

temperature: 2.0


# Filtering

certainty_threshold_schedule:

    - iteration: 0-2

percentile: 80# İlk iterasyonlar: sadece %20 en kesin

    - iteration: 3-5

percentile: 60

    - iteration: 6-10

percentile: 40# Son iterasyonlar: daha fazla veri


# Class balancing

use_class_balancing: true


training:

learning_rate: 1e-5

weight_decay: 0.01

optimizer: adamw

scheduler: cosine

gradient_clip: 1.0


evaluation:

eval_every_iteration: 1

metrics:

    - accuracy

    - f1_score

    - precision

    - recall

    - auc


# Özel metrikler

track_per_class_metrics: true

track_certainty_calibration: true

```

**Görev 2.5: Özel İzleme ve Analiz**

```python

# scripts/intuitor_monitoring.py


defadvanced_monitoring(iteration, model, val_loader, certainty_metric):

"""

    Her iterasyonda detaylı analiz


    1. Per-class performance

    2. Certainty calibration

    3. Uzun kuyruk analizi

    """


# 1. Sınıf bazlı metrikler

    class_metrics = compute_per_class_metrics(model, val_loader)


    wandb.log({

f'class/benign_f1': class_metrics['benign']['f1'],

f'class/melanoma_f1': class_metrics['melanoma']['f1'],

f'iteration': iteration,

    })


# 2. Certainty calibration plot

    calibration_plot = plot_certainty_calibration(

        model, 

        val_loader, 

        certainty_metric

    )

    wandb.log({'calibration': wandb.Image(calibration_plot)})


# 3. Kuyruk sınıf analizi

# Melanoma (kuyruk) örneklerinde:

# - Certainty artıyor mu? (beklenen)

# - Recall iyileşiyor mu?

    tail_analysis = analyze_tail_class_improvement(iteration)

    wandb.log(tail_analysis)


defplot_certainty_calibration(model, val_loader, certainty_metric):

"""

    X-axis: Certainty bins [0-0.1, 0.1-0.2, ..., 0.9-1.0]

    Y-axis: Actual accuracy


    İyi kalibre model: diagonal line (certainty = accuracy)

    """

import matplotlib.pyplot as plt


    certainties = []

    corrects = []


    model.eval()

for images, labels in val_loader:

with torch.no_grad():

            logits = model(images)

            preds = logits.argmax(dim=1)

            cert = certainty_metric(logits)


        certainties.extend(cert.cpu().numpy())

        corrects.extend((preds == labels).cpu().numpy())


# Bin'lere ayır

    bins = np.linspace(0, 1, 11)

    bin_accs = []

    bin_confs = []


for i inrange(10):

        mask = (certainties >= bins[i]) & (certainties < bins[i+1])

if mask.sum() >0:

            bin_accs.append(np.mean([corrects[j] for j inrange(len(mask)) if mask[j]]))

            bin_confs.append((bins[i] + bins[i+1]) /2)


# Plot

    fig, ax = plt.subplots()

    ax.plot(bin_confs, bin_accs, 'o-', label='Model')

    ax.plot([0, 1], [0, 1], '--', label='Perfect calibration')

    ax.set_xlabel('Certainty')

    ax.set_ylabel('Accuracy')

    ax.set_title('Certainty Calibration')

    ax.legend()

    ax.grid(True)


return fig

```

**Görev 2.6: Erken Durdurma ve Checkpoint Seçimi**

```python

classEarlyStopping:

"""

    Validation F1-score'a göre erken durdur


    Kriterler:

    - 3 ardışık iterasyonda iyileşme yok → dur

    - Veya max 10 iterasyon

    """


def__init__(self, patience=3, min_delta=0.01):

self.patience = patience

self.min_delta = min_delta

self.best_f1 =0

self.counter =0


defshould_stop(self, current_f1):

if current_f1 >self.best_f1 +self.min_delta:

self.best_f1 = current_f1

self.counter =0

returnFalse

else:

self.counter +=1

ifself.counter >=self.patience:

print(f"Early stopping: {self.patience} iterations without improvement")

returnTrue

returnFalse

```

**Çıktılar**:

- [ ] Eğitilmiş Intuitor modeli (`checkpoints/intuitor/best_model.pth`)
- [ ] Iterasyon bazlı checkpoints
- [ ] WandB dashboard (metrikler, calibration plots)
- [ ] Aşama II raporu (`reports/stage2_intuitor_report.md`)

#### 6.3.4. Ablation Studies (1 hafta)

**Görev 2.7: Farklı Varyantları Test Et**

```python

# scripts/ablation_studies.py


ABLATION_CONFIGS= [

    {

'name': 'baseline_dino_only',

'use_intuitor': False,

'description': 'Sadece DINO + Linear Probe (baseline)',

    },

    {

'name': 'intuitor_no_momentum_teacher',

'use_intuitor': True,

'use_momentum_teacher': False,

'description': 'Momentum teacher olmadan',

    },

    {

'name': 'intuitor_hard_labels',

'use_intuitor': True,

'soft_labels': False,

'description': 'Yumuşak label yerine sert argmax',

    },

    {

'name': 'intuitor_no_class_balance',

'use_intuitor': True,

'use_class_balancing': False,

'description': 'Sınıf dengeleme olmadan',

    },

    {

'name': 'intuitor_full',  # Ana modelimiz

'use_intuitor': True,

'use_momentum_teacher': True,

'soft_labels': True,

'use_class_balancing': True,

'description': 'Tüm özellikler aktif',

    },

]


defrun_ablations():

"""Her konfigürasyon için eğit ve karşılaştır"""

    results = {}


for config inABLATION_CONFIGS:

print(f"\n=== Running {config['name']} ===")


        metrics = train_and_evaluate(config)

        results[config['name']] = metrics


# Karşılaştırma tablosu

    compare_ablations(results)


return results

```

**Beklenen Bulgular**:

| Variant | F1-Score | Melanoma Recall | Improvement |

|---------|----------|-----------------|-------------|

| DINO only | ~75% | ~80% | baseline |

| No momentum teacher | ~76% | ~82% | +1% |

| Hard labels | ~77% | ~83% | +2% |

| No class balance | ~78% | ~81% | +3% (ama recall düşük) |

| **Intuitor Full** | **~80%** | **~88%** | **+5%** |

**Çıktılar**:

- [ ] Ablation sonuçları (`results/ablation_studies.json`)
- [ ] Karşılaştırma raporu (`reports/ablation_analysis.md`)

### 6.4. Aşama II: Başarı Kriterleri

✅ **Minimum Gereksinimler** (Aşama III'e geçmek için):

1.**Genel Performans**:

- F1-Score > 80% (etiketli val set)
- AUC > 0.90

2.**Kuyruk Sınıf (Melanoma)**:

- Recall > 87% (mevcut 85.95%'ten iyileşme)
- Precision > 55% (mevcut 47.51%'ten iyileşme)

3.**Belirsizlik Ölçümü**:

- Certainty calibration error < 0.10
- Doğru tahminlerin avg certainty > 0.75
- Yanlış tahminlerin avg certainty < 0.60

4.**Sınıf Dengesi**:

- Benign ve Melanoma F1 farkı < 10 puan

⚠️ **Bu kriterlere ulaşılamazsa**:

- Daha fazla iterasyon (20 iterasyona kadar)
- Farklı certainty metriği dene
- DINO modelini daha fazla epoch eğit
- Veri artırma stratejisini revize et

---

## 7. Aşama III: İnce Ayar ve Kalibrasyon

### 7.1. Genel Bakış

**Süre**: 2-3 hafta

**Ana Görev**: Klinik etiketlere hizalama ve kalibrasyon

**Başarı Kriteri**: Test set'te >82% accuracy, <0.05 ECE

### 7.2. Detaylı Alt Görevler

#### 7.2.1. Etiketli Veri Stratejisi (2 gün)

**Görev 3.1: Etiketli Veri Partitioning**

```python

# scripts/prepare_labeled_data.py


defprepare_labeled_splits():

"""

    Etiketli veri
```
