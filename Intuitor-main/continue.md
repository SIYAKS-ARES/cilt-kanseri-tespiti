# 🏥 Cilt Kanseri Tespiti için Intuitor Tabanlı Kendi Kendine Öğrenen Sistem - Kapsamlı İş Planı

> **Versiyon**: 1.0

> **Tarih**: 21 Ekim 2025

> **Durum**: Planlama Aşaması

---

## 📋 İçindekiler

1. [Proje Vizyonu ve Özet](#1-proje-vizyonu-ve-özet)
2. [Teorik Temel: RLIF Paradigması](#2-teorik-temel-rlif-paradigması)
3. [Mevcut Durum Analizi](#3-mevcut-durum-analizi)
4. [Üç Aşamalı İmplementasyon Planı](#4-üç-aşamalı-implementasyon-planı)
5. [Teknik Altyapı ve Gereksinimler](#5-teknik-altyapı-ve-gereksinimler)
6. [Veri Stratejisi](#6-veri-stratejisi)
7. [Detaylı Zaman Çizelgesi](#7-detaylı-zaman-çizelgesi)
8. [Risk Analizi ve Azaltma Stratejileri](#8-risk-analizi-ve-azaltma-stratejileri)
9. [Başarı Metrikleri ve Değerlendirme](#9-başarı-metrikleri-ve-değerlendirme)
10. [MLOps ve Deployment Stratejisi](#10-mlops-ve-deployment-stratejisi)
11. [Düzenleyici ve Etik Hususlar](#11-düzenleyici-ve-etik-hususlar)
12. [Kaynaklar ve Referanslar](#12-kaynaklar-ve-referanslar)

---

## 1. Proje Vizyonu ve Özet

### 1.1 Vizyon

**Cilt kanseri tespitinde veri kıtlığını, sınıf dengesizliğini ve klinik güven sorununu çözen, kendi kendine öğrenen bir yapay zeka sistemi geliştirmek.**

### 1.2 Ana Hedef

UC Berkeley'nin **Intuitor paradigmasını** (Reinforcement Learning from Internal Feedback - RLIF) tıbbi görüntü sınıflandırmasına uyarlayarak:

- ✅ **Veri-verimli öğrenme**: Az etiketli veriyle yüksek performans
- ✅ **Uzun kuyruk problemine çözüm**: Nadir melanoma vakalarında iyileştirilmiş tespit
- ✅ **İçsel güven metrikleri**: Modelin ne zaman emin olmadığını bilmesi
- ✅ **Yorumlanabilirlik**: Güven skorlarının öğrenme sürecinin parçası olması
- ✅ **Klinik uygulanabilirlik**: Dermatologlara güvenilir karar destek

### 1.3 Temel Yenilik

**Dil modellerindeki "öz-kesinlik" (self-certainty) kavramını görsel modellere uyarlama:**

```

LLM Domain (Intuitor)          →    Vision Domain (Bizim Çalışma)

─────────────────────────────────────────────────────────────────

Token dağılımı entropisi       →    Softmax çıktı entropisi

Sıralı akıl yürütme           →    Katman bazlı özellik rafine edilmesi

Metin üretimi güveni          →    Sınıflandırma güveni

GRPO ile RL optimizasyonu     →    Ağırlıklı self-training döngüsü

```

### 1.4 Beklenen Sonuçlar

-**Doğruluk**: Mevcut %82.31'den → **%88-92** hedefi

-**Melanoma Recall**: Mevcut %85.95'ten → **%92-95** hedefi

-**Precision**: Mevcut %47.51'den → **%65-75** hedefi

-**AUC**: Mevcut 0.9233'ten → **0.950+** hedefi

-**Veri Verimliliği**: %50 daha az etiketli veriyle eşdeğer performans

-**Kuyruk Sınıf Performansı**: Nadir melanoma alt tiplerinde %30-40 iyileşme

---

## 2. Teorik Temel: RLIF Paradigması

### 2.1 Intuitor'un Temel Prensibi

**Reinforcement Learning from Internal Feedback (RLIF)**: Modeller herhangi bir dış ödül, altın standart etiket veya doğrulayıcı olmadan içsel sinyallerden öğrenir.

#### 2.1.1 Öz-Kesinlik Metrği (LLM'ler için)

$$
\text{Self-certainty}(o \mid q) = \frac{1}{|o|} \sum_{i=1}^{|o|} \text{KL}(U \parallel p_{\pi_\theta}(\cdot \mid q, o_{<i}))
$$

**Burada**:

- $U$: Kelime dağarcığı üzerinde düzgün dağılım
- $p_{\pi_\theta}$: Modelin token için tahmin olasılığı
- Yüksek KL = Yüksek kesinlik (sivri dağılım)

#### 2.1.2 Görüntü Sınıflandırması için Adaptasyon

**Öneri 1 - Entropi Tabanlı (Basit)**:

$$
\text{Self-certainty}_{\text{image}} = -H(p) = -\sum_{c=1}^{C} p_c \log p_c
$$

**Öneri 2 - Düzgün Dağılıma KL Diverjansı**:

$$
\text{Self-certainty}_{\text{image}} = \text{KL}(p \parallel U) = \sum_{c=1}^{C} p_c \log \frac{p_c}{1/C}
$$

**Öneri 3 - Monte-Carlo Dropout (Gelişmiş)**:

$$
\text{Self-certainty}_{\text{MC}} = 1 - \frac{1}{N}\sum_{i=1}^{N}\text{Var}(p_i)
$$

- N dropout geçişi üzerinden varyans
- Düşük varyans = Yüksek kesinlik

### 2.2 Paradigma Karşılaştırması

| Paradigma | Ödül Kaynağı | Veri Gereksinimi | Ölçeklenebilirlik | Cilt Kanseri için Uygunluk |

|-----------|-------------|------------------|-------------------|---------------------------|

| **RLHF** | İnsan uzman etiketleri | Çok fazla (maliyetli) | Düşük | ❌ Dermatoloji uzmanı kıt |

| **RLVR** | Doğrulanabilir test (kod, matematik için) | Orta | Orta | ❌ Tıbbi görüntüde doğrulayıcı yok |

| **RLIF (Intuitor)** | İçsel model güveni | Sadece etiketlenmemiş görüntüler | Yüksek | ✅ Büyük etiketlenmemiş ISIC veri seti mevcut |

### 2.3 Neden Bu Yaklaşım Cilt Kanseri için İdeal?

1.**Veri Kıtlığı Sorunu**:

- ImageNet: 1.4M etiketli görüntü
- ISIC 2024: ~400K dermoskopik görüntü, ancak sadece ~60K etiketli

-**Çözüm**: SSL + RLIF ile etiketlenmemiş veriden maksimum öğrenme

2.**Uzun Kuyruk (Long-Tail) Problemi**:

- Benign nevus: 38,000 örnek
- Melanoma: 7,388 örnek
- Nadir melanoma alt tipleri: <100 örnek

-**Çözüm**: Self-training döngüsü doğal olarak belirsiz örneklere odaklanır

3.**Klinik Güven Gereksini**mi**:

- Tıbbi YZ'nin kara kutu olmaması gerekir

-**Çözüm**: Öz-kesinlik skoru doğrudan UQ (Uncertainty Quantification) metriği olarak kullanılabilir

---

## 3. Mevcut Durum Analizi

### 3.1 Mevcut Sistem (cilt-kanseri-tespit-sistemi)

**Mimari**: PyTorch CNN (best_model.pth)

**Eğitim**: Supervised learning (ISIC 2024 Dataset)

**Performans** (45,534 test görüntüsü):

| Metrik | Değer | Klinik Yorum |

|--------|-------|-------------|

| Accuracy | 82.31% | İyi |

| Precision | 47.51% | ⚠️ Düşük (çok false positive) |

| Recall | 85.95% | ✅ Yüksek (melanoma yakalama) |

| F1-Score | 61.19% | Orta |

| AUC | 0.9233 | ✅ Mükemmel |

| Sensitivity | 85.95% | ✅ Yüksek |

| Specificity | 81.61% | İyi |

**Confusion Matrix**:

```

                Tahmin: Benign    Tahmin: Melanoma

Gerçek: Benign       31,130            7,016 (FP)

Gerçek: Melanoma      1,038 (FN)       6,350

```

### 3.2 Mevcut Sistem Sorunları

#### 3.2.1 Yüksek False Positive Oranı

- Her 2 melanoma tahmininden 1'i yanlış
- Precision %47.51 → Gereksiz biyopsi/sevk

-**Kök Neden**: Model kendinden emin olduğunda bile hatalı olabiliyor

#### 3.2.2 Belirsizlik Ölçümü Yok

- Mevcut sistem sadece softmax olasılığı veriyor
- Softmax %90 güven ≠ Gerçek %90 doğruluk

-**İhtiyaç**: Kalibre edilmiş, epistemik belirsizlik ölçümü

#### 3.2.3 Veri İmbalansı

- Benign:Melanoma ≈ 5:1
- Model, baş sınıfa yanlı (bias)
- Nadir melanoma tiplerinde zayıf performans

#### 3.2.4 Transfer Learning Sınırlamaları

- ImageNet ön eğitimli modeller
- Genel nesne tanıma ↔ Tıbbi lezyon ayrımı çok farklı
- Dermatolojiye özgü özellikler (ABCDE kuralı) baştan öğrenilmiyor

### 3.3 Intuitor Yaklaşımı Nasıl Çözecek?

| Sorun | Intuitor Çözümü |

|-------|----------------|

| Yüksek FP | Öz-kesinlik düşükse → Modele "emin değilim" deme fırsatı |

| Belirsizlik yok | Öz-kesinlik skoru → Doğrudan klinik UQ metriği |

| Veri imbalansı | Self-training doğal olarak kuyruk sınıflara odaklanır |

| Transfer learning limitleri | SSL (DINO/MAE) dermatolojik veriden direkt öğrenir |

---

## 4. Üç Aşamalı İmplementasyon Planı

### AŞAMA I: Kendi Kendine Denetimli Öğrenme (SSL) ile Temel Oluşturma

**Hedef**: Büyük bir etiketlenmemiş cilt görüntüleri külliyatından zengin, genelleştirilebilir görsel özellikler öğrenmek.

---

#### I.1 Veri Toplama ve Hazırlık

##### I.1.1 Veri Kaynakları

**Birincil (Etiketlenmemiş)**:

- [ ] ISIC Archive (2016-2024): ~400,000 dermoskopik görüntü

- https://www.isic-archive.com/
- Ham görüntüleri indir (etiket gerekmez)

- [ ] DermNet: ~23,000 klinik görüntü

- https://dermnetnz.org/

- [ ] HAM10000: 10,015 görüntü (etiketleri SSdetaylı-stage için saklayacağız)

- https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

**İkincil (Ek Kaynak)**:

- [ ] Fitzpatrick17k: 16,577 görüntü (cilt tonu çeşitliliği için)
- [ ] PAD-UFES-20: 2,298 görüntü (Brezilya veri seti)
- [ ] BCN 20000: Barcelona Klinik veri seti

**Hedef**: **450,000+ etiketlenmemiş görüntü**

##### I.1.2 Veri Ön İşleme

```python

# Psödo-kod: Veri Pipeline

classSkinLesionDataset:

def__init__(self, image_paths):

self.images = image_paths


defpreprocess(self, image):

# 1. Kıl filtreleme (Hair removal)

        image = remove_hair_artifacts(image)


# 2. Boyut normalize

        image = resize(image, (224, 224))  # ViT-Base için

# VEYA (299, 299) için ViT-Large


# 3. Renk normalize

        image = color_normalize(image)


# 4. Lezyon segment (optional, DINO için gerekebilir)

        mask = segment_lesion(image)


return image, mask

```

**Görevler**:

- [ ] Veri indirme scripti yaz
- [ ] Kıl filtreleme algoritması (DullRazor, Morphological filters)
- [ ] Renk normalizasyonu (Illumination standardization)
- [ ] Metadata temizleme (EXIF data, hasta bilgisi removal)
- [ ] Train/Val/Test split stratejisi (80/10/10)
- [ ] Data integrity check (corrupt image detection)

**Tahmini Süre**: 2 hafta

**Çıktı**: Temiz, ön işlenmiş 450K görüntü veri seti

---

#### I.2 Model Mimarisi Seçimi: Vision Transformer (ViT)

##### I.2.1 Neden ViT?

1.**Patch-based processing** → LLM'deki token'lara benzer

2.**Global attention** → Lezyonun tüm bölgeleri arasında ilişki

3.**SSL ile iyi ölçeklenir** (DINO, MAE)

4.**Transfer learning** potansiyeli yüksek

##### I.2.2 ViT Varyant Seçimi

| Model | Parametreler | Patch Size | Input Size | Hesaplama | Önerilen Kullanım |

|-------|-------------|------------|------------|-----------|------------------|

| **ViT-Small** | 22M | 16x16 | 224x224 | Düşük | Prototip ve ablation |

| **ViT-Base** | 86M | 16x16 | 224x224 | Orta | ✅ Ana deney |

| **ViT-Large** | 307M | 14x14 | 224x224 | Yüksek | Final model (kaynak varsa) |

| **ViT-Huge** | 632M | 14x14 | 224x224 | Çok yüksek | Gelecek araştırma |

**Seçim**: **ViT-Base/16** (224x224) ile başla

- Hesaplama/performans dengesi optimal
- Literatürde yaygın kullanım (reprodüsibilite)
- 8x H100 ile makul eğitim süresi

##### I.2.3 Patch Size Karart

**Tıbbi görüntülemede kritik karar**:

-**16x16 patches**: Daha az hesaplama, daha global özellikler

-**8x8 patches**: Daha fazla ayrıntı (melanoma için önemli!)

**Deney Planı**:

- [ ] ViT-Base/16 ile başla (baseline)
- [ ] Ablation study: ViT-Base/8 performansını karşılaştır
- [ ] Grad-CAM ile hangi patch size'ın klinik özellikleri daha iyi yakaladığını görselleştir

---

#### I.3 SSL Yöntemi: DINO vs. MAE

##### I.3.1 DINO (Self-DIstillation with NO labels)

**Nasıl Çalışır**:

```

[Görüntü] 

    ↓

Artırma 1 (global crop) → Öğretmen Ağı (EMA) → Softmax çıktı

Artırma 2 (local crop)  → Öğrenci Ağı        → Softmax çıktı

    ↓

Kayıp: Cross-entropy(Öğrenci, Öğretmen.detach())

```

**Avantajları**:

- Ortaya çıkan segmentasyon (Emerging segmentation)
- Lezyon sınırlarını otomatik öğrenir
- Klinik morfolojik özellikler (asimetri, sınır düzensizliği)

**Dezavantajları**:

- Daha yüksek hesaplama maliyeti
- Dikkatli hiperparametre tuning gerektirir

##### I.3.2 MAE (Masked Autoencoders)

**Nasıl Çalışır**:

```

[Görüntü] → %75 Patch masking → Encoder → Decoder

                                               ↓

                                   Kayıp: MSE(Orijinal, Rekonstrüksiyon)

```

**Avantajları**:

- Düşük hesaplama (sadece görünür patch'ler encode edilir)
- Yerel doku özellikleri öğrenir
- Tıbbi görüntülemede popüler

**Dezavantajları**:

- Daha lokal odaklı (global yapı eksikliği)
- Lezyon-arkaplan ayrımı zayıf olabilir

##### I.3.3 Karar: DINO ile Başla

**Gerekçe**:

1. Melanoma tanısı hem global (asimetri) hem lokal (renk varyasyonu) özellikler gerektirir
2. DINO'nun emerging segmentation özelliği lezyon sınırlarını öğrenmek için ideal
3. Literatürde tıbbi görüntülemede güçlü sonuçlar
4. MAE'yi ikinci aşamada karşılaştırma çalışması olarak bırakabiliriz

**Referans**: [DINO for Medical Imaging - arXiv:2312.02366](https://arxiv.org/abs/2312.02366)

---

#### I.4 DINO Eğitimi İmplementasyonu

##### I.4.1 Artırma Stratejisi

**Dermatolojiye Özgü Augmentation Pipeline**:

```python

# Multi-crop DINO augmentasyonu

global_crop_1 = transforms.Compose([

    RandomResizedCrop(224, scale=(0.4, 1.0)),  # Global görünüm

    RandomHorizontalFlip(p=0.5),

    RandomVerticalFlip(p=0.5),

    RandomRotation(degrees=180),  # Dermatolojide oryantasyon önemsiz

    ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),

    GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),

    Solarization(threshold=128, p=0.2),

    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

])


global_crop_2 = same_as_above()


local_crops = [

    RandomResizedCrop(96, scale=(0.05, 0.4))  # Küçük detaylar için

# + yukarıdaki diğer augmentasyonlar

] *8# 8 local crop

```

**Kritik Noktalar**:

- ⚠️ Güçlü augmentation kullan ama lezyon karakteristiklerini yok etme
- ✅ Rotation 180° OK (dermatolojide oryantasyon değişmez)
- ✅ Color jitter OK (farklı kamera/ışıklandırma)
- ❌ Excessive blur → Diagnostic features kaybolur

##### I.4.2 Eğitim Konfigürasyonu

**Donanım Gereksinimleri**:

-**Minimum**: 4x A100 (40GB) veya 4x H100 (80GB)

-**Önerilen**: 8x H100 (80GB)

-**Veri**: ~2 TB disk (ham görüntüler + checkpoints)

**Hiperparametreler** (DINO paper'dan uyarlanmış):

```yaml

# DINO Config - Skin Lesion SSL

model:

architecture: vit_base_patch16

input_size: 224

patch_size: 16

embed_dim: 768

depth: 12

num_heads: 12


training:

epochs: 100

batch_size_per_gpu: 64# 8 GPU → 512 global batch

learning_rate: 0.0005 * batch_size / 256# Linear scaling

weight_decay: 0.04

warmup_epochs: 10


optimizer:

type: AdamW

betas: [0.9, 0.95]


scheduler:

type: cosine

min_lr: 1e-6


dino:

out_dim: 65536# Projection head dimension

teacher_temp: 0.04# Start

teacher_temp_warmup: 0.04 → 0.07# Warmup schedule

student_temp: 0.1

momentum_teacher: 0.996# EMA coefficient


augmentation:

global_crops_scale: [0.4, 1.0]

local_crops_number: 8

local_crops_scale: [0.05, 0.4]

```

**Training Script** (PyTorch + DDP):

```bash

# open-r1-intuitor benzeri ama DINO için

# Yeni script: train_dino_skinlesion.sh


#!/bin/bash


export MASTER_PORT=29500

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7


torchrun--nproc_per_node=8\

    --master_port=$MASTER_PORT \

train_dino.py\

    --data_path /path/to/isic_unlabeled \

--output_dir./outputs/dino_vit_base\

    --arch vit_base \

--patch_size16\

    --epochs 100 \

--batch_size_per_gpu64\

    --lr 0.0005 \

--warmup_epochs10\

    --teacher_temp 0.04 \

--student_temp0.1\

    --momentum_teacher 0.996 \

--saveckp_freq10\

    --use_fp16 true \

--clip_grad3.0

```

**Görevler**:

- [ ] DINO kodu adapt et (Facebook Research repo'sunu fork et)
- [ ] Dermatoloji augmentation pipeline ekle
- [ ] WandB logging entegre et
- [ ] Checkpoint saving stratejisi
- [ ] Evaluation hook (linear probing her 10 epoch)
- [ ] Grad-CAM visualization her epoch
- [ ] Multi-node DDP desteği (scaling için)

**Tahmini Eğitim Süresi**:

- 450K görüntü, 100 epoch, 8x H100 → **~7-10 gün**

**Çıktı**:

-`dino_vit_base_skin_lesion.pth` (ön eğitilmiş weights)

- Evaluation metrics (linear probing accuracy trends)
- Visualization (attention maps, emerging segmentation)

---

#### I.5 SSL Başarı Değerlendirmesi

##### I.5.1 Linear Probing (Hızlı Değerlendirme)

**Amaç**: Öğrenilen temsillerin kalitesini test et

```python

# Encoder'ı dondur

dino_model.eval()

for param in dino_model.parameters():

    param.requires_grad =False


# Sadece doğrusal sınıflandırıcı eğit

classifier = nn.Linear(768, 2)  # Binary: Benign vs Melanoma


# Küçük etiketli set ile eğit (örn: 10K görüntü)

train_linear_probe(

encoder=dino_model,

classifier=classifier,

dataset=labeled_isic_subset,

epochs=50,

lr=0.001

)

```

**Beklenen Sonuç**:

- Linear probe accuracy > %75 → SSL başarılı
- < %70 → SSL hiperparametreleri tekrar ayarla

##### I.5.2 Attention Map Analizi

**Klinik Doğrulama**:

- [ ] 100 rastgele görüntü için attention haritaları çıkar
- [ ] Dermatoloğa göster: "Model lezyona mı yoksa artefaktlara mı odaklanıyor?"
- [ ] ABCDE özelliklerine alignment check:

-**A**symmetry → Attention asimetrik bölgelerde mi?

-**B**order irregularity → Attention sınırlarda mı?

-**C**olor variation → Farklı renk bölgelerini yakalıyor mu?

-**D**iameter → Lezyon boyutunu algılıyor mu?

**Örnek Visualizasyon**:

```python

# Grad-CAM veya Attention rollout

attention_maps = get_attention_maps(dino_model, image)

overlay = overlay_attention_on_image(image, attention_maps)

save_image(overlay, 'attention_analysis/image_001.png')

```

##### I.5.3 Başarı Kriterleri (Aşama I)

| Metrik | Hedef | Değerlendirme |

|--------|-------|--------------|

| Linear Probe Accuracy | > 75% | Etiketli subset üzerinde |

| Attention-Lesion Overlap (IoU) | > 0.70 | Manual annotation ile karşılaştırma |

| Downstream Fine-tuning Başlangıç Loss | < 0.50 | Sonraki aşama için baseline |

| Training Stability | Loss monotonically decreasing | WandB curves |

**Görevler**:

- [ ] Linear probing script
- [ ] Attention visualization pipeline
- [ ] Dermatoloji uzmanı ile değerlendirme toplantısı
- [ ] Ablation study raporu (DINO vs MAE, patch 16 vs 8)

**Milestone**: ✅ Aşama I tamamlandı ve güçlü bir ViT encoder elde edildi

---

### AŞAMA II: Intuitor Döngüsü - Güven Tabanlı Kendi Kendine Eğitim

**Hedef**: Modeli, aynı büyük etiketlenmemiş veri setini kullanarak, ancak modelin kendi içsel güveni tarafından yönlendirilerek ince ayar yapmak.

---

#### II.1 Öz-Kesinlik Metriğinin Tanımlanması

##### II.1.1 Üç Farklı Yaklaşım

**Yaklaşım A: Entropi Tabanlı (En Basit)**

```python

defself_certainty_entropy(logits):

"""

    Düşük entropi = Yüksek kesinlik

    """

    probs = F.softmax(logits, dim=1)  # [B, C]

    entropy =-torch.sum(probs * torch.log(probs +1e-10), dim=1)  # [B]


# Normalize to [0, 1]

    max_entropy = torch.log(torch.tensor(probs.size(1)))  # log(C)

    certainty =1- (entropy / max_entropy)


return certainty  # Higher = More certain

```

**Avantaj**: Çok hızlı, ek hesaplama yok

**Dezavantaj**: Sadece aleatorik belirsizlik, epistemik değil

---

**Yaklaşım B: KL Diverjansı (Intuitor'a Yakın)**

```python

defself_certainty_kl(logits, num_classes=2):

"""

    Düzgün dağılımdan yüksek KL = Yüksek kesinlik

    """

    probs = F.softmax(logits, dim=1)  # [B, C]

    uniform = torch.ones_like(probs) / num_classes  # [B, C]


    kl_div = F.kl_div(

        torch.log(uniform +1e-10),

        probs,

reduction='none'

    ).sum(dim=1)  # [B]


# Normalize

    max_kl = torch.log(torch.tensor(num_classes, dtype=torch.float))

    certainty = kl_div / max_kl


return certainty  # [0, 1], Higher = More certain

```

**Avantaj**: Intuitor paper'a doğrudan paralel

**Dezavantaj**: Entropi ile sonuç çok benzer, ek complexity

---

**Yaklaşım C: Monte-Carlo Dropout (En Sofistike)**

```python

defself_certainty_mc_dropout(model, image, num_samples=10):

"""

    Epistemic uncertainty via Bayesian approximation

    """

    model.train()  # Dropout aktif

    predictions = []


with torch.no_grad():

for _ inrange(num_samples):

            logits = model(image)

            probs = F.softmax(logits, dim=1)

            predictions.append(probs)


    predictions = torch.stack(predictions)  # [N, B, C]


# Mean prediction

    mean_pred = predictions.mean(dim=0)  # [B, C]


# Variance across predictions (epistemic uncertainty)

    variance = predictions.var(dim=0).sum(dim=1)  # [B]


# Certainty = 1 - normalized variance

    max_var =0.25# Theoretical max for binary class

    certainty =1- torch.clamp(variance / max_var, 0, 1)


return certainty, mean_pred

```

**Avantaj**: Epistemik belirsizliği yakalar, klinik açıdan en değerli

**Dezavantaj**: 10x daha yavaş (her sample için forward pass)

---

##### II.1.2 Deney Planı: Hangi Metrik?

**Stratejimiz**: Üçünü de dene, en iyisini seç

| Metrik | Hesaplama | Klinik Yararı | Eğitim Süresi | Kullanım |

|--------|-----------|---------------|---------------|----------|

| **Entropi** | 1x | Orta | 1x | ✅ Baseline |

| **KL Diverjansı** | 1x | Orta | 1x | Ablation |

| **MC-Dropout** | 10x | ✅ Yüksek | 10x | ✅ Ana metrik (kaynak varsa) |

**Görev**:

- [ ] Her üç metriği de implement et
- [ ] Küçük veri seti ile (5K görüntü) hızlı deney
- [ ] Correlation analysis: Metrik vs Gerçek Hata Oranı
- [ ] En iyi metrği seç (muhtemelen MC-Dropout)

**Beklenen Sonuç**: MC-Dropout kalibrasyonu en iyi sağlayacak

---

#### II.2 Kendi Kendine Eğitim Döngüsü Algoritması

##### II.2.1 Pseudo-code: Intuitor Loop for Vision

```python

# Aşama I'den gelen ön eğitilmiş model

model = load_pretrained_dino_model("dino_vit_base_skin_lesion.pth")


# Küçük etiketli set ile başlat (warm-start)

classifier_head = nn.Linear(768, 2)

warm_start_training(model, classifier_head, labeled_data_small)


# Ana Intuitor Döngüsü

for iteration inrange(NUM_ITERATIONS):  # Örn: 5 iterasyon


print(f"=== Iteration {iteration+1}/{NUM_ITERATIONS} ===")


# 1. PSEUDO-LABEL GENERATIONself_certainty_entropy    model.eval()

    pseudo_labels = []

    certainties = []


for batch in unlabeled_dataloader:

        images = batch['image']


# Forward pass

        logits = model(images)


# Pseudo-label: argmax

        pseudo_label = torch.argmax(logits, dim=1)


# Self-certainty score

        certainty = self_certainty_mc_dropout(model, images, num_samples=10)


        pseudo_labels.append(pseudo_label)

        certainties.append(certainty)


# 2. WEIGHTED DATASET CONSTRUCTION

    weighted_dataset = []

for i, (image, pseudo_y, cert) inenumerate(zip(images, pseudo_labels, certainties)):


# Sadece yüksek kesinlikli örnekleri dahil et (opsiyonel)

if cert >CERTAINTY_THRESHOLD:  # Örn: 0.7

            weighted_dataset.append({

'image': image,

'label': pseudo_y,

'weight': cert  # Kayıp fonksiyonunda kullanılacak

            })


print(f"Selected {len(weighted_dataset)} / {len(unlabeled_dataloader.dataset)} samples")


# 3. WEIGHTED TRAINING

    model.train()

for epoch inrange(EPOCHS_PER_ITERATION):  # Örn: 3 epoch


for batch in DataLoader(weighted_dataset, shuffle=True):

            images = batch['image']

            labels = batch['label']

            weights = batch['weight']


# Forward

            logits = model(images)


# Weighted Cross-Entropy

            loss_per_sample = F.cross_entropy(logits, labels, reduction='none')

            weighted_loss = (loss_per_sample * weights).mean()


# Backward

            optimizer.zero_grad()

            weighted_loss.backward()

            optimizer.step()


# 4. VALIDATION

    val_metrics = evaluate_on_labeled_val_set(model)

print(f"Val Accuracy: {val_metrics['accuracy']:.2%}")

print(f"Val AUC: {val_metrics['auc']:.4f}")


# 5. EARLY STOPPING CHECK

if val_metrics['auc'] > best_auc:

        best_auc = val_metrics['auc']

        save_checkpoint(model, f"intuitor_iteration_{iteration}.pth")

        patience_counter =0

else:

        patience_counter +=1

if patience_counter >=PATIENCE:

print("Early stopping triggered")

break


# Final model

final_model = load_checkpoint("best_intuitor_model.pth")

```

##### II.2.2 Kritik Hiperparametreler

| Hiperparametre | Değer | Açıklama |

|----------------|-------|----------|

| `NUM_ITERATIONS` | 5-10 | Çok fazla → confirmation bias riski |

| `CERTAINTY_THRESHOLD` | 0.6-0.8 | Düşük → gürültülü label, Yüksek → çok az veri |

| `EPOCHS_PER_ITERATION` | 2-5 | Her iterasyonda hafif eğitim |

| `LEARNING_RATE` | 1e-5 to 1e-6 | SSL'den daha düşük (fine-tuning) |

| `MC_DROPOUT_SAMPLES` | 10-20 | Trade-off: Hassasiyet vs Hız |

| `EARLY_STOPPING_PATIENCE` | 3 iterations | Overfitting önleme |

##### II.2.3 Doğrulama Yanlılığını (Confirmation Bias) Önleme

**Sorun**: Model kendi hatalarını pekiştirebilir

**Stratejiler**:

1.**Momentum Teacher (DINO-inspired)**:

```python

# Öğretmen modeli yavaş güncelle (EMA)

teacher_model = copy.deepcopy(model)

for param, teacher_param inzip(model.parameters(), teacher_model.parameters()):

    teacher_param.data =MOMENTUM* teacher_param.data + (1-MOMENTUM) * param.data


# Pseudo-label üretiminde teacher kullan (daha stabil)

pseudo_labels = teacher_model(images).argmax(dim=1)

```

2.**Label Smoothing**:

```python

# Sert (0, 1) yerine yumuşak (0.1, 0.9) label

soft_label =0.9* pseudo_label +0.1* (1- pseudo_label)

```

3.**Uncertainty Threshold Dinamik Ayarlama**:

```python

# İlk iterasyonlarda düşük threshold (daha çok veri)

# Sonraki iterasyonlarda yüksek threshold (daha kaliteli veri)

threshold =0.5+ (iteration /NUM_ITERATIONS) *0.3# 0.5 → 0.8

```

4.**Etiketli Veri ile Düzenlileştirme**:

```python

# Her iterasyonda küçük etiketli seti de ekle

total_loss = weighted_pseudo_loss +LAMBDA* supervised_loss

```

**Görev**:

- [ ] Confirmation bias önleme stratejilerini implement et
- [ ] Ablation study: Momentum teacher var/yok
- [ ] Monitoring: Her iterasyonda validation AUC'yi takip et

- AUC düşüyorsa → Confirmation bias başladı, dur!

---

#### II.3 Uzun Kuyruk (Long-Tail) Problemine Dinamik Odaklanma

**Hipotez**: Model, baş sınıflarda (benign nevus) yüksek kesinliğe sahip, kuyruk sınıflarda (nadir melanoma) düşük kesinliğe sahip olacak. Self-training döngüsü doğal olarak düşük kesinlikli (kuyruk) örneklere daha fazla ağırlık verecek.

##### II.3.1 Sınıf Bazlı Kesinlik Analizi

```python

# Her iterasyonda sınıf bazlı ortalama kesinlik hesapla

class_certainties = {

'benign': [],

'melanoma': []

}


for image, pseudo_label, certainty in pseudo_dataset:

if pseudo_label ==0:  # Benign

        class_certainties['benign'].append(certainty)

else:  # Melanoma

        class_certainties['melanoma'].append(certainty)


mean_cert_benign = np.mean(class_certainties['benign'])

mean_cert_melanoma = np.mean(class_certainties['melanoma'])


print(f"Avg Certainty - Benign: {mean_cert_benign:.3f}, Melanoma: {mean_cert_melanoma:.3f}")

```

**Beklenen Durum**:

- İlk iterasyonlarda: Benign kesinliği yüksek, Melanoma düşük
- Son iterasyonlarda: İki sınıf kesinliği dengeli

##### II.3.2 Sınıf Dengeleme Stratejisi (Opsiyonel)

**Eğer** melanoma kesinliği çok düşükse:

```python

# Class-balanced sampling

if mean_cert_melanoma < mean_cert_benign -0.2:

# Oversample düşük kesinlikli melanoma samples

    melanoma_samples = [s for s in weighted_dataset if s['label'] ==1]

    benign_samples = [s for s in weighted_dataset if s['label'] ==0]


# 1:1 class ratio

    balanced_dataset = melanoma_samples *2+ benign_samples

```

**Görev**:

- [ ] Class certainty tracking her iterasyon
- [ ] Visualize: Certainty distribution per class
- [ ] Class balancing stratejisi implement (gerekirse)

---

#### II.4 Iteration-by-Iteration Tracking

##### II.4.1 WandB Logging

```python

import wandb


wandb.init(project="intuitor-skin-cancer", name="iteration-tracking")


for iteration inrange(NUM_ITERATIONS):

# ... eğitim ...


    wandb.log({

f"iteration_{iteration}/num_selected_samples": len(weighted_dataset),

f"iteration_{iteration}/avg_certainty": np.mean(certainties),

f"iteration_{iteration}/avg_certainty_benign": mean_cert_benign,

f"iteration_{iteration}/avg_certainty_melanoma": mean_cert_melanoma,

f"iteration_{iteration}/val_accuracy": val_metrics['accuracy'],

f"iteration_{iteration}/val_auc": val_metrics['auc'],

f"iteration_{iteration}/val_recall_melanoma": val_metrics['recall'],

f"iteration_{iteration}/val_precision_melanoma": val_metrics['precision'],

    })

```

##### II.4.2 Beklenen İterasyon Progression

**İdeal Senaryo**:

| Iteration | Seçilen Örnek | Avg Certainty | Val AUC | Melanoma Recall |

|-----------|---------------|---------------|---------|----------------|

| 0 (Başlangıç) | - | - | 0.900 | 83% |

| 1 | 150K | 0.72 | 0.915 | 86% |

| 2 | 200K | 0.75 | 0.930 | 89% |

| 3 | 250K | 0.78 | 0.940 | 91% |

| 4 | 280K | 0.80 | 0.945 | 92% |

| 5 | 300K | 0.82 | **0.948** | **93%** ✅ |

**Kötü Senaryo (Confirmation Bias)**:

| Iteration | Val AUC | Sorun |

|-----------|---------|-------|

| 0 | 0.900 | - |

| 1 | 0.910 | OK |

| 2 | 0.905 | ⚠️ Düşüş başladı |

| 3 | 0.895 | ❌ Overfitting, dur! |

**Görev**:

- [ ] Iteration tracking dashboard (WandB)
- [ ] Early stopping tetikleyicisi
- [ ] Model checkpointing her iterasyon

---

#### II.5 Aşama II Başarı Kriterleri

| Metrik | Mevcut (Aşama I sonrası) | Hedef (Aşama II sonrası) | Değerlendirme |

|--------|--------------------------|--------------------------|---------------|

| **Val AUC** | ~0.900 | **> 0.940** | Ana başarı kriteri |

| **Melanoma Recall** | ~86% | **> 92%** | Uzun kuyruk iyileşmesi |

| **Precision** | ~50% | **> 65%** | False positive azaltma |

| **Calibration (ECE)** | ~0.12 | **< 0.08** | Kesinlik kalibrasyonu |

| **Class Certainty Gap** | ~0.25 | **< 0.10** | Baş-kuyruk dengesi |

**Görevler (Aşama II Tamamlama)**:

- [ ] Intuitor döngüsü tamamla (5-10 iterasyon)
- [ ] Başarı metriklerini değerlendir
- [ ] Ablation studies:

- Momentum teacher var/yok
- Farklı certainty metrikler (Entropy vs MC-Dropout)
- Farklı threshold values

- [ ] Teknik rapor yaz: "Intuitor for Skin Cancer Detection"

**Milestone**: ✅ Aşama II tamamlandı, kuyruk sınıf performansı iyileşti

---

### AŞAMA III: Denetimli İnce Ayar ve Klinik Kalibrasyon

**Hedef**: Modelin öğrendiği özellikleri klinik gerçeklikle hizalamak ve nihai çıktı olasılıklarını kalibre etmek.

---

#### III.1 Etiketli Veri Seti Hazırlığı

##### III.1.1 Yüksek Kaliteli Etiketli Veri Seçimi

**Kaynak**:

- HAM10000: 10,015 dermatoloji uzmanı etiketli
- ISIC 2024 Challenge: 60,000+ histopatoloji doğrulamalı etiket
- Barcelona BCN 20000: 19,424 dermoskopik görüntü

**Stratejimiz**:

```

Toplam Etiketli: ~80,000 görüntü

    ↓

Train/Val/Test Split:

    - Train: 60,000 (75%)

    - Val: 10,000 (12.5%)

    - Test: 10,000 (12.5%)

```

**Kritik**: Balanced split (her sınıftan eşit oranda)

```python

from sklearn.model_selection import StratifiedShuffleSplit


sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)

for train_idx, temp_idx in sss.split(X, y):

    X_train, X_temp = X[train_idx], X[temp_idx]

    y_train, y_temp = y[train_idx], y[temp_idx]


# Val/Test split (50-50)

sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)

for val_idx, test_idx in sss2.split(X_temp, y_temp):

    X_val, X_test = X_temp[val_idx], X_temp[test_idx]

    y_val, y_test = y_temp[val_idx], y_temp[test_idx]

```

##### III.1.2 Veri Kalite Kontrolü

**Etiket Güvenilirliği**:

- [ ] Multiple annotator consensus (eğer varsa)
- [ ] Histopatoloji doğrulamalı etiketlere öncelik
- [ ] Düşük kalite görüntüleri filtrele (bulanık, artifact)

**Metadata Zenginleştirme** (gelecek aşamalar için):

- Hasta yaşı
- Cinsiyet
- Lezyon anatomik konumu
- Fitzpatrick cilt tonu (algoritmic fairness için)

---

#### III.2 İnce Ayar Stratejisi: LP → FT

##### III.2.1 Linear Probing (LP)

**Amaç**: Aşama II'den öğrenilen temsillerin kalitesini değerlendirmek

```python

# Model'i dondur

intuitor_model.eval()

for param in intuitor_model.parameters():

    param.requires_grad =False


# Sadece yeni bir classification head eğit

new_head = nn.Sequential(

    nn.Linear(768, 256),

    nn.ReLU(),

    nn.Dropout(0.3),

    nn.Linear(256, 2)

)


# Supervised eğitim

train_supervised(

encoder=intuitor_model,

head=new_head,

train_data=labeled_train,

val_data=labeled_val,

epochs=50,

lr=0.001,

optimizer='AdamW'

)

```

**Beklenen Sonuç**:

- LP Accuracy > %88 → Temsiller çok iyi
- < %85 → Aşama II'yi tekrar gözden geçir

##### III.2.2 Full Fine-Tuning (FT)

**Aşama**:

1.**LP'den Başla**: Checkpoint yükle

2.**Unfreeze Progressively**: Layer-by-layer çözme

```python

# Stratejimiz: Gradual unfreezing (ULMFiT'ten esinlenme)


# 1. Sadece head eğit (10 epoch)

train_head_only(model, epochs=10, lr=1e-3)


# 2. Son 2 transformer bloğu çöz (10 epoch)

unfreeze_layers(model, last_n_blocks=2)

train(model, epochs=10, lr=5e-5)


# 3. Tüm modeli çöz (20 epoch)

unfreeze_all(model)

train(model, epochs=20, lr=1e-5)

```

**Öğrenme Oranı Stratejisi**:

```python

# Discriminative learning rates (farklı layer'lar için farklı LR)

param_groups = [

    {'params': model.encoder.layers[:4].parameters(), 'lr': 1e-6},  # Early layers

    {'params': model.encoder.layers[4:8].parameters(), 'lr': 5e-6},  # Mid layers

    {'params': model.encoder.layers[8:].parameters(), 'lr': 1e-5},   # Late layers

    {'params': model.head.parameters(), 'lr': 1e-4}                  # Head

]

optimizer = AdamW(param_groups, weight_decay=0.01)

```

**Görevler**:

- [ ] LP baseline oluştur
- [ ] Gradual unfreezing implementasyonu
- [ ] Learning rate finder (optimal LR bul)
- [ ] Early stopping (val loss 5 epoch boyunca artarsa dur)
- [ ] Checkpoint kaydetme (en iyi val AUC)

**Tahmini Süre**: 40 epoch x 60K görüntü x 8 GPU = **~2-3 gün**

---

#### III.3 Olasılık Kalibrasyonu

**Sorun**: Bir modelin %90 güven vermesi, gerçek %90 doğruluk anlamına gelmeyebilir.

##### III.3.1 Kalibrasyon Ölçümü: Expected Calibration Error (ECE)

```python

defcalculate_ece(y_true, y_pred_proba, n_bins=10):

"""

    Expected Calibration Error

    """

    bin_boundaries = np.linspace(0, 1, n_bins +1)

    bin_lowers = bin_boundaries[:-1]

    bin_uppers = bin_boundaries[1:]


    confidences = np.max(y_pred_proba, axis=1)

    predictions = np.argmax(y_pred_proba, axis=1)

    accuracies = predictions == y_true


    ece =0.0

for bin_lower, bin_upper inzip(bin_lowers, bin_uppers):

        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)

        prop_in_bin = np.mean(in_bin)


if prop_in_bin >0:

            accuracy_in_bin = np.mean(accuracies[in_bin])

            avg_confidence_in_bin = np.mean(confidences[in_bin])

            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin


return ece

```

**Hedef**: ECE < 0.05 (mükemmel kalibrasyon)

##### III.3.2 Kalibrasyon Yöntemleri

**Yöntem 1: Temperature Scaling (En Basit ve Etkili)**

```python

classTemperatureScaling(nn.Module):

def__init__(self):

super().__init__()

self.temperature = nn.Parameter(torch.ones(1))


defforward(self, logits):

return logits /self.temperature


# Validation set üzerinde temperature optimize et

temp_scaler = TemperatureScaling()

optimizer = LBFGS([temp_scaler.temperature], lr=0.01, max_iter=50)


defeval():

    optimizer.zero_grad()

    scaled_logits = temp_scaler(val_logits)

    loss = nn.CrossEntropyLoss()(scaled_logits, val_labels)

    loss.backward()

return loss


optimizer.step(eval)


print(f"Optimal Temperature: {temp_scaler.temperature.item():.3f}")

```

**Yöntem 2: Platt Scaling** (Logistic regression fit)

```python

from sklearn.linear_model import LogisticRegression


# Val set predictions

val_logits = model(val_images)

val_probs = F.softmax(val_logits, dim=1)[:, 1]  # Melanoma class


# Fit calibrator

calibrator = LogisticRegression()

calibrator.fit(val_probs.reshape(-1, 1), val_labels)


# Calibrated predictions

calibrated_probs = calibrator.predict_proba(test_probs.reshape(-1, 1))[:, 1]

```

**Görevler**:

- [ ] ECE hesaplama fonksiyonu
- [ ] Temperature scaling implementasyonu
- [ ] Platt scaling implementasyonu
- [ ] Kalibrasyon karşılaştırma:

- Uncalibrated model
- Temperature scaled
- Platt scaled

- [ ] Reliability diagram çiz (confidence vs accuracy plot)

**Beklenen İyileşme**:

- Öncesi: ECE = 0.12
- Sonrası: ECE < 0.05

---

#### III.4 Klinik Entegrasyon: Belirsizlik Ölçümü

##### III.4.1 Çok Katmanlı Belirsizlik

**İki Tip Belirsizlik**:

1.**Aleatorik (Veri Kaynaklı)**: Veri doğası gereği belirsiz

- Örnek: Borderline lezyon, klinisyen de emin olamaz
- Ölçüm: Softmax entropi

2.**Epistemik (Model Kaynaklı)**: Model bilgisi yetersiz

- Örnek: Out-of-distribution (OOD) görüntü
- Ölçüm: MC-Dropout variance

**Klinik Karar Matrisi**:

```python

defclinical_decision(aleatorik, epistemik, threshold_aleat=0.3, threshold_epist=0.2):

"""

    Aleatorik ve Epistemik belirsizliğe göre klinik karar

    """

if epistemik > threshold_epist:

return"REJECT: Out-of-distribution, model güvensiz"


elif aleatorik > threshold_aleat:

return"UNCERTAIN: Uzman değerlendirme gerekli"


else:

return"CONFIDENT: Model tahmini kullanılabilir"

```

**Kullanım Senaryosu**:

-**Yüksek Kesinlik** (Düşük her iki belirsizlik): Otomatik triyaj

-**Yüksek Aleatorik**: Dermatoloğa öncelikli sevk

-**Yüksek Epistemik**: Model bu görüntü tipini görmemiş, güvenme!

##### III.4.2 Risk Skorlama Sistemi

```python

defrisk_score(proba_melanoma, aleatorik, epistemik):

"""

    3-tier risk classification

    """

# Baseline risk from model probability

if proba_melanoma >0.7and epistemik <0.15:

        base_risk ="HIGH"

elif proba_melanoma >0.4:

        base_risk ="MODERATE"

else:

        base_risk ="LOW"


# Uncertainty modülasyonu

if aleatorik >0.3:

# Aleatorik belirsizlik varsa bir üst kategoriye çık (güvenli tarafta kal)

if base_risk =="LOW":

            base_risk ="MODERATE"

elif base_risk =="MODERATE":

            base_risk ="HIGH"


return {

'risk_level': base_risk,

'confidence': 1- aleatorik,

'model_reliability': 1- epistemik,

'recommendation': get_recommendation(base_risk, aleatorik, epistemik)

    }


defget_recommendation(risk, aleat, epist):

if risk =="HIGH":

return"Dermatolojiye acil sevk, biyopsi değerlendirmesi"

elif risk =="MODERATE":

return"3-6 ay içinde dermatoloji kontrolü"

elif aleat >0.3:

return"Borderline lezyon, uzman görüşü öneriliyor"

else:

return"Düşük risk, yıllık takip"

```

**Görevler**:

- [ ] Dual uncertainty hesaplama pipeline
- [ ] Risk skorlama sistemi implementasyonu
- [ ] Web UI'a entegrasyon
- [ ] Klinik validasyon (dermatoloğun değerlendirmesi ile karşılaştırma)

---

#### III.5 Açıklanabilir YZ (XAI) - Grad-CAM Entegrasyonu

##### III.5.1 Grad-CAM Implementasyonu

```python

classGradCAM:

def__init__(self, model, target_layer):

self.model = model

self.target_layer = target_layer

self.gradients =None

self.activations =None


# Hook registration

        target_layer.register_forward_hook(self.save_activation)

        target_layer.register_backward_hook(self.save_gradient)


defsave_activation(self, module, input, output):

self.activations = output.detach()


defsave_gradient(self, module, grad_input, grad_output):

self.gradients = grad_output[0].detach()


defgenerate_cam(self, input_image, class_idx):

# Forward pass

        output =self.model(input_image)


# Backward pass

self.model.zero_grad()

        class_score = output[:, class_idx]

        class_score.backward()


# CAM = weighted sum of activations

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)

        cam = torch.sum(weights *self.activations, dim=1, keepdim=True)

        cam = F.relu(cam)  # ReLU to keep only positive influences


# Resize to input size

        cam = F.interpolate(cam, input_image.shape[2:], mode='bilinear')


# Normalize

        cam = cam - cam.min()

        cam = cam / cam.max()


return cam

```

##### III.5.2 Klinik Doğrulama: ABCDE Overlap

**ABCDE Kuralı** (Melanoma tanısında altın standart):

-**A**symmetry: Lezyon simetrisi

-**B**order: Sınır düzensizliği

-**C**olor: Renk varyasyonu

-**D**iameter: Çap > 6mm

-**E**volution: Zamana göre değişim

**Grad-CAM Analizi**:

```python

# Manuel annotation: Dermatoloğun işaretlediği kritik bölgeler

abcde_annotations = load_manual_annotations()  # Binary masks


for image, annotation inzip(test_images, abcde_annotations):

    cam = grad_cam.generate_cam(image, class_idx=1)  # Melanoma class


# IoU: Grad-CAM vs Manuel Annotation

    iou = calculate_iou(cam >0.5, annotation)


print(f"Grad-CAM <-> ABCDE Overlap (IoU): {iou:.2%}")

```

**Başarı Kriteri**: IoU > 0.60 → Model klinik olarak anlamlı özelliklere odaklanıyor

**Görevler**:

- [ ] Grad-CAM implementasyonu
- [ ] 100 test görüntüsü için manuel ABCDE annotation
- [ ] Grad-CAM vs ABCDE overlap analizi
- [ ] Başarısız örneklerin incelenmesi (model artefaktlara mı odaklanıyor?)

---

#### III.6 Algoritmic Fairness: Fitzpatrick Cilt Tonu Analizi

##### III.6.1 Problem

**Bilinen Bias**: Dermatoloji YZ modelleri, açık cilt tonlarında eğitildiği için koyu cilt tonlarında daha zayıf performans gösterir.

##### III.6.2 Çözüm: Fairness Evaluation

**Fitzpatrick Skin Type (FST)**:

- FST I-II: Açık cilt
- FST III-IV: Orta cilt
- FST V-VI: Koyu cilt

```python

# Fitzpatrick17k veri seti kullan (cilt tonu etiketli)

fst_groups = {

'light': [],   # FST I-II

'medium': [],  # FST III-IV

'dark': []     # FST V-VI

}


for image, label, fst in fitzpatrick_dataset:

    prediction = model(image)


if fst in [1, 2]:

        fst_groups['light'].append((prediction, label))

elif fst in [3, 4]:

        fst_groups['medium'].append((prediction, label))

else:

        fst_groups['dark'].append((prediction, label))


# Performans karşılaştırma

for group, data in fst_groups.items():

    auc = calculate_auc(data)

    sensitivity = calculate_sensitivity(data)

print(f"{group.upper()}: AUC={auc:.3f}, Sensitivity={sensitivity:.2%}")

```

**Hedef**: Tüm FST gruplarında eşdeğer performans (AUC farkı < 0.05)

##### III.6.3 Bias Mitigation (Eğer gerekirse)

**Stratejiler**:

1.**Re-weighting**: Koyu cilt tonlarına daha yüksek ağırlık

2.**Oversampling**: Underrepresented grubu artır

3.**Adversarial debiasing**: Cilt tonu tahmin edilemesin

4.**Targeted data collection**: Koyu cilt tonu veri toplayıcıları

**Görevler**:

- [ ] Fitzpatrick17k veri seti entegrasyonu
- [ ] FST-stratified evaluation
- [ ] Bias raporu (hangi gruplarda düşük performans?)
- [ ] Mitigation stratejisi uygula (gerekirse)
- [ ] Final fairness validation

---

#### III.7 Aşama III Başarı Kriterleri

**Model Performansı**:

| Metrik | Mevcut (Aşama II) | Hedef (Aşama III) | Değerlendirme |

|--------|-------------------|-------------------|---------------|

| **Test AUC** | 0.940 | **> 0.950** | Ana metrik |

| **Melanoma Sensitivity** | 92% | **> 93%** | Hayat kurtaran metrik |

| **Melanoma Precision** | 65% | **> 70%** | False positive azaltma |

| **Specificity** | 88% | **> 90%** | Gereksiz sevk azaltma |

| **F1-Score** | 76% | **> 80%** | Dengeli performans |

**Kalibrasyon ve Güvenilirlik**:

| Metrik | Hedef | Açıklama |

|--------|-------|----------|

| **ECE** | < 0.05 | Mükemmel kalibrasyon |

| **Grad-CAM <-> ABCDE IoU** | > 0.60 | Klinik yorumlanabilirlik |

| **MC-Dropout Correlation (Epistemic vs Error)** | > 0.70 | Belirsizlik güvenilirliği |

**Fairness**:

| FST Group | AUC Hedefi | Sensitivity Hedefi |

|-----------|------------|-------------------|

| FST I-II (Açık) | > 0.950 | > 93% |

| FST III-IV (Orta) | > 0.945 | > 92% |

| FST V-VI (Koyu) | > 0.940 | > 90% |

| **Maksimum Fark** | **< 0.010** | **< 3%** |

**Görevler (Aşama III Tamamlama)**:

- [ ] Tüm metrikleri değerlendir
- [ ] Klinik validasyon toplantısı (dermatoloji uzmanı)
- [ ] Model kart (Model Card) oluştur:

- Eğitim veri seti detayları
- Performans metrikleri (tüm alt gruplar)
- Kullanım kılavuzları
- Sınırlamalar ve uyarılar

- [ ] Bilimsel makale taslağı:

- "Intuitor for Medical Imaging: Self-Certainty Guided Learning for Skin Cancer Detection"

**Milestone**: ✅ Aşama III tamamlandı, klinik olarak kullanılabilir model

---

## 5. Teknik Altyapı ve Gereksinimler

### 5.1 Donanım Gereksinimleri

#### 5.1.1 Eğitim İnfrastrüktürü

**Aşama I (SSL/DINO)**:

-**Minimum**: 4x NVIDIA A100 (40GB) GPU

-**Önerilen**: 8x NVIDIA H100 (80GB) GPU

-**RAM**: 256 GB sistem belleği

-**Depolama**:

- 3 TB NVMe SSD (hızlı veri okuma)
- 10 TB HDD (uzun dönem checkpoint storage)

-**Network**: 100 Gbps InfiniBand (multi-node için)

**Aşama II (Intuitor Loop)**:

- Aşama I ile aynı (ama daha kısa süre)

**Aşama III (Fine-tuning)**:

- 4x A100 yeterli (daha küçük veri seti)

**Tahmini Maliyet** (AWS/GCP):

- 8x H100 instance: ~$30-40/saat
- Toplam eğitim süresi: ~15 gün

-**Tahmini Bütçe**: $10,000-15,000

**Alternatif**:

- Lambda Labs: Daha ucuz GPU cloud
- Vast.ai: Peer-to-peer GPU kiralama
- University HPC cluster (ücretsiz)

---

#### 5.1.2 Development/Inference

**Local Development**:

- 1x RTX 4090 (24GB) yeterli
- 64 GB RAM
- 1 TB SSD

**Production Inference**:

- Cloud deployment: AWS SageMaker veya GCP Vertex AI
- 1x T4 GPU yeterli (latency < 200ms)

---

### 5.2 Yazılım Stack

#### 5.2.1 Core Framework

```yaml

# requirements_intuitor.txt


# Deep Learning

torch==2.0.1

torchvision==0.15.2

timm==0.9.2# ViT implementations

einops==0.6.1


# DINO Implementation

# Fork: https://github.com/facebookresearch/dino

git+https://github.com/facebookresearch/dino.git


# Data

albumentations==1.3.1# Advanced augmentations

opencv-python==4.8.0

Pillow==10.0.0

pandas==2.0.3

h5py==3.9.0


# Evaluation

scikit-learn==1.3.0

scipy==1.11.1

matplotlib==3.7.2

seaborn==0.12.2


# Experiment Tracking

wandb==0.15.8

tensorboard==2.13.0


# Utilities

tqdm==4.66.1

pyyaml==6.0.1

omegaconf==2.3.0# Config management


# Calibration

netcal==1.3.5# Calibration methods


# XAI

pytorch-grad-cam==1.4.8


# Medical Imaging

pydicom==2.4.2# Eğer DICOM formatı kullanılacaksa

SimpleITK==2.2.1


# Development

pytest==7.4.0

black==23.7.0

flake8==6.1.0

mypy==1.5.0

```

#### 5.2.2 Intuitor Implementation

**İki Seçenek**:

**Seçenek 1: open-r1-intuitor Adaptasyonu**

```bash

cdIntuitor-main/open-r1-intuitor

# GRPO trainer'ı vision için uyarla

# src/open_r1/grpo.py → src/intuitor_vision/self_training.py

```

**Avantaj**: Hugging Face ekosistem entegrasyonu, daha basit

**Dezavantaj**: LLM için tasarlanmış, vision adaptasyonu gerektirir

---

**Seçenek 2: verl-intuitor Adaptasyonu**

```bash

cdIntuitor-main/verl-intuitor

# VERL'in PPO trainer'ını kullan

# verl/trainer/main_ppo.py → verl/trainer/main_vision_intuitor.py

```

**Avantaj**: Yüksek performans, multi-node scaling kolay

**Dezavantaj**: Daha karmaşık, öğrenme eğrisi dik

---

**Önerimiz**: **Seçenek 1** ile başla (hızlı prototip), gerekirse Seçenek 2'ye geç

---

#### 5.2.3 Kod Yapısı

```

cilt-kanseri-intuitor/

│

├── configs/

│   ├── stage1_dino.yaml

│   ├── stage2_intuitor.yaml

│   └── stage3_finetune.yaml

│

├── data/

│   ├── datasets.py           # ISIC/HAM10000 dataloaders

│   ├── augmentations.py      # Dermatoloji augmentations

│   └── preprocessing.py      # Kıl filtreleme, renk normalize

│

├── models/

│   ├── vit.py                # ViT architecture

│   ├── dino_head.py          # DINO projection head

│   └── classifier_head.py    # Sınıflandırma head

│

├── training/

│   ├── stage1_ssl.py         # DINO ön eğitim

│   ├── stage2_intuitor.py    # Self-training loop

│   └── stage3_supervised.py  # Supervised fine-tuning

│

├── uncertainty/

│   ├── self_certainty.py     # Öz-kesinlik metrikleri

│   ├── calibration.py        # Temperature
```
