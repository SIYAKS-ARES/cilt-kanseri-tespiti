# Cilt Kanseri Tespiti için Intuitor Tabanlı Kendi Kendine Öğrenen Sistem - İş ve İlerleme Planı

> **Proje Kodu**: CK-INTUITOR-2025
> **Başlangıç Tarihi**: Ekim 2025
> **Tahmini Süre**: 18-24 Ay
> **Durum**: 🟡 Planlama Aşaması

---

## 📑 İçindekiler

1. [Proje Özeti ve Vizyon](#1-proje-özeti-ve-vizyon)
2. [Teorik Temel: RLIF Paradigması](#2-teorik-temel-rlif-paradigması)
3. [Mevcut Durum Analizi](#3-mevcut-durum-analizi)
4. [Aşamalı İş Planı](#4-aşamalı-iş-planı)
5. [Teknik Gereksinimler](#5-teknik-gereksinimler)
6. [Veri Stratejisi](#6-veri-stratejisi)
7. [Zaman Çizelgesi](#7-zaman-çizelgesi)
8. [Risk Analizi ve Azaltma Stratejileri](#8-risk-analizi-ve-azaltma-stratejileri)
9. [Başarı Metrikleri](#9-başarı-metrikleri)
10. [Kaynaklar ve Bütçe](#10-kaynaklar-ve-bütçe)

---

## 1. Proje Özeti ve Vizyon

### 1.1 Proje Amacı

Bu proje, UC Berkeley sunblaze-ucb grubunun geliştirdiği **Intuitor** paradigmasını (Reinforcement Learning from Internal Feedback - RLIF) cilt kanseri tespiti alanına uyarlayarak, aşağıdaki temel zorlukları çözmeyi hedeflemektedir:

1. **Veri Kıtlığı**: Uzman etiketli tıbbi veri setlerinin sınırlılığı
2. **Sınıf Dengesizliği**: Uzun kuyruk problemi (long-tail) - nadir maligniteler yetersiz temsil
3. **Klinik Güven**: Modelin kararlarına güven sorunu ve yorumlanabilirlik
4. **Veri Verimliliği**: Az etiketli veriyle yüksek performans

### 1.2 Temel Yenilikler

#### 🎯 **Intuitor'un Cilt Kanserine Uyarlanması**

- **Dilden Görsele Geçiş**: LLM için tasarlanan öz-kesinlik (self-certainty) metriğinin görsel sınıflandırmaya adaptasyonu
- **Kendi Kendine Eğitim**: Model kendi güvenini kullanarak etiketlenmemiş verilerden öğrenme
- **Belirsizlik Tabanlı Öğrenme**: Yüksek belirsizlikli (muhtemelen nadir sınıflardan) örneklere odaklanma

#### 🔬 **Bilimsel Katkı**

- İlk RLIF tabanlı tıbbi görüntüleme uygulaması
- Uzun kuyruk problemi için yeni bir çözüm yaklaşımı
- Belirsizlik ölçümünün (UQ) pasif metrikten aktif öğrenme sinyaline dönüştürülmesi

### 1.3 Beklenen Çıktılar

1. **Teknik Çıktılar**:

   - Vision Transformer (ViT) tabanlı cilt kanseri tespit modeli
   - Özel öz-kesinlik metrikleri kütüphanesi
   - RLIF eğitim pipeline'ı
2. **Bilimsel Çıktılar**:

   - En az 1 uluslararası konferans bildirisi (MICCAI, CVPR, ICCV)
   - 1 dergi makalesi (Medical Image Analysis, IEEE TMI)
   - Açık kaynak kod ve model paylaşımı
3. **Klinik Çıktılar**:

   - Karar destek sistemi prototipi
   - Klinik validasyon çalışması raporu
   - Dermatoloji uzmanlarıyla işbirliği

---

## 2. Teorik Temel: RLIF Paradigması

### 2.1 Intuitor Nedir?

**Intuitor**, modellerin harici ödüller olmadan, kendi içsel güvenlerini (self-certainty) kullanarak öğrenmesini sağlayan bir Reinforcement Learning yöntemidir.

#### Temel Prensipler:

```
┌─────────────────────────────────────────────────┐
│  Geleneksel RLHF/RLVR                           │
│  ─────────────────────────                      │
│  Model → Çıktı → [Harici Ödül] → Öğrenme        │
│                   ↑                             │
│             İnsan/Doğrulayıcı                   │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│  Intuitor (RLIF)                                │
│  ────────────────                               │
│  Model → Çıktı → [İçsel Güven] → Öğrenme        │
│                   ↑                             │
│              Kendi Kesinliği                    │
└─────────────────────────────────────────────────┘
```

#### LLM'deki Öz-Kesinlik Formülü:

```
Self-certainty(o|q) = 1/|o| Σ KL(U || p_θ(·|q, o_<i))
```

Burada:

- `U`: Kelime dağarcığı üzerinde düzgün dağılım
- `p_θ`: Modelin tahmin dağılımı
- Yüksek KL → Sivri dağılım → Yüksek güven

### 2.2 Görsel Modeller için Adaptasyon

#### Vision Transformer (ViT) için Öz-Kesinlik

**Öneri 1: Çıktı Tabanlı Entropi**

```python
# C sınıflı sınıflandırma için
p = softmax(logits)  # [p_1, p_2, ..., p_C]
U = [1/C, 1/C, ..., 1/C]  # Düzgün dağılım

# Seçenek A: Negatif Entropi
certainty = -Σ(p_i * log(p_i))

# Seçenek B: KL Divergence
certainty = KL(p || U) = Σ(p_i * log(p_i / U_i))
```

**Öneri 2: Monte Carlo Dropout**

```python
# Dropout ile çoklu ileri geçiş
predictions = []
for _ in range(N):
    with enable_dropout():
        pred = model(image)
        predictions.append(pred)

# Varyans düşük → Kesinlik yüksek
certainty = 1 / (1 + variance(predictions))
```

**Öneri 3: ViT-Spesifik (Yama Tutarlılığı)**

```python
# ViT'nin son katman patch embeddings
patch_embeddings = vit.encoder.layers[-1].output
lesion_patches = select_lesion_patches(patch_embeddings)

# Lezyon yamalarının tutarlılığı
certainty = 1 - variance(lesion_patches)
```

---

## 3. Mevcut Durum Analizi

### 3.1 Mevcut Sistem (v1.0)

**Teknoloji Stack**:

- Model: PyTorch CNN (best_model.pth)
- Veri: ISIC 2024 Dataset (~45,534 görüntü)
- Sınıflar: Binary (Benign / Melanoma)
- Performans:
  - Accuracy: 82.31%
  - AUC: 0.9233
  - Recall: 85.95%
  - **Precision: 47.51%** ⚠️ (Düşük!)

**Sorunlar**:

1. ❌ Yüksek False Positive (düşük precision)
2. ❌ Uzun kuyruk sınıflarda zayıf performans
3. ❌ Kısıtlı etiketli veri
4. ❌ Statik model (kendini geliştiremiyor)

### 3.2 Intuitor Reposu

**Mevcut Implementasyonlar**:

1. `open-r1-intuitor`: Hugging Face tabanlı, GRPO kullanıyor
2. `verl-intuitor`: VERL kütüphanesi tabanlı, yüksek performans

**Kullanılabilir Özellikler**:

- ✅ GRPO algoritması
- ✅ Self-certainty hesaplama (LLM için)
- ✅ Multi-node training desteği
- ✅ vLLM/SGLang entegrasyonu
- ⚠️ **Vision modeller için adaptasyon gerekli**

---

## 4. Aşamalı İş Planı

Proje, araştırma belgesinde belirtildiği gibi **3 ana aşama**dan oluşacaktır:

```
Aşama I          Aşama II          Aşama III
(4-6 ay)         (8-10 ay)         (4-6 ay)
─────────────────────────────────────────────
SSL Ön-eğitim → Intuitor Döngüsü → İnce Ayar
     ↓                ↓                 ↓
Temel Model    Kendi Kendine    Klinik Hizalama
               Gelişim           + Kalibrasyon
```

### AŞAMA I: Kendi Kendine Denetimli Öğrenme (SSL) ile Temel Oluşturma

**Süre**: 4-6 Ay | **Öncelik**: 🔴 Kritik

#### Hedef

Büyük bir etiketlenmemiş cilt görüntüleri külliyatından zengin görsel özellikler öğrenmek.

#### Alt Görevler

**Görev 1.1: Veri Toplama ve Hazırlık** (3-4 hafta)

- [ ] ISIC arşivini tam olarak indirme (2017-2024 tüm yıllar)
- [ ] HAM10000 dataset entegrasyonu
- [ ] Fitzpatrick17k (cilt tonu çeşitliliği için)
- [ ] Metadata temizleme ve standardizasyon
- [ ] Train/Val/Test split stratejisi (70/15/15)
- [ ] Etiketlenmemiş veri sayımı: **Hedef >100,000 görüntü**

**Teslim**: Preprocessed dataset pipeline + veri istatistikleri raporu

**Görev 1.2: Vision Transformer Seçimi ve Konfigürasyon** (2 hafta)

- [ ] ViT model varyantları karşılaştırması:
  - ViT-Base (86M params)
  - ViT-Small (22M params) ← **Başlangıç önerisi**
  - ViT-Large (307M params)
- [ ] Patch size optimizasyonu (16x16 vs 8x8 vs 32x32)
- [ ] Input resolution belirleme (224x224 vs 384x384 vs 512x512)
- [ ] Model architecture dokumentasyonu

**Teslim**: ViT konfigürasyon raporu ve seçim gerekçesi

**Görev 1.3: SSL Yöntemi Seçimi ve Implementasyon** (3-4 hafta)

**Seçenek A: DINO** (Öneri)

```python
# DINO avantajları:
# - Segmentasyon benzeri özellikler (lezyon sınırları)
# - Küresel yapısal özellikler
# - Tıbbi görüntülemede kanıtlanmış başarı
```

**Implementasyon Checklist**:

- [ ] DINO kod tabanı klonlama (https://github.com/facebookresearch/dino)
- [ ] Cilt görüntüleri için augmentation pipeline:
  - Multi-crop strategy
  - Color jittering (dikkatli, melanomda renk önemli!)
  - Gaussian blur
  - Rotation (0-360°)
  - Flip (horizontal/vertical)
- [ ] Teacher-Student network kurulumu
- [ ] EMA (Exponential Moving Average) momentum ayarı
- [ ] Loss function: Cross-entropy + centering
- [ ] Training hiperparametreleri:
  - Batch size: 256 (veya GPU'ya göre)
  - Epochs: 100-300
  - Learning rate schedule: cosine decay
  - Weight decay: 0.04
  - Warmup epochs: 10

**Teslim**: Ön-eğitilmiş ViT backbone modeli

**Görev 1.4: SSL Model Değerlendirmesi** (2 hafta)

- [ ] Linear Probing: Donmuş özellikler + doğrusal sınıflandırıcı
- [ ] K-NN classification üzerindeki performans
- [ ] Feature visualization (t-SNE, UMAP)
- [ ] Attention map analizi (lezyonlara odaklanıyor mu?)
- [ ] Benchmark karşılaştırması:
  - ImageNet pre-trained ViT ile
  - Random initialization ile
  - Supervised baseline ile

**Başarı Kriteri**: Linear probing accuracy > 75%

**Teslim**: SSL evaluation raporu, visualizations

---

### AŞAMA II: Güven Tabanlı Kendi Kendine Eğitim (Intuitor Döngüsü)

**Süre**: 8-10 Ay | **Öncelik**: 🔴 Kritik

#### Hedef

Modelin kendi içsel güvenini kullanarak etiketlenmemiş verilerden iteratif öğrenme.

#### Alt Görevler

**Görev 2.1: Öz-Kesinlik Metriği Tasarımı** (4-5 hafta)

**Adım 1: Metrik Alternatifleri Implementasyonu**

```python
# metrics/self_certainty.py

class SelfCertaintyMetric:
    def __init__(self, method='negative_entropy'):
        self.method = method
  
    def compute(self, logits, image=None, model=None):
        if self.method == 'negative_entropy':
            return self._negative_entropy(logits)
        elif self.method == 'kl_divergence':
            return self._kl_divergence(logits)
        elif self.method == 'mc_dropout':
            return self._mc_dropout(image, model)
        elif self.method == 'patch_consistency':
            return self._patch_consistency(model, image)
  
    def _negative_entropy(self, logits):
        """Çıktı tabanlı - en basit"""
        probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)
        return -entropy  # Negatif çünkü düşük entropi = yüksek kesinlik
  
    def _kl_divergence(self, logits):
        """Düzgün dağılımdan KL ıraksaması"""
        probs = F.softmax(logits, dim=-1)
        uniform = torch.ones_like(probs) / probs.shape[-1]
        kl = torch.sum(probs * torch.log(probs / uniform + 1e-10), dim=-1)
        return kl
  
    def _mc_dropout(self, image, model, n_samples=10):
        """Monte Carlo Dropout - epistemik belirsizlik"""
        model.train()  # Enable dropout
        predictions = []
        for _ in range(n_samples):
            with torch.no_grad():
                logits = model(image)
                predictions.append(F.softmax(logits, dim=-1))
        predictions = torch.stack(predictions)
      
        # Varyans düşük = kesinlik yüksek
        variance = torch.var(predictions, dim=0).sum(dim=-1)
        certainty = 1 / (1 + variance)
        return certainty
  
    def _patch_consistency(self, model, image):
        """ViT-spesifik: Patch embedding tutarlılığı"""
        # ViT'nin son katman patch embeddings'ini al
        patch_embeds = model.get_patch_embeddings(image)  # [B, N_patches, D]
      
        # Lezyon yamalarını tespit et (attention map kullanarak)
        attn_weights = model.get_attention_weights(image)
        lesion_patches = self._select_lesion_patches(patch_embeds, attn_weights)
      
        # Lezyon yamalarının cosine similarity'si
        similarity_matrix = F.cosine_similarity(
            lesion_patches.unsqueeze(1), 
            lesion_patches.unsqueeze(2), 
            dim=-1
        )
        certainty = similarity_matrix.mean()
        return certainty
```

**Checklist**:

- [ ] 4 metrik implementasyonu
- [ ] Unit test'ler
- [ ] Küçük veri setinde benchmark (1000 görüntü)
- [ ] Ground truth ile korelasyon analizi
- [ ] **Metrik seçimi**: En iyi performans gösteren metrik

**Teslim**: Öz-kesinlik modülü + benchmark raporu

**Görev 2.2: Intuitor Eğitim Döngüsü Tasarımı** (6-8 hafta)

**Algoritma**:

```
INTUITOR TRAINING LOOP
─────────────────────────────────────────────
Input: 
  - θ_0: SSL ile ön-eğitilmiş ViT parametreleri
  - D_unlabeled: Büyük etiketlenmemiş veri seti
  - D_labeled_small: Küçük başlangıç etiketli seti (~1000 görüntü)
  
Output:
  - θ_final: İyileştirilmiş model parametreleri

Procedure:
  1. θ ← θ_0
  2. Küçük D_labeled_small ile linear classifier başlat
  
  3. FOR epoch = 1 to N_iterations:
   
     # Pseudo-label generation
     4. FOR her x_i ∈ D_unlabeled:
        5. p_i ← model(x_i; θ)  # Tahmin
        6. ŷ_i ← argmax(p_i)     # Pseudo-label
        7. s_i ← SelfCertainty(p_i, x_i, model)  # Kesinlik skoru
   
     # Certainty-weighted training
     8. D_pseudo ← {(x_i, ŷ_i, s_i) | i ∈ D_unlabeled}
     9. D_train ← D_labeled_small ∪ D_pseudo
   
     10. FOR her batch ∈ D_train:
         11. L_supervised ← CrossEntropy(model(x_labeled), y_true)
         12. L_pseudo ← Σ s_i · CrossEntropy(model(x_i), ŷ_i)  # Weighted!
         13. L_total ← L_supervised + λ · L_pseudo
         14. θ ← θ - α · ∇L_total
   
     # Validation
     15. Evaluate on D_val
     16. IF performance decreases:
         17. Apply early stopping / reduce learning rate
   
     # Uncertainty thresholding (opsiyonel)
     18. Remove samples where s_i < τ  # Düşük kesinlikli örnekleri çıkar
     19. Focus on high-uncertainty improving samples
  
  20. RETURN θ
```

**Implementasyon Checklist**:

- [ ] Pseudo-label generation pipeline
- [ ] Certainty score hesaplama ve normalizasyon
- [ ] Weighted loss function
- [ ] Momentum teacher modeli (confirmation bias için)
- [ ] Label smoothing
- [ ] Uncertainty thresholding
- [ ] Logging ve monitoring:
  - Certainty score dağılımı
  - Pseudo-label accuracy
  - Sınıf bazında performans
  - Long-tail sınıflarındaki gelişim

**Teslim**: Intuitor training pipeline

**Görev 2.3: VERL/Open-R1 Entegrasyonu** (4-5 hafta)

Intuitor reposundaki `verl-intuitor`'ı görsel modeller için adapte etme.

**Adım 1: VERL Konfigürasyonu**

```bash
# verl-intuitor tabanlı, fakat vision için
cd verl-intuitor

# Vision dataset preprocessor
python examples/data_preprocess/skin_cancer_dataset.py \
  --dataset ISIC \
  --output-dir data/skin_cancer
```

**Adım 2: Model Adaptasyonu**

```python
# verl/models/vision_transformer.py

from verl.trainer.main_ppo import PPOTrainer

class SkinCancerIntuitior(PPOTrainer):
    def __init__(self, config):
        super().__init__(config)
        self.certainty_metric = SelfCertaintyMetric(method='mc_dropout')
  
    def compute_rewards(self, images, predictions):
        """
        RLIF: Reward = self-certainty
        (GRPO'daki external reward yerine)
        """
        certainties = []
        for img, pred in zip(images, predictions):
            certainty = self.certainty_metric.compute(pred, img, self.model)
            certainties.append(certainty)
        return torch.tensor(certainties)
  
    def train_step(self, batch):
        # GRPO logic, fakat reward = self-certainty
        images = batch['images']
      
        # Multiple generations (GRPO'da n=7 gibi)
        predictions = self.model.generate_multiple(images, n=7)
      
        # Self-certainty rewards
        rewards = self.compute_rewards(images, predictions)
      
        # Group relative advantage
        advantages = self.compute_group_relative_advantages(rewards)
      
        # Policy update
        loss = self.ppo_loss(predictions, advantages)
        loss.backward()
        self.optimizer.step()
      
        return {'loss': loss.item(), 'mean_reward': rewards.mean().item()}
```

**Adım 3: Eğitim Scripti**

```bash
# skin_cancer_intuitor.sh

export WANDB_API_KEY=your_key
export ACCELERATE_LOG_LEVEL=info

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=intuitor \
    data.train_files=data/skin_cancer/unlabeled.parquet \
    data.val_files=data/skin_cancer/val.parquet \
    data.train_batch_size=64 \
    actor_rollout_ref.model.path=models/vit_ssl_pretrained \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.rollout.n=7 \
    trainer.total_epochs=10 \
    trainer.experiment_name=skin_cancer_intuitor
```

**Checklist**:

- [ ] VERL install ve setup
- [ ] Vision model adaptasyonu
- [ ] Dataset loader (skin cancer için)
- [ ] Certainty-based reward function
- [ ] GRPO algoritması adaptasyonu
- [ ] Multi-GPU training test
- [ ] Wandb logging entegrasyonu

**Teslim**: Çalışan VERL-based Intuitor pipeline

**Görev 2.4: Confirmation Bias Azaltma** (3-4 hafta)

Self-training'de en büyük risk: Model kendi hatalarını pekiştirir.

**Stratejiler**:

1. **Momentum Teacher**

```python
# Yavaş güncellenen "öğretmen" modeli daha kararlı pseudo-label üretir
class MomentumTeacher:
    def __init__(self, student_model, momentum=0.996):
        self.teacher = copy.deepcopy(student_model)
        self.momentum = momentum
  
    def update(self, student_model):
        for teacher_param, student_param in zip(
            self.teacher.parameters(), 
            student_model.parameters()
        ):
            teacher_param.data = (
                self.momentum * teacher_param.data + 
                (1 - self.momentum) * student_param.data
            )
  
    def generate_pseudo_labels(self, images):
        with torch.no_grad():
            return self.teacher(images)
```

2. **Label Smoothing**

```python
# Sert [0, 1] etiketler yerine soft [0.1, 0.9]
def smooth_labels(hard_labels, smoothing=0.1):
    n_classes = hard_labels.shape[-1]
    return hard_labels * (1 - smoothing) + smoothing / n_classes
```

3. **Dynamic Thresholding**

```python
# Her iterasyonda certainty threshold'u ayarla
def dynamic_threshold(certainty_scores, percentile=70):
    """En kesinliksiz %30'u filtrele"""
    threshold = np.percentile(certainty_scores, percentile)
    return threshold
```

4. **Class-Balanced Sampling**

```python
# Long-tail sınıflara daha fazla ağırlık
def reweight_by_class_frequency(dataset):
    class_counts = Counter(dataset.labels)
    weights = {cls: 1/count for cls, count in class_counts.items()}
    sample_weights = [weights[label] for label in dataset.labels]
    sampler = WeightedRandomSampler(sample_weights, len(dataset))
    return sampler
```

**Checklist**:

- [ ] Momentum teacher implementasyonu
- [ ] Label smoothing ekleme
- [ ] Dynamic thresholding
- [ ] Class-balanced sampler
- [ ] Ablation study: Her bir stratejinin etkisini ölçme

**Teslim**: Bias azaltma modülleri + ablation raporu

**Görev 2.5: Uzun Kuyruk (Long-Tail) Optimizasyonu** (4-5 hafta)

ISIC dataseti şiddetli sınıf dengesizliği gösterir:

- Benign (Nevus): 30,000+ görüntü
- Melanoma: 7,000 görüntü
- Basal Cell Carcinoma: 3,000 görüntü
- Actinic Keratosis: 1,000 görüntü

**Intuitor Avantajı**: Model başta baş sınıflarda kesindir, fakat zamanla belirsiz (tail) örneklere odaklanır!

**Stratejiler**:

1. **Certainty-Aware Sampling**

```python
class TailFocusedSampler:
    def __init__(self, dataset, certainty_scores):
        self.dataset = dataset
        self.certainty_scores = certainty_scores
  
    def sample(self, batch_size):
        # Düşük kesinlikli örneklere daha fazla olasılık
        inv_certainty = 1 / (self.certainty_scores + 1e-6)
        probs = inv_certainty / inv_certainty.sum()
      
        indices = np.random.choice(
            len(self.dataset), 
            size=batch_size, 
            p=probs
        )
        return indices
```

2. **Progressive Debiasing**

```python
# Erken epochlarda: tüm sınıflardan öğren
# Geç epochlarda: tail sınıflara odaklan
def progressive_sampling_weight(epoch, total_epochs):
    # Epoch 0: balanced
    # Epoch T: fully tail-focused
    alpha = epoch / total_epochs
    return alpha
```

3. **Sınıf-Bazlı Certainty Monitoring**

```python
# Her sınıf için ortalama certainty izle
class_certainties = defaultdict(list)
for img, label, certainty in dataloader:
    class_certainties[label].append(certainty)

# Düşük certainty'li sınıfları tespit et
for cls, certs in class_certainties.items():
    mean_cert = np.mean(certs)
    if mean_cert < threshold:
        print(f"Class {cls} needs more attention!")
```

**Checklist**:

- [ ] Tail-focused sampling implementasyonu
- [ ] Progressive debiasing schedule
- [ ] Class-wise certainty tracking
- [ ] Tail class performance monitoring
- [ ] Per-class metrics (Precision, Recall, F1)

**Teslim**: Long-tail optimizasyon raporu

**Görev 2.6: Iteratif Eğitim ve Model Evrim Takibi** (8-10 hafta)

**Eğitim Planı**:

```
Iterasyon 1 (Warm-up):
  - 1,000 etiketli + 10,000 etiketlenmemiş
  - 5 epoch
  - Baseline performance
  
Iterasyon 2-5 (Expansion):
  - 1,000 etiketli + 50,000 etiketlenmemiş
  - Her iterasyon 10 epoch
  - Certainty threshold: 0.7 → 0.5 (gevşetme)
  
Iterasyon 6-10 (Full Scale):
  - 1,000 etiketli + 100,000+ etiketlenmemiş
  - Her iterasyon 10 epoch
  - Dynamic threshold
  - Class rebalancing aktif
```

**Monitoring Dashboard** (Wandb):

- [ ] Iteration bazında accuracy/F1
- [ ] Certainty score dağılımı (histogram)
- [ ] Pseudo-label accuracy (oracle ile karşılaştırma)
- [ ] Sınıf bazında performans (heatmap)
- [ ] Long-tail class improvement trend
- [ ] Model checkpoint comparison

**Teslim**: 10 iterasyonlu eğitim logları + en iyi model checkpoints

---

### AŞAMA III: Denetimli İnce Ayar ve Klinik Kalibrasyon

**Süre**: 4-6 Ay | **Öncelik**: 🟠 Yüksek

#### Hedef

Intuitor ile öğrenilen özellikleri klinik gerçeklikle hizalamak ve güvenilir tahminler üretmek.

#### Alt Görevler

**Görev 3.1: Yüksek Kaliteli Etiketli Veri Küratörlüğü** (2-3 hafta)

**Veri Kaynakları**:

- [ ] ISIC 2024 Challenge resmi etiketli set
- [ ] HAM10000 (dermoskopik + histopatolojik etiketler)
- [ ] PH2 dataset (expert annotations)
- [ ] Derm7pt (7-point checklist)

**Kalite Kontrol**:

- [ ] Multi-expert consensus (en az 2 dermatolog onayı)
- [ ] Histopatolojik doğrulama (altın standart)
- [ ] Metadata tamamlığı (yaş, cinsiyet, lokasyon, Fitzpatrick skin type)
- [ ] Görüntü kalitesi filtreleme (blur, low resolution eleme)

**Target**: 5,000-10,000 yüksek kaliteli, expert-verified görüntü

**Teslim**: Küratöre edilmiş etiketli dataset + kalite raporu

**Görev 3.2: Linear Probing (LP)** (2 hafta)

Intuitor ile öğrenilen özelliklerin kalitesini değerlendirme.

```python
# Tüm modeli dondur, sadece son katmanı eğit
model = load_intuitor_model(checkpoint)
model.eval()

# Donmuş özellik çıkarıcı
for param in model.parameters():
    param.requires_grad = False

# Yeni linear classifier
classifier = nn.Linear(model.hidden_dim, num_classes)

# Sadece classifier eğit
optimizer = Adam(classifier.parameters(), lr=1e-3)
for epoch in range(50):
    for images, labels in labeled_dataloader:
        features = model.extract_features(images)  # Donmuş
        logits = classifier(features)
        loss = CrossEntropyLoss()(logits, labels)
        loss.backward()
        optimizer.step()
```

**Metrikler**:

- [ ] Accuracy, Precision, Recall, F1
- [ ] AUC-ROC, AUC-PR
- [ ] Sınıf bazında performans
- [ ] Confusion matrix

**Başarı Kriteri**: LP accuracy > Intuitor öncesi model

**Teslim**: Linear probing sonuçları + feature quality raporu

**Görev 3.3: Full Fine-Tuning (FT)** (3-4 hafta)

```python
# Tüm modeli çöz (veya son N katmanı)
model = load_intuitor_model(checkpoint)

# Çok düşük learning rate
optimizer = Adam([
    {'params': model.encoder.parameters(), 'lr': 1e-6},  # Backbone
    {'params': model.classifier.parameters(), 'lr': 1e-4}  # Head
])

# Gradual unfreezing (opsiyonel)
# Epoch 1-5: Sadece head
# Epoch 6-10: Son 2 katman
# Epoch 11+: Tüm model

for epoch in range(30):
    for images, labels in labeled_dataloader:
        logits = model(images)
        loss = CrossEntropyLoss()(logits, labels)
        loss.backward()
        optimizer.step()
  
    # Early stopping
    val_loss = validate(model, val_loader)
    if val_loss > best_val_loss:
        patience -= 1
        if patience == 0:
            break
```

**Stratejiler**:

- [ ] LP-FT (Linear Probe → Fine-Tune) iki aşamalı yaklaşım
- [ ] Gradual unfreezing
- [ ] Differential learning rates
- [ ] Weight decay, dropout regularization
- [ ] Data augmentation (devam)

**Teslim**: Fine-tuned model + performans karşılaştırma raporu

**Görev 3.4: Kalibrasyon** (3-4 hafta)

Model çıktılarının gerçek olasılıklara karşılık gelmesini sağlama.

**Problem**: %90 güvenle "melanoma" dedi, ama sadece %60'ı gerçekten melanoma!

**Çözüm 1: Temperature Scaling**

```python
# Validation set üzerinde optimal T bul
class TemperatureScaling(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))
  
    def forward(self, logits):
        return logits / self.temperature

# Optimize T
temp_model = TemperatureScaling()
optimizer = LBFGS([temp_model.temperature], lr=0.01, max_iter=50)

def eval():
    optimizer.zero_grad()
    scaled_logits = temp_model(logits_val)
    loss = nn.CrossEntropyLoss()(scaled_logits, labels_val)
    loss.backward()
    return loss

optimizer.step(eval)
print(f"Optimal temperature: {temp_model.temperature.item()}")
```

**Çözüm 2: Platt Scaling / Isotonic Regression**

```python
from sklearn.calibration import CalibratedClassifierCV

# Val set üzerinde kalibrasyon
calibrated_model = CalibratedClassifierCV(
    model, method='sigmoid', cv='prefit'
)
calibrated_model.fit(X_val, y_val)
```

**Metrik: Expected Calibration Error (ECE)**

```python
def compute_ece(predictions, labels, n_bins=10):
    """
    Düşük ECE = iyi kalibre edilmiş model
    ECE = 0 ideal
    """
    confidences = predictions.max(dim=1).values
    predictions = predictions.argmax(dim=1)
    accuracies = (predictions == labels).float()
  
    ece = 0
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
  
    for i in range(n_bins):
        lower = bin_boundaries[i]
        upper = bin_boundaries[i + 1]
        in_bin = (confidences > lower) & (confidences <= upper)
      
        if in_bin.sum() > 0:
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            ece += (avg_confidence - avg_accuracy).abs() * in_bin.float().mean()
  
    return ece
```

**Checklist**:

- [ ] Temperature scaling implementation
- [ ] Platt scaling comparison
- [ ] ECE hesaplama ve raporlama
- [ ] Reliability diagram (calibration curve)
- [ ] Sınıf bazında kalibrasyon

**Başarı Kriteri**: ECE < 0.05

**Teslim**: Kalibre edilmiş model + ECE raporu

**Görev 3.5: Algoritmik Adalet ve FST Debiasing** (4-5 hafta)

**Problem**: Cilt tonu (Fitzpatrick Skin Type) bazlı performans eşitsizliği

**Veri Analizi**:

- [ ] FST dağılımı (I-II: açık, III-IV: orta, V-VI: koyu)
- [ ] Her FST grubu için performans metrikleri
- [ ] Örnek:
  ```
  FST I-II:  Accuracy 88%, AUC 0.95
  FST III-IV: Accuracy 82%, AUC 0.91
  FST V-VI:  Accuracy 71%, AUC 0.83  ← Problem!
  ```

**Strateji 1: Certainty-Guided Debiasing**

```python
# Intuitor'un avantajı: Düşük certainty → Daha fazla öğren
fst_certainties = {}
for fst_group in ['I-II', 'III-IV', 'V-VI']:
    images = dataset.get_by_fst(fst_group)
    certainties = [model.certainty(img) for img in images]
    fst_certainties[fst_group] = np.mean(certainties)

# FST V-VI'da düşükse → Daha fazla örnekle ağırlıklandır
if fst_certainties['V-VI'] < threshold:
    # Intuitor döngüsünde bu gruptan daha çok sample al
    increase_sampling_weight(fst='V-VI', factor=2.0)
```

**Strateji 2: Group-Balanced Training**

```python
# Her batch'te FST gruplarından dengeli örnekleme
class FSTBalancedSampler:
    def __init__(self, dataset):
        self.fst_indices = {
            'I-II': dataset.get_indices_by_fst('I-II'),
            'III-IV': dataset.get_indices_by_fst('III-IV'),
            'V-VI': dataset.get_indices_by_fst('V-VI'),
        }
  
    def sample(self, batch_size):
        # Her gruptan batch_size//3 örnek
        samples_per_group = batch_size // 3
        batch = []
        for indices in self.fst_indices.values():
            batch.extend(random.sample(indices, samples_per_group))
        return batch
```

**Strateji 3: Adversarial Debiasing**

```python
# Model FST'yi tahmin edememeli (invariant features)
class AdversarialDebiasing(nn.Module):
    def __init__(self, model):
        self.encoder = model.encoder
        self.classifier = model.classifier  # Melanoma vs Benign
        self.fst_discriminator = nn.Linear(hidden_dim, 3)  # FST I-II, III-IV, V-VI
  
    def forward(self, images, labels, fst_labels):
        features = self.encoder(images)
      
        # Main task loss
        logits = self.classifier(features)
        loss_main = CrossEntropyLoss()(logits, labels)
      
        # Adversarial FST prediction (ters gradyan!)
        fst_logits = self.fst_discriminator(features.detach())
        loss_fst = -CrossEntropyLoss()(fst_logits, fst_labels)  # Minimize → Features FST'yi leak etmesin
      
        return loss_main + 0.1 * loss_fst
```

**Checklist**:

- [ ] Fitzpatrick17k dataset entegrasyonu
- [ ] FST-stratified evaluation
- [ ] Certainty-guided FST sampling
- [ ] Group-balanced training
- [ ] Adversarial debiasing (opsiyonel)
- [ ] Fairness metrics: Demographic parity, Equal opportunity

**Teslim**: Fairness audit raporu + debiasing model

---

## 5. Teknik Gereksinimler

### 5.1 Donanım

**Minimum (Proof of Concept)**:

- GPU: 1x NVIDIA A100 (40GB) veya V100 (32GB)
- CPU: 16+ cores
- RAM: 64 GB
- Disk: 2 TB SSD

**Önerilen (Full Training)**:

- GPU: 4-8x NVIDIA A100 (80GB)
- CPU: 64+ cores
- RAM: 256 GB
- Disk: 10 TB NVMe SSD
- Network: InfiniBand (multi-node için)

**Cloud Seçenekleri**:

- **Google Cloud**: a3-highgpu-8g (8x A100) → ~$30/saat
- **AWS**: p4d.24xlarge (8x A100) → ~$32/saat
- **Azure**: NC96ads_A100_v4 (8x A100) → ~$27/saat
- **Lambda Labs**: 8x A100 → ~$10/saat (en ucuz!)

**Maliyet Tahmini** (6 ay intensive training):

- SSL pre-training: 200 GPU-hours → $2,000
- Intuitor iterations: 1,000 GPU-hours → $10,000
- Fine-tuning: 100 GPU-hours → $1,000
- Experiments: 200 GPU-hours → $2,000
- **Toplam**: ~$15,000

### 5.2 Yazılım

**Core Libraries**:

```bash
# PyTorch Ecosystem
torch==2.6.0
torchvision==0.21.0
timm==1.0.0  # Vision Transformers
transformers==4.50.0

# VERL Dependencies
verl==0.5.0
vllm==0.8.4
flash-attn==2.7.4

# Training Utilities
accelerate==1.2.0
deepspeed==0.15.0
wandb==0.18.0

# Data Processing
albumentations==1.4.0
opencv-python==4.10.0
pillow==11.0.0
pydicom==2.4.0  # Medical imaging

# Scientific Computing
numpy==1.26.0
pandas==2.2.0
scikit-learn==1.5.0
scipy==1.14.0

# Visualization
matplotlib==3.9.0
seaborn==0.13.0
plotly==5.24.0

# Medical Imaging Specific
monai==1.4.0  # Medical imaging toolkit
SimpleITK==2.4.0
nibabel==5.2.0

# Fairness & Calibration
fairlearn==0.10.0
netcal==1.3.0
```

**Environment Setup**:

```bash
# Docker container (önerilen)
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel

# CUDA optimizations
ENV CUDA_HOME=/usr/local/cuda
ENV TORCH_CUDA_ARCH_LIST="8.0;9.0"  # A100, H100

# Install dependencies
RUN pip install -r requirements.txt

# Setup VERL
RUN git clone https://github.com/volcengine/verl.git
RUN cd verl && pip install -e .
```

---

## 6. Veri Stratejisi

### 6.1 Veri Kaynakları

**Etiketlenmemiş Veri** (SSL için):

| Dataset                  | Görüntü Sayısı | Tip         | Kullanım        |
| ------------------------ | ------------------- | ----------- | ---------------- |
| ISIC Archive (2016-2024) | ~150,000            | Dermoskopik | SSL pre-training |
| HAM10000                 | 10,015              | Dermoskopik | SSL + Validation |
| BCN20000                 | 19,424              | Dermoskopik | SSL              |
| DermNet                  | 23,000              | Clinical    | SSL (optional)   |
| **TOPLAM**         | **~200,000**  | -           | -                |

**Etiketli Veri** (Fine-tuning için):

| Dataset             | Görüntü        | Etiket Kalitesi                          | Kullanım   |
| ------------------- | ----------------- | ---------------------------------------- | ----------- |
| ISIC 2024 Challenge | 10,000            | ⭐⭐⭐⭐⭐ (Histopathology-verified)     | Fine-tuning |
| HAM10000            | 10,015            | ⭐⭐⭐⭐ (Expert consensus)              | Fine-tuning |
| PH2                 | 200               | ⭐⭐⭐⭐⭐ (Dermoscopy + Histopathology) | Validation  |
| Derm7pt             | 2,000             | ⭐⭐⭐⭐ (7-point checklist)             | Validation  |
| **TOPLAM**    | **~22,000** | -                                        | -           |

**Fairness Veri**:

| Dataset        | Görüntü | FST Bilgisi   | Kullanım                       |
| -------------- | ---------- | ------------- | ------------------------------- |
| Fitzpatrick17k | 16,577     | ✅ FST labels | Fairness evaluation + Debiasing |
| DDI            | 656        | ✅ FST labels | Fairness validation             |

### 6.2 Veri Augmentation

**SSL Augmentations** (DINO için):

```python
from albumentations import *

ssl_transform = Compose([
    # Spatial
    RandomResizedCrop(224, scale=(0.4, 1.0)),  # Multi-crop
    HorizontalFlip(p=0.5),
    VerticalFlip(p=0.5),
    Rotate(limit=180, p=0.5),
  
    # Color (Dikkatli! Melanomda renk önemli)
    ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8),
  
    # Blur & Noise
    GaussianBlur(blur_limit=(3, 7), p=0.5),
    GaussNoise(var_limit=(10.0, 50.0), p=0.3),
  
    # Normalization
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

**Fine-tuning Augmentations** (Daha konservatif):

```python
finetune_transform = Compose([
    Resize(256),
    CenterCrop(224),
    HorizontalFlip(p=0.5),
    Rotate(limit=20, p=0.3),  # Daha az rotasyon
    ColorJitter(brightness=0.2, contrast=0.2, p=0.5),  # Daha az color jitter
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

### 6.3 Veri Versiyonlama

**DVC (Data Version Control)** kullanımı:

```bash
# Initialize DVC
dvc init

# Add datasets
dvc add data/isic_archive
dvc add data/ham10000
dvc add data/fitzpatrick17k

# Push to remote storage (S3, Google Cloud Storage, etc.)
dvc remote add -d myremote s3://my-skin-cancer-data
dvc push

# Later, reproduce with exact data version
dvc pull
```

---

## 7. Zaman Çizelgesi

### Gantt Chart (18 Ay Özet)

```
┌─────────────────────────────────────────────────────────────────────┐
│ AŞAMA I: SSL Pre-training (Ay 1-6)                                  │
├─────────────────────────────────────────────────────────────────────┤
│ Ay 1   : Veri Toplama, ViT Seçimi                                   │
│ Ay 2-3 : SSL (DINO) Implementasyonu                                 │
│ Ay 4-5 : SSL Eğitimi (100-300 epoch)                                │
│ Ay 6   : SSL Model Değerlendirmesi                                  │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│ AŞAMA II: Intuitor Döngüsü (Ay 7-16)                                │
├─────────────────────────────────────────────────────────────────────┤
│ Ay 7-8 : Öz-Kesinlik Metrik Tasarımı                                │
│ Ay 9-10: Intuitor Döngüsü Implementasyonu                           │
│ Ay 11-12: VERL Entegrasyonu                                         │
│ Ay 13-14: Confirmation Bias Azaltma                                 │
│ Ay 15-16: Iteratif Eğitim (10 iterations)                           │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│ AŞAMA III: Fine-tuning & Kalibrasyon (Ay 17-22)                     │
├─────────────────────────────────────────────────────────────────────┤
│ Ay 17-18: Etiketli Veri Küratörlüğü, Linear Probing                 │
│ Ay 19-20: Full Fine-tuning, Kalibrasyon                             │
│ Ay 21-22: Fairness Debiasing, Klinik Validasyon                     │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│ AŞAMA IV: Deployment & Yayın (Ay 23-24)                             │
├─────────────────────────────────────────────────────────────────────┤
│ Ay 23  : Model Deployment, Web Arayüzü Entegrasyonu                 │
│ Ay 24  : Paper Yazımı, Open-source Release                          │
└─────────────────────────────────────────────────────────────────────┘
```

### Detaylı Haftalık Breakdown (İlk 6 Ay)

**Ay 1: Hazırlık**

- Hafta 1-2: ISIC/HAM10000/Fitzpatrick17k indirme ve ön işleme
- Hafta 3: ViT alternatifleri araştırma ve benchmark
- Hafta 4: ViT-Small seçimi ve initial setup

**Ay 2: SSL Implementasyon**

- Hafta 1-2: DINO codebase fork, adaptation
- Hafta 3: Augmentation pipeline test
- Hafta 4: Pilot training (1000 görüntü, 10 epoch)

**Ay 3: SSL Pilot Eğitim**

- Hafta 1-4: İlk SSL eğitimi (10k görüntü, 100 epoch)
- Hiperparametre tuning
- Preliminary evaluation

**Ay 4-5: Full SSL Eğitim**

- 200k görüntü, 300 epoch
- Multi-GPU distributed training
- Checkpoint'leri wandb'ye kaydetme

**Ay 6: SSL Evaluation**

- Linear probing
- Feature visualization
- Benchmark karşılaştırmaları
- Rapor yazımı

---

## 8. Risk Analizi ve Azaltma Stratejileri

| Risk                                       | Olasılık | Etki    | Azaltma Stratejisi                                                                                             |
| ------------------------------------------ | ---------- | ------- | -------------------------------------------------------------------------------------------------------------- |
| **Veri yetersizliği**               | Orta       | Yüksek | - Çoklu dataset birleştirme`<br>`- Synthetic data generation (StyleGAN)`<br>`- Transfer learning         |
| **SSL başarısız**                 | Düşük   | Yüksek | - ImageNet pre-trained fallback`<br>`- Supervised baseline hazır tut`<br>`- Alternatif SSL (MAE, SimCLR)  |
| **Intuitor confirmation bias**       | Yüksek    | Orta    | - Momentum teacher`<br>`- Dynamic thresholding`<br>`- Oracle validation (küçük labeled set)             |
| **Long-tail sınıflar hala zayıf** | Orta       | Yüksek | - Oversampling`<br>`- Synthetic minority samples (SMOTE)`<br>`- External dataset augmentation              |
| **Fairness (FST bias)**              | Yüksek    | Yüksek | - Fitzpatrick17k entegre`<br>`- Group-balanced training`<br>`- Adversarial debiasing                       |
| **Kalibrasyon kötü (ECE yüksek)** | Orta       | Orta    | - Temperature scaling`<br>`- Platt scaling`<br>`- Ensemble models                                          |
| **Compute yetersiz**                 | Düşük   | Yüksek | - Cloud GPU (Lambda Labs)`<br>`- Model size küçült (ViT-Small → ViT-Tiny)`<br>`- Gradient accumulation |
| **Klinik validasyon kabul edilmez**  | Orta       | Kritik  | - Dermatolog collaboration baştan beri`<br>`- Prospective study design`<br>`- Explainability (Grad-CAM)   |

---

## 9. Başarı Metrikleri

### 9.1 Teknik Metrikler

**SSL Başarısı** (Aşama I):

- [ ] Linear probing accuracy > 75%
- [ ] k-NN classification accuracy > 70%
- [ ] Feature separability (t-SNE) görsel olarak iyi

**Intuitor Başarısı** (Aşama II):

- [ ] Iteration 1 → 10 arası consistent improvement
- [ ] Pseudo-label accuracy > 80%
- [ ] Long-tail sınıflarda +10% F1 improvement
- [ ] Certainty score'ların ground truth ile korelasyon > 0.6

**Fine-tuning Başarısı** (Aşama III):

- [ ] Test accuracy > 85% (current: 82.31%)
- [ ] AUC > 0.93 (current: 0.9233)
- [ ] Precision > 60% (current: 47.51% ← düşük!)
- [ ] Recall > 85% (current: 85.95%)
- [ ] F1-score > 70% (current: 61.19%)

**Kalibrasyon**:

- [ ] ECE < 0.05
- [ ] Reliability diagram linear

**Fairness**:

- [ ] FST I-II vs V-VI accuracy gap < 5%
- [ ] Demographic parity ratio > 0.9

### 9.2 Klinik Metrikler

**Sensitivity (True Positive Rate)**:

- Hedef: > 90% (melanoma vakalarını kaçırmama!)
- Mevcut: 85.95%

**Specificity (True Negative Rate)**:

- Hedef: > 85% (gereksiz biyopsi azaltma)
- Mevcut: 81.61%

**Positive Predictive Value (Precision)**:

- Hedef: > 60%
- Mevcut: 47.51% ← **En büyük iyileşme alanı!**

**Negative Predictive Value**:

- Hedef: > 95% (benign dedi ise gerçekten benign olmalı)

### 9.3 Karşılaştırma Benchmarkları

| Model                                | Accuracy | AUC    | Precision | Recall | F1     |
| ------------------------------------ | -------- | ------ | --------- | ------ | ------ |
| **Mevcut CNN**                 | 82.31%   | 0.9233 | 47.51%    | 85.95% | 61.19% |
| **Hedef (Intuitor)**           | >85%     | >0.93  | >60%      | >85%   | >70%   |
| Esteva et al. (2017) - Nature        | ~91%     | -      | -         | -      | -      |
| Haenssle et al. (2018)               | -        | 0.86   | -         | 86.6%  | -      |
| **SOTA** (ISIC 2024 Challenge) | ~92%     | ~0.97  | -         | -      | -      |

**Hedef**: Mevcut modelden +5-10% iyileşme, SOTA'ya yaklaşma

---

## 10. Kaynaklar ve Bütçe

### 10.1 İnsan Kaynakları

**Core Team**:

- 1x ML Research Engineer (full-time) → Aşama I & II
- 1x Computer Vision Specialist (part-time) → SSL & ViT
- 1x Medical AI Consultant (consulting) → Klinik validasyon
- 1x Dermatologist (advisory) → Domain expertise

**Opsiyonel**:

- 1x Data Engineer → Veri pipeline optimizasyonu
- 1x DevOps Engineer → Deployment

### 10.2 Bütçe Tahmini (18 Ay)

| Kategori                             | Maliyet (USD)       | Açıklama                         |
| ------------------------------------ | ------------------- | ---------------------------------- |
| **Cloud GPU**                  | $15,000             | Lambda Labs 8xA100, ~1500 GPU-saat |
| **Data Storage**               | $1,000              | S3 / Google Cloud Storage, 10TB    |
| **Software Licenses**          | $500                | Wandb Pro, GitHub Copilot          |
| **Dataset Licenses**           | $2,000              | Proprietary datasets (varsa)       |
| **Human Resources**            | $80,000             | Research engineer 18 ay            |
| **Dermatologist Consultation** | $5,000              | Expert review, validasyon          |
| **Conference Travel**          | $3,000              | MICCAI, CVPR presentation          |
| **Publikasyon Fees**           | $2,000              | Open access journal                |
| **Contingency (10%)**          | $10,850             | Beklenmedik masraflar              |
| **TOPLAM**                     | **~$120,000** |                                    |

**Cost Optimization**:

- Academic GPU grants (NSF, NIH)
- Open-source dataset kullanımı
- Pre-trained model başlangıcı (ImageNet)

### 10.3 Açık Kaynak Kaynaklar

**Code Repositories**:

- [Intuitor Official](https://github.com/sunblaze-ucb/Intuitor)
- [VERL](https://github.com/volcengine/verl)
- [DINO](https://github.com/facebookresearch/dino)
- [Timm (ViT)](https://github.com/huggingface/pytorch-image-models)

**Datasets** (Open Access):

- [ISIC Archive](https://www.isic-archive.com/)
- [HAM10000](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
- [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k)

**Papers**:

- Intuitor: [arXiv:2505.19590](https://arxiv.org/abs/2505.19590)
- DINO: [arXiv:2104.14294](https://arxiv.org/abs/2104.14294)
- Long-tail Medical Imaging: [arXiv:2307.04136](https://arxiv.org/abs/2307.04136)

---

## 11. Sonraki Adımlar (İlk 4 Hafta)

### Hafta 1: Environment Setup

- [ ] GPU instance kiralama (Lambda Labs / Google Cloud)
- [ ] Docker environment kurulumu
- [ ] Intuitor repo clone ve test
- [ ] VERL install ve hello-world eğitimi

### Hafta 2: Veri Pipeline

- [ ] ISIC 2024 full archive indirme
- [ ] HAM10000 download
- [ ] Fitzpatrick17k download
- [ ] Veri preprocessing scripti yazma
- [ ] DVC setup

### Hafta 3: ViT Baseline

- [ ] Timm library ile ViT-Small yükleme
- [ ] Random init vs ImageNet pre-trained karşılaştırma
- [ ] Küçük supervised baseline (1000 görüntü)
- [ ] Baseline metrics: Accuracy, AUC, F1

### Hafta 4: SSL Pilot

- [ ] DINO fork ve adaptation
- [ ] 1000 görüntü, 10 epoch pilot training
- [ ] Loss convergence kontrolü
- [ ] Attention map visualization
- [ ] Rapor: "SSL Pilot Results"

---

## 12. İlerleme Takibi

### Wandb Dashboard KPIs

**SSL Eğitimi**:

- Loss curve (convergence)
- Learning rate schedule
- Feature clustering (t-SNE her 10 epoch)
- Attention maps (sample images)

**Intuitor Döngüsü**:

- Iteration-wise accuracy/F1
- Pseudo-label accuracy (oracle ile)
- Certainty score distribution (histogram)
- Class-wise performance (heatmap)
- Long-tail improvement (line chart)

**Fine-tuning**:

- Train/Val loss
- Accuracy, Precision, Recall, F1, AUC
- Confusion matrix
- ECE score
- FST-stratified metrics

### GitHub Milestones

- [ ] **Milestone 1**: SSL Pre-training Complete (Ay 6)
- [ ] **Milestone 2**: Intuitor Metrics Implemented (Ay 8)
- [ ] **Milestone 3**: First Intuitor Iteration Success (Ay 10)
- [ ] **Milestone 4**: 10 Iterations Complete (Ay 16)
- [ ] **Milestone 5**: Fine-tuned Model Deployed (Ay 22)
- [ ] **Milestone 6**: Paper Submission (Ay 24)

### Weekly Standups

**Format**:

1. Bu hafta tamamlananlar
2. Karşılaşılan sorunlar ve çözümler
3. Gelecek hafta planı
4. Bloke eden konular (varsa)

---

## 13. Publikasyon Stratejisi

### Target Venues

**Konferanslar** (Öncelik sırasıyla):

1. **MICCAI** (Medical Image Computing) - Deadline: Mart
2. **CVPR** (Computer Vision) - Deadline: Kasım
3. **ICCV** (Computer Vision) - Deadline: Mart
4. **MIDL** (Medical Imaging with Deep Learning) - Deadline: Ocak

**Dergiler**:

1. **Medical Image Analysis** (IF: 10.9)
2. **IEEE TMI** (Transactions on Medical Imaging, IF: 10.6)
3. **Nature Scientific Reports** (IF: 4.6, open access)

### Paper Outline

**Başlık**: "Self-Certainty Driven Learning for Skin Cancer Detection: Adapting Reinforcement Learning from Internal Feedback to Medical Imaging"

**Abstract** (250 kelime):

- Problem: Veri kıtlığı, long-tail, klinik güven
- Yöntem: Intuitor paradigması → Görsel modellere adaptasyon
- Katkılar: Öz-kesinlik metrikleri, RLIF training loop
- Sonuçlar: +X% accuracy, long-tail improvement, fairness

**Sections**:

1. Introduction
2. Related Work (SSL, RLIF, Medical Imaging)
3. Method
   - 3.1 Self-Supervised Pre-training (DINO)
   - 3.2 Self-Certainty for Vision (4 metric alternatives)
   - 3.3 Intuitor Training Loop
   - 3.4 Bias Mitigation Strategies
4. Experiments
   - 4.1 Datasets
   - 4.2 Implementation Details
   - 4.3 Ablation Studies
   - 4.4 Comparison to SOTA
   - 4.5 Fairness Evaluation
5. Discussion
6. Conclusion

**Hedef Sayfa**: 10-12 sayfa + appendix

---

## 14. Açık Kaynak ve Topluluk

### GitHub Repository Structure

```
skin-cancer-intuitor/
├── README.md
├── LICENSE (Apache 2.0)
├── CITATION.cff
├── requirements.txt
├── environment.yml
├── docker/
│   └── Dockerfile
├── data/
│   ├── download_isic.sh
│   ├── download_ham10000.sh
│   └── preprocess.py
├── models/
│   ├── vit.py
│   ├── ssl_dino.py
│   └── intuitor_vision.py
├── metrics/
│   └── self_certainty.py
├── training/
│   ├── ssl_train.py
│   ├── intuitor_train.py
│   └── finetune.py
├── evaluation/
│   ├── evaluate.py
│   ├── calibration.py
│   └── fairness.py
├── configs/
│   ├── ssl_config.yaml
│   ├── intuitor_config.yaml
│   └── finetune_config.yaml
├── scripts/
│   ├── run_ssl.sh
│   ├── run_intuitor.sh
│   └── run_eval.sh
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_ssl_analysis.ipynb
│   └── 03_intuitor_results.ipynb
├── docs/
│   ├── installation.md
│   ├── quickstart.md
│   ├── ssl_guide.md
│   └── intuitor_guide.md
└── tests/
    ├── test_metrics.py
    ├── test_models.py
    └── test_training.py
```

### Hugging Face Model Hub

**Model Release Plan**:

1. `skin-cancer-intuitor/vit-small-ssl` (SSL pre-trained)
2. `skin-cancer-intuitor/vit-small-intuitor-iter5` (Mid-training)
3. `skin-cancer-intuitor/vit-small-intuitor-final` (Best model)
4. `skin-cancer-intuitor/vit-small-finetuned` (Clinical deployment)

**Model Card İçeriği**:

- Model description
- Intended use (karar destek, NOT tanı!)
- Training data
- Evaluation metrics
- Limitations
- Bias & fairness
- Ethical considerations

---

## 15. Etik ve Düzenleyici Hususlar

### IRB (Institutional Review Board)

**Gereksinim**: İnsan denekler (hastalar) üzerinde prospective çalışma varsa IRB onayı şart.

**Mevcut Proje**: Retrospective dataset kullanımı → IRB gerekmiyor (genellikle)

**Ancak**:

- Klinik validasyon planlanıyorsa → IRB başvurusu gerekli
- Hasta consent formları
- Data privacy plan (HIPAA, GDPR, KVKK)

### Tıbbi Cihaz Statüsü

**FDA (ABD)** / **CE (AB)** / **Turkish FDA (Türkiye)**:

- Diagnostic AI = Class II/III Medical Device
- Bu proje: **Araştırma amaçlı, klinik kullanım dışı**
- Ticari kullanım için: Regulatory approval süreci (12-24 ay)

### Etik İlkeler

1. **Beneficence**: Hastaya yarar sağlama

   - Erken melanoma tespiti → Hayat kurtarır
2. **Non-maleficence**: Zarar vermeme

   - False positive → Gereksiz biyopsi (minimal zarar)
   - False negative → Geç teşhis (ciddi zarar!) → **Yüksek recall kritik!**
3. **Autonomy**: Hasta özerkliği

   - Karar hekime ve hastaya ait
   - AI sadece destek aracı
4. **Justice**: Adalet

   - Fitzpatrick skin type fairness
   - Tüm demografik gruplara eşit hizmet

---

## 16. Uzun Vadeli Vizyon

### v2.0 (12-18 Ay Sonra)

- [ ] Multi-class classification (7-8 cilt kanseri tipi)
- [ ] Metadata integration (yaş, cinsiyet, lokasyon, family history)
- [ ] Multi-modal fusion (dermoskopi + klinik görüntü)
- [ ] Temporal tracking (aynı lezyonun zamanla değişimi)

### v3.0 (24+ Ay)

- [ ] Mobile app deployment (iOS/Android)
- [ ] Telediagnosis platform
- [ ] Multi-center clinical validation
- [ ] Regulatory approval (CE, FDA)

### Araştırma Genişlemesi

- **RLIF for Other Medical Imaging**:

  - Radyoloji (CT, MRI)
  - Patoloji (whole slide imaging)
  - Oftalmoloji (retina imaging)
- **Generalized Medical RLIF Framework**:

  - Domain-agnostic self-certainty toolkit
  - Medical vision foundation model

---

## 17. Sonuç ve İletişim

Bu iş planı, **Intuitor paradigmasının cilt kanseri tespitine adaptasyonu** için kapsamlı bir yol haritası sunmaktadır. 18-24 ay süresince, 3 aşamalı bir yaklaşımla (SSL → Intuitor → Fine-tuning), veri kıtlığı, sınıf dengesizliği ve klinik güven sorunlarını çözmeyi hedeflemekteyiz.

### Temel Katkılar

1. **İlk RLIF tabanlı tıbbi görüntüleme uygulaması**
2. **Vision modeller için öz-kesinlik metrikleri**
3. **Uzun kuyruk problemine yeni çözüm**
4. **Fairness-aware medical AI**

### İletişim

**Proje Sahibi**: Sıya Aksareş
**GitHub**: [Repo Link]
**Email**: [Email]

**Danışman İletişim**: TBD
**Dermatolog İşbirliği**: TBD

---

## Ekler

### Ek A: Ayrıntılı Hiperparametre Tabloları

[Ayrı dokümanda: `HYPERPARAMETERS.md`]

### Ek B: Kod Örnekleri

[Ayrı dokümanda: `CODE_EXAMPLES.md`]

### Ek C: Veri Setleri Detaylı Analiz

[Ayrı dokümanda: `DATASET_ANALYSIS.md`]

### Ek D: Literatür Tarama

[Ayrı dokümanda: `LITERATURE_REVIEW.md`]

---

**Son Güncelleme**: 21 Ekim 2025
**Versiyon**: 1.0
**Durum**: 🟡 Planlama Aşaması

---

**Made with ❤️ for advancing medical AI through self-learning systems**

🏥 **Cilt kanseri erken tespiti hayat kurtarır!**
