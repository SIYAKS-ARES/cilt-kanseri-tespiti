"""
Melanoma Tespit Sistemi - Model Handler
PyTorch model yükleme, preprocessing ve inference işlemleri
"""

import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Dict, Optional, Tuple
from pathlib import Path
import time
import logging

# Logging ayarları
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    """
    Optimal device seçimi yapar.
    Öncelik: MPS (Apple Silicon) > CUDA (NVIDIA) > CPU
    """
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        logger.info("🚀 MPS (Apple Silicon) device kullanılıyor")
        return torch.device('mps')
    elif torch.cuda.is_available():
        logger.info("🚀 CUDA (NVIDIA GPU) device kullanılıyor")
        return torch.device('cuda')
    else:
        logger.info("💻 CPU device kullanılıyor")
        return torch.device('cpu')


class MelanomaClassifier:
    """
    Melanoma sınıflandırma modeli wrapper sınıfı.
    PyTorch modelini yükler, preprocessing yapar ve inference çalıştırır.
    """
    
    def __init__(
        self,
        model_path: str,
        device: Optional[torch.device] = None,
        confidence_threshold: float = 0.5
    ):
        """
        Args:
            model_path: Model checkpoint dosyasının yolu
            device: Kullanılacak device (None ise otomatik seçim)
            confidence_threshold: Tahmin için minimum güven eşiği
        """
        self.model_path = model_path
        self.device = device or get_device()
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.class_names = ['benign', 'melanoma']
        
        # Image normalization (ImageNet stats)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),  # Model input size
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Modeli yükle
        self._load_model()
    
    def _load_model(self):
        """Model checkpoint'ini yükler ve eval moduna alır."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model dosyası bulunamadı: {self.model_path}\n"
                f"Lütfen modeli şu konuma kopyalayın: {self.model_path}"
            )
        
        logger.info(f"📦 Model yükleniyor: {self.model_path}")
        
        try:
            # PyTorch 2.6+ için güvenli yükleme denemesi (weights_only=True)
            try:
                # numpy scalar türlerini güvenli allowlist'e ekle
                torch.serialization.add_safe_globals([np.core.multiarray.scalar])
            except Exception:
                pass

            try:
                checkpoint = torch.load(
                    self.model_path,
                    map_location=self.device,
                    weights_only=True
                )
            except TypeError:
                # weights_only parametresi eski sürümlerde yok
                checkpoint = torch.load(
                    self.model_path,
                    map_location=self.device
                )

            # Model mimarisini belirle ve yükle
            self.model = self._build_model_architecture(checkpoint)

            # Eval moduna al (dropout, batch norm için)
            self.model.eval()

            logger.info(f"✅ Model başarıyla yüklendi ve {self.device} device'a taşındı")

        except Exception as e:
            logger.warning(f"⚠️ Güvenli yükleme başarısız: {e}. Güvenilir dosya ise fallback denenecek.")
            try:
                # Güvenilir dosya varsayılarak weights_only=False ile yükle
                checkpoint = torch.load(
                    self.model_path,
                    map_location=self.device,
                    weights_only=False
                )
                self.model = self._build_model_architecture(checkpoint)
                self.model.eval()
                logger.info(f"✅ Model fallback ile yüklendi ve {self.device} device'a taşındı")
            except TypeError:
                # Eski torch: weights_only argümanı yoktur
                checkpoint = torch.load(
                    self.model_path,
                    map_location=self.device
                )
                self.model = self._build_model_architecture(checkpoint)
                self.model.eval()
                logger.info(f"✅ Model fallback (eski torch) ile yüklendi ve {self.device} device'a taşındı")
            except Exception as e2:
                logger.error(f"❌ Model yükleme hatası (fallback): {e2}")
                raise RuntimeError(f"Model yüklenemedi: {e2}")
    
    def _build_model_architecture(self, checkpoint: Dict) -> nn.Module:
        """
        Checkpoint'ten model mimarisini çıkarır veya yeniden oluşturur.
        
        Not: Bu fonksiyon model eğitiminde kullanılan mimariye bağlıdır.
        Eğer model ResNet, EfficientNet vs. gibi bilinen bir mimari ise,
        onu yeniden oluşturup ağırlıkları yükleriz.
        """
        # Önce state_dict'i kontrol et
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            # Checkpoint'in kendisi state_dict olabilir
            state_dict = checkpoint
        
        # Model mimarisini tahmin et
        # Bu kısım gerçek model mimarisine göre ayarlanmalı
        
        # Örnek: ResNet tabanlı model
        try:
            from torchvision.models import resnet50
            model = resnet50(pretrained=False)
            # Son katmanı binary classification için değiştir
            num_features = model.fc.in_features
            model.fc = nn.Linear(num_features, 2)  # 2 class: benign, melanoma
            
            # State dict'i yükle
            model.load_state_dict(state_dict, strict=False)
            model = model.to(self.device)
            
            logger.info("📐 ResNet50 mimarisi kullanılıyor")
            return model
            
        except Exception as e:
            logger.warning(f"⚠️ ResNet50 yükleme hatası: {e}")
            
            # Alternatif: EfficientNet
            try:
                from torchvision.models import efficientnet_b0
                model = efficientnet_b0(pretrained=False)
                num_features = model.classifier[1].in_features
                model.classifier[1] = nn.Linear(num_features, 2)
                
                model.load_state_dict(state_dict, strict=False)
                model = model.to(self.device)
                
                logger.info("📐 EfficientNet-B0 mimarisi kullanılıyor")
                return model
                
            except Exception as e2:
                logger.error(f"❌ Model mimarisi belirlenemedi: {e2}")
                raise RuntimeError(
                    "Model mimarisi tanımlanamadı. Lütfen model eğitiminde "
                    "kullanılan mimariyi belirtin."
                )
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        Görüntüyü model input formatına dönüştürür.
        
        Args:
            image_path: Görüntü dosyasının yolu
            
        Returns:
            Preprocessed tensor (1, 3, 224, 224)
        """
        try:
            # Görüntüyü yükle
            image = Image.open(image_path).convert('RGB')
            
            # Transform uygula
            tensor = self.transform(image)
            
            # Batch dimension ekle
            tensor = tensor.unsqueeze(0)
            
            # Device'a taşı
            tensor = tensor.to(self.device)
            
            return tensor
            
        except Exception as e:
            logger.error(f"❌ Görüntü preprocessing hatası: {e}")
            raise ValueError(f"Görüntü işlenemedi: {e}")
    
    def predict(
        self,
        image_path: str,
        return_raw_output: bool = False
    ) -> Dict:
        """
        Tek bir görüntü için tahmin yapar.
        
        Args:
            image_path: Görüntü dosyasının yolu
            return_raw_output: Ham model çıktısını döndür mü?
            
        Returns:
            Tahmin sonuçları dict:
            {
                'prediction': str,  # 'benign' veya 'melanoma'
                'confidence': float,  # 0.0 - 1.0
                'probabilities': {
                    'benign': float,
                    'melanoma': float
                },
                'risk_level': str,  # 'low', 'medium', 'high'
                'threshold_met': bool,
                'inference_time': float  # seconds
            }
        """
        start_time = time.time()
        
        try:
            # Preprocessing
            input_tensor = self.preprocess_image(image_path)
            
            # Inference
            with torch.no_grad():
                outputs = self.model(input_tensor)
                
                # Softmax ile olasılıklara çevir
                probabilities = torch.softmax(outputs, dim=1)[0]
                
                # CPU'ya taşı ve numpy'a çevir
                probs_numpy = probabilities.cpu().numpy()
            
            # Tahmin sınıfı (0: benign, 1: melanoma)
            pred_class_idx = int(np.argmax(probs_numpy))
            pred_class = self.class_names[pred_class_idx]
            confidence = float(probs_numpy[pred_class_idx])
            
            # Risk seviyesi hesapla
            risk_level = self._calculate_risk_level(pred_class, confidence)
            
            # Inference süresi
            inference_time = time.time() - start_time
            
            # Sonuç dict'i oluştur
            result = {
                'prediction': pred_class,
                'confidence': confidence,
                'probabilities': {
                    'benign': float(probs_numpy[0]),
                    'melanoma': float(probs_numpy[1])
                },
                'risk_level': risk_level,
                'threshold_met': confidence >= self.confidence_threshold,
                'inference_time': inference_time
            }
            
            if return_raw_output:
                result['raw_output'] = outputs.cpu().numpy().tolist()
            
            logger.info(
                f"✅ Tahmin tamamlandı: {pred_class} "
                f"(güven: {confidence:.2%}, süre: {inference_time:.3f}s)"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Tahmin hatası: {e}")
            raise RuntimeError(f"Tahmin yapılamadı: {e}")
    
    @staticmethod
    def _calculate_risk_level(prediction: str, confidence: float) -> str:
        """
        Tahmin ve güven skoruna göre risk seviyesi belirler.
        
        Args:
            prediction: 'benign' veya 'melanoma'
            confidence: Güven skoru (0.0 - 1.0)
            
        Returns:
            Risk seviyesi: 'low', 'medium', 'high'
        """
        if prediction == 'benign':
            # Benign tahminleri genellikle düşük risk
            if confidence >= 0.8:
                return 'low'
            elif confidence >= 0.6:
                return 'medium'
            else:
                return 'medium'  # Düşük güvenli benign = orta risk
        else:  # melanoma
            # Melanoma tahminleri için daha hassas yaklaşım
            if confidence >= 0.8:
                return 'high'
            elif confidence >= 0.6:
                return 'high'  # Orta güvenli melanoma bile yüksek risk
            elif confidence >= 0.4:
                return 'medium'
            else:
                return 'low'
    
    def batch_predict(self, image_paths: list) -> list:
        """
        Birden fazla görüntü için tahmin yapar.
        
        Args:
            image_paths: Görüntü dosyalarının yolları listesi
            
        Returns:
            Tahmin sonuçları listesi
        """
        results = []
        
        for i, image_path in enumerate(image_paths):
            logger.info(f"🔄 İşleniyor: {i+1}/{len(image_paths)} - {image_path}")
            
            try:
                result = self.predict(image_path)
                result['image_path'] = image_path
                results.append(result)
            except Exception as e:
                logger.error(f"❌ Hata ({image_path}): {e}")
                results.append({
                    'image_path': image_path,
                    'error': str(e),
                    'prediction': None
                })
        
        logger.info(f"✅ Toplu tahmin tamamlandı: {len(results)} görüntü")
        return results


# Global model instance (lazy loading)
_model_instance: Optional[MelanomaClassifier] = None


def get_model_instance(
    model_path: Optional[str] = None,
    force_reload: bool = False
) -> MelanomaClassifier:
    """
    Global model instance'ını döndürür (singleton pattern).
    
    Args:
        model_path: Model dosya yolu (None ise env'den alır)
        force_reload: Model'i yeniden yükle mi?
        
    Returns:
        MelanomaClassifier instance
    """
    global _model_instance
    
    if _model_instance is None or force_reload:
        # Model path'i belirle
        if model_path is None:
            # Proje kök dizinini bul
            project_root = Path(__file__).parent.parent.parent
            default_path = project_root / 'models' / 'trained' / 'classic' / 'best_model_fold_1.pth'
            model_path = os.getenv('MODEL_PATH', str(default_path))
        
        # Confidence threshold
        threshold = float(os.getenv('CONFIDENCE_THRESHOLD', '0.5'))
        
        logger.info("🔄 Model instance oluşturuluyor...")
        _model_instance = MelanomaClassifier(
            model_path=model_path,
            confidence_threshold=threshold
        )
    
    return _model_instance


def predict_image(image_path: str) -> Dict:
    """
    Convenience function: Görüntü için tahmin yap.
    
    Args:
        image_path: Görüntü dosyasının yolu
        
    Returns:
        Tahmin sonuçları
    """
    model = get_model_instance()
    return model.predict(image_path)


# Model bilgileri
MODEL_INFO = {
    'version': 'v.01',
    'architecture': 'ResNet50 / EfficientNet-B0',
    'input_size': (224, 224),
    'classes': ['benign', 'melanoma'],
    'metrics': {
        'accuracy': 0.8231,
        'precision': 0.4751,
        'recall': 0.8595,
        'f1_score': 0.6119,
        'auc': 0.9233,
        'sensitivity': 0.8595,
        'specificity': 0.8161
    }
}


if __name__ == '__main__':
    """Test script"""
    print("🧪 Model Handler Test")
    print("=" * 50)
    
    # Model path kontrolü
    # Proje kök dizinini bul
    project_root = Path(__file__).parent.parent.parent
    model_path = project_root / 'models' / 'trained' / 'classic' / 'best_model_fold_1.pth'
    
    if not os.path.exists(model_path):
        print(f"❌ Model dosyası bulunamadı: {model_path}")
        print("\n📝 Lütfen modeli şu konuma kopyalayın:")
        print(f"   cp <model_file> {model_path}")
    else:
        print(f"✅ Model dosyası bulundu: {model_path}")
        print(f"📊 Dosya boyutu: {os.path.getsize(model_path) / (1024*1024):.1f} MB")
        
        # Model yükleme testi
        try:
            model = get_model_instance(model_path)
            print(f"\n✅ Model başarıyla yüklendi!")
            print(f"📐 Device: {model.device}")
            print(f"🎯 Classes: {model.class_names}")
            print(f"⚙️ Threshold: {model.confidence_threshold}")
            
            # Model bilgilerini göster
            print("\n📊 Model Performans Metrikleri:")
            for metric, value in MODEL_INFO['metrics'].items():
                print(f"   {metric}: {value:.4f}")
            
        except Exception as e:
            print(f"\n❌ Hata: {e}")

