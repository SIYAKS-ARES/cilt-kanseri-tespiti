"""
Model Inspector - best_model.pth'nin yapısını incele
"""

import torch
import sys

def inspect_model(model_path):
    """Model checkpoint'ini incele"""
    print("=" * 70)
    print("MODEL INSPECTOR - best_model.pth")
    print("=" * 70)
    
    try:
        # Model'i CPU'ya yükle (güvenli mod, PyTorch 2.6+)
        print("\n📦 Model yükleniyor...")
        try:
            import numpy as np
            torch.serialization.add_safe_globals([np.core.multiarray.scalar])
        except Exception:
            pass
        try:
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
        except TypeError:
            checkpoint = torch.load(model_path, map_location='cpu')
        
        # Checkpoint içeriğini kontrol et
        print("\n📋 Checkpoint içeriği:")
        if isinstance(checkpoint, dict):
            print(f"  Tip: Dictionary")
            print(f"  Anahtarlar: {list(checkpoint.keys())}")
            
            # State dict
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
                print(f"\n  ✅ 'state_dict' bulundu")
            elif 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                print(f"\n  ✅ 'model_state_dict' bulundu")
            else:
                state_dict = checkpoint
                print(f"\n  ℹ️  Checkpoint kendisi state_dict")
            
            # Diğer bilgiler
            if 'epoch' in checkpoint:
                print(f"  Epoch: {checkpoint['epoch']}")
            if 'best_acc' in checkpoint or 'best_accuracy' in checkpoint:
                acc = checkpoint.get('best_acc', checkpoint.get('best_accuracy'))
                print(f"  Best Accuracy: {acc}")
            if 'optimizer_state_dict' in checkpoint:
                print(f"  ✅ Optimizer state mevcut")
                
        else:
            state_dict = checkpoint
            print(f"  Tip: State Dict (direct)")
        
        # State dict anahtarlarını incele
        print(f"\n🔑 State Dict Anahtarları ({len(state_dict)} adet):")
        
        # İlk 20 anahtar
        keys = list(state_dict.keys())
        print("\n  İlk 10 katman:")
        for i, key in enumerate(keys[:10]):
            shape = state_dict[key].shape if hasattr(state_dict[key], 'shape') else 'N/A'
            print(f"    {i+1}. {key}: {shape}")
        
        if len(keys) > 10:
            print(f"\n  ... ({len(keys) - 20} katman daha)")
            
        print("\n  Son 10 katman:")
        for i, key in enumerate(keys[-10:]):
            shape = state_dict[key].shape if hasattr(state_dict[key], 'shape') else 'N/A'
            print(f"    {len(keys)-10+i+1}. {key}: {shape}")
        
        # Mimariyi tahmin et
        print("\n🏗️  Mimari Tahmini:")
        
        # Son katmana bak
        last_keys = [k for k in keys if 'fc' in k or 'classifier' in k or 'head' in k]
        if last_keys:
            print(f"  Classification katmanları: {last_keys[-3:]}")
            
            # Output dimension
            for key in reversed(last_keys):
                if 'weight' in key:
                    output_dim = state_dict[key].shape[0]
                    print(f"  📊 Output dimension: {output_dim} sınıf")
                    if output_dim == 2:
                        print(f"  ✅ Binary classification (Benign vs Melanoma)")
                    break
        
        # ResNet mi?
        if any('layer' in k and 'conv' in k for k in keys[:20]):
            print(f"  🏗️  Muhtemel mimari: ResNet ailesi")
            if any('layer4' in k for k in keys):
                print(f"     - ResNet-50 veya ResNet-101 olabilir")
        
        # EfficientNet mi?
        elif any('blocks' in k for k in keys[:20]):
            print(f"  🏗️  Muhtemel mimari: EfficientNet ailesi")
        
        # DenseNet mi?
        elif any('denseblock' in k for k in keys[:20]):
            print(f"  🏗️  Muhtemel mimari: DenseNet ailesi")
        
        # ViT mi?
        elif any('patch_embed' in k or 'pos_embed' in k for k in keys[:20]):
            print(f"  🏗️  Muhtemel mimari: Vision Transformer")
        
        # Input size tahmini
        print("\n📐 Input Size Tahmini:")
        # İlk conv katmanına bak
        first_conv = [k for k in keys if 'conv' in k and 'weight' in k]
        if first_conv:
            first_weight = state_dict[first_conv[0]]
            if len(first_weight.shape) == 4:
                in_channels = first_weight.shape[1]
                print(f"  Input channels: {in_channels}")
                if in_channels == 3:
                    print(f"  ✅ RGB görüntüler (3 channel)")
                    print(f"  📏 Önerilen boyut: 224x224 veya 299x299")
        
        # Model boyutu
        total_params = sum(p.numel() for p in state_dict.values() if hasattr(p, 'numel'))
        print(f"\n📊 Toplam parametre sayısı: {total_params:,}")
        print(f"📦 Model dosya boyutu: {sys.getsizeof(checkpoint) / (1024**2):.2f} MB")
        
        return True
        
    except Exception as e:
        print(f"\n⚠️ Güvenli yükleme başarısız: {e}. Fallback denenecek.")
        try:
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            # Fallback başarılıysa akışı tekrar başlat
            print("\n📋 Checkpoint içeriği:")
            if isinstance(checkpoint, dict):
                print(f"  Tip: Dictionary")
                print(f"  Anahtarlar: {list(checkpoint.keys())}")
            else:
                print(f"  Tip: State Dict (direct)")
            return True
        except TypeError:
            checkpoint = torch.load(model_path, map_location='cpu')
            print("\n📋 Checkpoint içeriği:")
            if isinstance(checkpoint, dict):
                print(f"  Tip: Dictionary")
                print(f"  Anahtarlar: {list(checkpoint.keys())}")
            else:
                print(f"  Tip: State Dict (direct)")
            return True
        except Exception as e2:
            print(f"\n❌ Hata (fallback): {e2}")
            import traceback
            traceback.print_exc()
            return False


if __name__ == '__main__':
    model_path = 'models/best_model.pth'
    
    import os
    if not os.path.exists(model_path):
        print(f"❌ Model dosyası bulunamadı: {model_path}")
        print("\nModel'i kopyalayın:")
        print("  cp /Users/siyaksares/Developer/GitHub/cilt-kanseri-tespiti/mete/model/model-v.01/best_model.pth models/")
        sys.exit(1)
    
    success = inspect_model(model_path)
    
    if success:
        print("\n" + "=" * 70)
        print("✅ Model inceleme tamamlandı!")
        print("=" * 70)
        
        print("\n📝 ÖNERİLER:")
        print("  1. Input görüntüler: 224x224 RGB (3 channel)")
        print("  2. Normalization: ImageNet stats")
        print("     - mean=[0.485, 0.456, 0.406]")
        print("     - std=[0.229, 0.224, 0.225]")
        print("  3. Output: 2 sınıf (Benign=0, Melanoma=1)")
        print("  4. Softmax sonrası olasılıklar: [prob_benign, prob_melanoma]")
        
        sys.exit(0)
    else:
        sys.exit(1)

