#!/usr/bin/env python3
"""
Environment Test Script
Tüm gerekli kütüphanelerin kurulu olduğunu ve çalıştığını test eder.
"""

import sys
from pathlib import Path

def test_imports():
    """Tüm kritik kütüphanelerin import edilip edilemediğini kontrol et"""
    
    print("=" * 60)
    print("🧪 ENVIRONMENT TEST BAŞLADI")
    print("=" * 60)
    
    tests = []
    
    # Core Deep Learning
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
        print(f"   - MPS Available: {torch.backends.mps.is_available()}")
        print(f"   - CUDA Available: {torch.cuda.is_available()}")
        tests.append(("PyTorch", True))
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        tests.append(("PyTorch", False))
    
    try:
        import torchvision
        print(f"✅ TorchVision {torchvision.__version__}")
        tests.append(("TorchVision", True))
    except ImportError as e:
        print(f"❌ TorchVision import failed: {e}")
        tests.append(("TorchVision", False))
    
    # Vision Transformers
    try:
        import timm
        print(f"✅ TIMM {timm.__version__}")
        models = timm.list_models('vit_*', pretrained=False)
        print(f"   - Available ViT models: {len(models)}")
        tests.append(("TIMM", True))
    except ImportError as e:
        print(f"❌ TIMM import failed: {e}")
        tests.append(("TIMM", False))
    
    try:
        import transformers
        print(f"✅ Transformers {transformers.__version__}")
        tests.append(("Transformers", True))
    except ImportError as e:
        print(f"❌ Transformers import failed: {e}")
        tests.append(("Transformers", False))
    
    # Data Processing
    try:
        import albumentations as A
        print(f"✅ Albumentations {A.__version__}")
        tests.append(("Albumentations", True))
    except ImportError as e:
        print(f"❌ Albumentations import failed: {e}")
        tests.append(("Albumentations", False))
    
    try:
        import cv2
        print(f"✅ OpenCV {cv2.__version__}")
        tests.append(("OpenCV", True))
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        tests.append(("OpenCV", False))
    
    # Scientific Computing
    try:
        import numpy as np
        print(f"✅ NumPy {np.__version__}")
        tests.append(("NumPy", True))
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        tests.append(("NumPy", False))
    
    try:
        import pandas as pd
        print(f"✅ Pandas {pd.__version__}")
        tests.append(("Pandas", True))
    except ImportError as e:
        print(f"❌ Pandas import failed: {e}")
        tests.append(("Pandas", False))
    
    try:
        import sklearn
        print(f"✅ Scikit-learn {sklearn.__version__}")
        tests.append(("Scikit-learn", True))
    except ImportError as e:
        print(f"❌ Scikit-learn import failed: {e}")
        tests.append(("Scikit-learn", False))
    
    # Visualization
    try:
        import matplotlib
        print(f"✅ Matplotlib {matplotlib.__version__}")
        tests.append(("Matplotlib", True))
    except ImportError as e:
        print(f"❌ Matplotlib import failed: {e}")
        tests.append(("Matplotlib", False))
    
    try:
        import seaborn
        print(f"✅ Seaborn {seaborn.__version__}")
        tests.append(("Seaborn", True))
    except ImportError as e:
        print(f"❌ Seaborn import failed: {e}")
        tests.append(("Seaborn", False))
    
    # Logging
    try:
        import wandb
        print(f"✅ Wandb {wandb.__version__}")
        tests.append(("Wandb", True))
    except ImportError as e:
        print(f"❌ Wandb import failed: {e}")
        tests.append(("Wandb", False))
    
    try:
        import tqdm
        print(f"✅ TQDM {tqdm.__version__}")
        tests.append(("TQDM", True))
    except ImportError as e:
        print(f"❌ TQDM import failed: {e}")
        tests.append(("TQDM", False))
    
    # Medical Imaging
    try:
        import monai
        print(f"✅ MONAI {monai.__version__}")
        tests.append(("MONAI", True))
    except ImportError as e:
        print(f"❌ MONAI import failed: {e}")
        tests.append(("MONAI", False))
    
    # Jupyter
    try:
        import jupyter
        print(f"✅ Jupyter")
        tests.append(("Jupyter", True))
    except ImportError as e:
        print(f"❌ Jupyter import failed: {e}")
        tests.append(("Jupyter", False))
    
    try:
        import ipykernel
        print(f"✅ IPyKernel {ipykernel.__version__}")
        tests.append(("IPyKernel", True))
    except ImportError as e:
        print(f"❌ IPyKernel import failed: {e}")
        tests.append(("IPyKernel", False))
    
    print("=" * 60)
    print("📊 TEST SONUÇLARI")
    print("=" * 60)
    
    passed = sum(1 for _, result in tests if result)
    total = len(tests)
    
    print(f"Başarılı: {passed}/{total}")
    print(f"Başarı Oranı: {passed/total*100:.1f}%")
    
    if passed == total:
        print("\n🎉 TÜM TESTLER BAŞARILI! Environment hazır.")
        return 0
    else:
        print("\n⚠️  Bazı kütüphaneler eksik. requirements.txt'i kontrol edin.")
        failed = [name for name, result in tests if not result]
        print(f"Eksik: {', '.join(failed)}")
        return 1


def test_gpu():
    """GPU/MPS desteğini test et"""
    import torch
    
    print("\n" + "=" * 60)
    print("🖥️  GPU/ACCELERATOR TEST")
    print("=" * 60)
    
    if torch.backends.mps.is_available():
        print("✅ Apple MPS (Metal Performance Shaders) mevcut")
        try:
            x = torch.randn(100, 100).to('mps')
            y = x @ x.T
            print(f"   - MPS tensör işlemi başarılı: {y.shape}")
        except Exception as e:
            print(f"   - ⚠️  MPS test failed: {e}")
    elif torch.cuda.is_available():
        print(f"✅ CUDA mevcut - {torch.cuda.get_device_name(0)}")
    else:
        print("ℹ️  GPU mevcut değil - CPU kullanılacak")


def test_directory_structure():
    """Dizin yapısının doğru oluşturulduğunu kontrol et"""
    
    print("\n" + "=" * 60)
    print("📁 DIZIN YAPISI TEST")
    print("=" * 60)
    
    base_dir = Path(__file__).parent.parent
    
    required_dirs = [
        "data",
        "models",
        "metrics",
        "training",
        "evaluation",
        "configs",
        "scripts",
        "notebooks",
        "utils"
    ]
    
    all_exist = True
    for dir_name in required_dirs:
        dir_path = base_dir / dir_name
        if dir_path.exists():
            print(f"✅ {dir_name}/")
        else:
            print(f"❌ {dir_name}/ - EKSIK!")
            all_exist = False
    
    if all_exist:
        print("\n✅ Dizin yapısı tamam!")
    else:
        print("\n⚠️  Bazı dizinler eksik!")


if __name__ == "__main__":
    exit_code = test_imports()
    test_gpu()
    test_directory_structure()
    
    print("\n" + "=" * 60)
    print("✨ TEST TAMAMLANDI")
    print("=" * 60)
    
    sys.exit(exit_code)

