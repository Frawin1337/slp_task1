"""Diagnostic script to check CUDA availability and PyTorch installation."""

from __future__ import annotations

import sys

try:
    import torch
    print("=" * 80)
    print("PyTorch Installation Check")
    print("=" * 80)
    print(f"PyTorch version: {torch.__version__}")
    print(f"PyTorch location: {torch.__file__}")
    
    # Check CUDA availability
    print("\n" + "=" * 80)
    print("CUDA Availability Check")
    print("=" * 80)
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    
    if cuda_available:
        print(f"CUDA version (PyTorch): {torch.version.cuda}")
        print(f"cuDNN version: {torch.backends.cudnn.version()}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
    else:
        print("\n❌ CUDA is NOT available!")
        print("\nPossible reasons:")
        print("1. PyTorch was installed without CUDA support (CPU-only version)")
        print("2. CUDA drivers are not installed on your system")
        print("3. CUDA version mismatch between PyTorch and system drivers")
        print("\nTo fix:")
        print("1. Check if you have an NVIDIA GPU: Run 'nvidia-smi' in terminal")
        print("2. Install PyTorch with CUDA support from: https://pytorch.org/get-started/locally/")
        print("3. Example command for CUDA 11.8:")
        print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        print("4. Example command for CUDA 12.1:")
        print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    
    # Check system CUDA (if nvidia-smi is available)
    print("\n" + "=" * 80)
    print("System CUDA Check")
    print("=" * 80)
    try:
        import subprocess
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print("✅ NVIDIA drivers are installed")
            # Extract CUDA version from nvidia-smi output
            for line in result.stdout.split('\n'):
                if 'CUDA Version' in line:
                    print(f"   {line.strip()}")
        else:
            print("⚠️  nvidia-smi command failed (NVIDIA drivers may not be installed)")
    except FileNotFoundError:
        print("⚠️  nvidia-smi not found (NVIDIA drivers may not be installed)")
        print("   Install NVIDIA drivers from: https://www.nvidia.com/Download/index.aspx")
    except subprocess.TimeoutExpired:
        print("⚠️  nvidia-smi timed out")
    except Exception as e:
        print(f"⚠️  Could not check system CUDA: {e}")
    
    print("\n" + "=" * 80)
    if cuda_available:
        print("✅ CUDA is available! You can use GPU for training.")
    else:
        print("❌ CUDA is NOT available. Training will use CPU (much slower).")
    print("=" * 80)
    
except ImportError:
    print("❌ PyTorch is not installed!")
    print("Install it with: pip install torch")
    sys.exit(1)

