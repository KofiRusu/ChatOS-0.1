# Environment Setup for Kali Linux with NVIDIA GPU

> **⚠️ RUN ON KALI GPU ONLY** - This guide is specifically for Kali Linux with NVIDIA GPU.
> macOS Apple Silicon users: This environment setup will NOT work on your machine.

## Prerequisites

- Kali Linux (tested on 2023.x / 2024.x)
- NVIDIA GPU with at least 8GB VRAM (e.g., RTX 3060, RTX 3070, RTX 4060, etc.)
- Python 3.10 or 3.11
- Internet connection for downloading packages and models

---

## Step 1: Install NVIDIA Driver

### 1.1 Check if NVIDIA driver is already installed

```bash
nvidia-smi
```

If this command works and shows your GPU, skip to Step 2.

### 1.2 Install NVIDIA driver (if not installed)

```bash
# Update package lists
sudo apt update

# Install NVIDIA driver (recommended method for Kali)
sudo apt install -y nvidia-driver

# Reboot to load the driver
sudo reboot
```

### 1.3 Verify installation after reboot

```bash
nvidia-smi
```

You should see output like:
```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 535.xxx       Driver Version: 535.xxx       CUDA Version: 12.x  |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|===============================+======================+======================|
|   0  NVIDIA GeForce ...  Off  | 00000000:01:00.0 Off |                  N/A |
| 30%   45C    P8    10W / 170W |    100MiB /  8192MiB |      0%      Default |
+-------------------------------+----------------------+----------------------+
```

---

## Step 2: Create Python Virtual Environment

### 2.1 Install venv if not available

```bash
sudo apt install -y python3-venv python3-pip
```

### 2.2 Create the virtual environment

```bash
# Create the environment in your home directory
python3 -m venv ~/unsloth_env

# Activate it
source ~/unsloth_env/bin/activate

# Upgrade pip
pip install --upgrade pip setuptools wheel
```

---

## Step 3: Install CUDA-enabled PyTorch

> **IMPORTANT**: The exact command depends on your CUDA version.
> Check your CUDA version with `nvidia-smi` (look at "CUDA Version" in the output).

### For CUDA 12.1 (most common on recent systems):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### For CUDA 11.8:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Verify PyTorch CUDA installation:

```python
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"GPU name: {torch.cuda.get_device_name(0)}")
print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
```

---

## Step 4: Install Unsloth and Dependencies

### 4.1 Install core packages

```bash
# Install Unsloth (the fast fine-tuning library)
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# Alternative: If the above fails, try the pip version (may be slightly older)
# pip install unsloth

# Install additional dependencies
pip install transformers>=4.45.0
pip install datasets>=2.16.0
pip install accelerate>=0.26.0
pip install peft>=0.7.0
pip install bitsandbytes>=0.42.0
pip install trl>=0.7.4
pip install sentencepiece
pip install protobuf
```

### 4.2 Install Flash Attention 2 (OPTIONAL but recommended for speed)

> **Note**: Flash Attention requires compilation and may take 10-20 minutes.

```bash
# Install ninja for faster compilation
pip install ninja packaging

# Install flash-attn (requires CUDA toolkit headers)
pip install flash-attn --no-build-isolation
```

If flash-attn fails to install, training will still work but may be slightly slower.

---

## Step 5: Verify Complete Installation

Run this verification script:

```bash
python3 -c "
import torch
print('=== PyTorch CUDA Check ===')
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB')
else:
    print('ERROR: CUDA not available!')
    exit(1)

print()
print('=== Unsloth Check ===')
try:
    from unsloth import FastLanguageModel
    print('Unsloth imported successfully!')
except ImportError as e:
    print(f'ERROR: Failed to import Unsloth: {e}')
    exit(1)

print()
print('=== BitsAndBytes Check ===')
try:
    import bitsandbytes as bnb
    print(f'bitsandbytes version: {bnb.__version__}')
except ImportError as e:
    print(f'ERROR: Failed to import bitsandbytes: {e}')
    exit(1)

print()
print('=== All Checks Passed! ===')
print('Your environment is ready for training.')
"
```

---

## Step 6: Install This Pipeline's Requirements

Once the base environment is set up:

```bash
# Navigate to the pipeline directory
cd /path/to/local_kali_pipelines

# Install pipeline-specific requirements
pip install -r requirements.txt
```

---

## Troubleshooting

### Issue: `torch.cuda.is_available()` returns False

1. Check that NVIDIA driver is installed: `nvidia-smi`
2. Ensure you installed the CUDA version of PyTorch (not CPU version)
3. Try reinstalling PyTorch with the correct CUDA version

### Issue: bitsandbytes errors

```bash
# Try installing with specific CUDA version
pip uninstall bitsandbytes
pip install bitsandbytes --no-cache-dir
```

### Issue: Out of Memory (OOM) during training

- Reduce batch size in config
- Use gradient checkpointing (enabled by default in our scripts)
- Use a smaller model

### Issue: Unsloth import errors

```bash
# Reinstall from source
pip uninstall unsloth
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git" --no-cache-dir
```

---

## Quick Reference: Environment Activation

Every time you open a new terminal and want to train:

```bash
source ~/unsloth_env/bin/activate
cd /path/to/local_kali_pipelines
```

---

## Next Steps

Once your environment is set up:
1. Read `USER_GUIDE.md` for a complete walkthrough
2. Try the minimal training example with `train_qlora.py`
3. Experiment with your own datasets!

