#!/bin/bash
# ==============================================================================
# Unsloth Environment Setup Script for Kali Linux
# ==============================================================================
# 
# ⚠️  RUN ON KALI GPU ONLY
#
# This script automates the Python environment setup for Unsloth training.
# It does NOT install NVIDIA drivers - do that manually first.
#
# Usage:
#   chmod +x env_setup_kali.sh
#   ./env_setup_kali.sh
#
# ==============================================================================

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}  Unsloth Environment Setup for Kali Linux ${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""

# ------------------------------------------------------------------------------
# Step 0: Check prerequisites
# ------------------------------------------------------------------------------
echo -e "${YELLOW}[Step 0] Checking prerequisites...${NC}"

# Check if NVIDIA driver is installed
if ! command -v nvidia-smi &> /dev/null; then
    echo -e "${RED}ERROR: nvidia-smi not found. Please install NVIDIA drivers first.${NC}"
    echo -e "${RED}Run: sudo apt install nvidia-driver${NC}"
    exit 1
fi

echo -e "${GREEN}✓ NVIDIA driver detected${NC}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
echo -e "${GREEN}✓ Python version: ${PYTHON_VERSION}${NC}"

if [[ "$PYTHON_VERSION" != "3.10" && "$PYTHON_VERSION" != "3.11" && "$PYTHON_VERSION" != "3.12" ]]; then
    echo -e "${YELLOW}WARNING: Python ${PYTHON_VERSION} detected. Recommended: 3.10 or 3.11${NC}"
fi

# ------------------------------------------------------------------------------
# Step 1: Create virtual environment
# ------------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[Step 1] Creating virtual environment at ~/unsloth_env...${NC}"

VENV_PATH="$HOME/unsloth_env"

if [ -d "$VENV_PATH" ]; then
    echo -e "${YELLOW}Virtual environment already exists at ${VENV_PATH}${NC}"
    read -p "Delete and recreate? (y/N): " RECREATE
    if [[ "$RECREATE" =~ ^[Yy]$ ]]; then
        rm -rf "$VENV_PATH"
        python3 -m venv "$VENV_PATH"
        echo -e "${GREEN}✓ Virtual environment recreated${NC}"
    else
        echo -e "${GREEN}✓ Using existing virtual environment${NC}"
    fi
else
    python3 -m venv "$VENV_PATH"
    echo -e "${GREEN}✓ Virtual environment created${NC}"
fi

# Activate the virtual environment
source "$VENV_PATH/bin/activate"
echo -e "${GREEN}✓ Virtual environment activated${NC}"

# Upgrade pip
pip install --upgrade pip setuptools wheel --quiet
echo -e "${GREEN}✓ pip upgraded${NC}"

# ------------------------------------------------------------------------------
# Step 2: Install PyTorch with CUDA
# ------------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[Step 2] Installing PyTorch with CUDA support...${NC}"

# Detect CUDA version from nvidia-smi
CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d'.' -f1,2)
echo -e "Detected CUDA version: ${CUDA_VERSION}"

# =============================================================================
# IMPORTANT: Replace the pip install command below with the correct one for
# your CUDA version from: https://pytorch.org/get-started/locally/
# =============================================================================

if [[ "$CUDA_VERSION" == "12"* ]]; then
    echo -e "${BLUE}Installing PyTorch for CUDA 12.1...${NC}"
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
elif [[ "$CUDA_VERSION" == "11"* ]]; then
    echo -e "${BLUE}Installing PyTorch for CUDA 11.8...${NC}"
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
else
    echo -e "${YELLOW}WARNING: Could not auto-detect CUDA version.${NC}"
    echo -e "${YELLOW}Installing default CUDA 12.1 version. Edit this script if needed.${NC}"
    # DEFAULT: CUDA 12.1 - Change if your system has a different CUDA version
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
fi

echo -e "${GREEN}✓ PyTorch installed${NC}"

# ------------------------------------------------------------------------------
# Step 3: Install Unsloth and dependencies
# ------------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[Step 3] Installing Unsloth and dependencies...${NC}"

# Install Unsloth from GitHub (latest version)
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git" --quiet

# Install other required packages
pip install transformers>=4.45.0 --quiet
pip install datasets>=2.16.0 --quiet
pip install accelerate>=0.26.0 --quiet
pip install peft>=0.7.0 --quiet
pip install bitsandbytes>=0.42.0 --quiet
pip install trl>=0.7.4 --quiet
pip install sentencepiece protobuf --quiet
pip install pyyaml tqdm --quiet

echo -e "${GREEN}✓ Unsloth and dependencies installed${NC}"

# ------------------------------------------------------------------------------
# Step 4: Optional - Install Flash Attention 2
# ------------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[Step 4] Flash Attention 2 (optional, speeds up training)${NC}"
read -p "Install Flash Attention 2? This may take 10-20 minutes. (y/N): " INSTALL_FLASH

if [[ "$INSTALL_FLASH" =~ ^[Yy]$ ]]; then
    echo -e "${BLUE}Installing Flash Attention 2...${NC}"
    pip install ninja packaging --quiet
    pip install flash-attn --no-build-isolation || {
        echo -e "${YELLOW}WARNING: Flash Attention installation failed.${NC}"
        echo -e "${YELLOW}Training will work but may be slightly slower.${NC}"
    }
    echo -e "${GREEN}✓ Flash Attention installation attempted${NC}"
else
    echo -e "${YELLOW}Skipping Flash Attention (training will still work)${NC}"
fi

# ------------------------------------------------------------------------------
# Step 5: Verify installation
# ------------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[Step 5] Verifying installation...${NC}"

python3 << 'EOF'
import sys

def check(name, check_func, required=True):
    try:
        result = check_func()
        print(f"  ✓ {name}: {result}")
        return True
    except Exception as e:
        status = "ERROR" if required else "WARNING"
        print(f"  ✗ {name}: {status} - {e}")
        return not required

all_passed = True

# Check PyTorch
all_passed &= check("PyTorch", lambda: __import__('torch').__version__)

# Check CUDA
import torch
all_passed &= check("CUDA available", lambda: "Yes" if torch.cuda.is_available() else "No (ERROR!)")
if torch.cuda.is_available():
    all_passed &= check("GPU name", lambda: torch.cuda.get_device_name(0))
    all_passed &= check("GPU memory", lambda: f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Check Unsloth
all_passed &= check("Unsloth", lambda: "OK" if __import__('unsloth') else "Failed")

# Check bitsandbytes
all_passed &= check("bitsandbytes", lambda: __import__('bitsandbytes').__version__)

# Check transformers
all_passed &= check("transformers", lambda: __import__('transformers').__version__)

# Check trl
all_passed &= check("trl", lambda: __import__('trl').__version__)

# Check flash-attn (optional)
check("flash-attn", lambda: __import__('flash_attn').__version__, required=False)

print()
if all_passed:
    print("  ✓ All required checks passed!")
    sys.exit(0)
else:
    print("  ✗ Some checks failed. Review the errors above.")
    sys.exit(1)
EOF

# ------------------------------------------------------------------------------
# Step 6: Create activation script
# ------------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[Step 6] Creating convenience activation script...${NC}"

cat > "$VENV_PATH/activate_unsloth.sh" << 'ACTIVATION_SCRIPT'
#!/bin/bash
# Quick activation script for Unsloth environment
source ~/unsloth_env/bin/activate
echo "Unsloth environment activated!"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "VRAM: $(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)"
ACTIVATION_SCRIPT

chmod +x "$VENV_PATH/activate_unsloth.sh"
echo -e "${GREEN}✓ Created ~/unsloth_env/activate_unsloth.sh${NC}"

# ------------------------------------------------------------------------------
# Done!
# ------------------------------------------------------------------------------
echo ""
echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  Setup Complete!${NC}"
echo -e "${GREEN}============================================${NC}"
echo ""
echo -e "To activate the environment in the future:"
echo -e "  ${BLUE}source ~/unsloth_env/bin/activate${NC}"
echo ""
echo -e "Or use the convenience script:"
echo -e "  ${BLUE}source ~/unsloth_env/activate_unsloth.sh${NC}"
echo ""
echo -e "Next steps:"
echo -e "  1. Read USER_GUIDE.md for the full walkthrough"
echo -e "  2. Try: python train_qlora.py --config configs/qlora_example.yaml --dry_run"
echo ""

