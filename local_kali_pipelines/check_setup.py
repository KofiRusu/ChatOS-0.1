#!/usr/bin/env python3
"""
==============================================================================
Setup Verification Script
==============================================================================

Run this script to verify your environment is properly configured for training.

Usage:
    python check_setup.py

This script checks:
1. Python version
2. PyTorch and CUDA availability
3. Unsloth installation
4. Required packages
5. GPU memory
6. Dataset files
7. Config files

Author: Your ML Pipeline
==============================================================================
"""

import os
import sys
from pathlib import Path


def print_header(title: str):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def check_item(name: str, check_func, required: bool = True) -> bool:
    """Check a single item and print result."""
    try:
        result = check_func()
        status = "✓" if result else "✗"
        print(f"  {status} {name}: {result}")
        return True
    except Exception as e:
        status = "✗" if required else "⚠"
        print(f"  {status} {name}: FAILED - {e}")
        return not required


def main():
    print_header("Unsloth Training Environment Check")
    
    all_passed = True
    
    # === Python Version ===
    print("\n📦 Python Environment")
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(f"  ✓ Python version: {py_version}")
    
    if sys.version_info < (3, 10):
        print("  ⚠ Warning: Python 3.10+ recommended")
    
    # === PyTorch & CUDA ===
    print("\n🔥 PyTorch & CUDA")
    try:
        import torch
        print(f"  ✓ PyTorch version: {torch.__version__}")
        
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            print(f"  ✓ CUDA available: Yes")
            print(f"  ✓ CUDA version: {torch.version.cuda}")
            print(f"  ✓ GPU: {torch.cuda.get_device_name(0)}")
            
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"  ✓ GPU memory: {vram_gb:.2f} GB")
            
            if vram_gb < 6:
                print("  ⚠ Warning: Less than 6GB VRAM. Use smallest models.")
            elif vram_gb < 8:
                print("  ⚠ Note: 6-8GB VRAM. Use 1B-3B models with QLoRA.")
            elif vram_gb < 12:
                print("  ✓ 8-12GB VRAM. Good for 3B-7B models with QLoRA.")
            else:
                print("  ✓ 12GB+ VRAM. Can use larger models.")
        else:
            print("  ⚠ CUDA not available (expected on macOS)")
            print("  ⚠ Training requires GPU - run on Kali Linux")
    except ImportError:
        print("  ✗ PyTorch not installed")
        all_passed = False
    
    # === Unsloth ===
    print("\n🦥 Unsloth")
    try:
        from unsloth import FastLanguageModel
        print("  ✓ Unsloth: Installed")
        
        try:
            from unsloth import FastVisionModel
            print("  ✓ Unsloth Vision: Available")
        except ImportError:
            print("  ⚠ Unsloth Vision: Not available (optional)")
    except ImportError:
        print("  ✗ Unsloth not installed")
        print("    Install: pip install unsloth")
        all_passed = False
    
    # === Other Required Packages ===
    print("\n📚 Required Packages")
    packages = [
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("peft", "peft"),
        ("trl", "trl"),
        ("bitsandbytes", "bitsandbytes"),
        ("accelerate", "accelerate"),
        ("yaml", "pyyaml"),
    ]
    
    for display_name, import_name in packages:
        try:
            module = __import__(import_name)
            version = getattr(module, "__version__", "OK")
            print(f"  ✓ {display_name}: {version}")
        except ImportError:
            print(f"  ✗ {display_name}: Not installed")
            all_passed = False
    
    # === Flash Attention (Optional) ===
    print("\n⚡ Optional Packages")
    try:
        import flash_attn
        print(f"  ✓ flash-attn: {flash_attn.__version__}")
    except ImportError:
        print("  ⚠ flash-attn: Not installed (optional, speeds up training)")
    
    # === File Structure ===
    print("\n📁 File Structure")
    script_dir = Path(__file__).parent
    
    required_files = [
        "train_qlora.py",
        "evaluate_model.py",
        "export_lora_to_ollama_or_gguf.py",
        "requirements.txt",
        "configs/qlora_example.yaml",
        "datasets/sample_train.jsonl",
        "datasets/sample_eval.jsonl",
        "datasets/prepare_dataset.py",
    ]
    
    for filepath in required_files:
        full_path = script_dir / filepath
        if full_path.exists():
            print(f"  ✓ {filepath}")
        else:
            print(f"  ✗ {filepath}: Missing!")
            all_passed = False
    
    # === Summary ===
    print_header("Summary")
    
    if all_passed:
        print("\n  ✅ All checks passed!")
        print("\n  Next steps:")
        print("    1. Run a dry test:")
        print("       python train_qlora.py --config configs/qlora_example.yaml --dry_run")
        print("\n    2. Train on sample data:")
        print("       python train_qlora.py --config configs/qlora_example.yaml")
    else:
        print("\n  ❌ Some checks failed. Please fix the issues above.")
        print("\n  For environment setup, run:")
        print("    ./env_setup_kali.sh")
    
    print("\n" + "=" * 60)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())

