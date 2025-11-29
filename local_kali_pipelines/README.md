# Unsloth Fine-Tuning Pipeline for Kali Linux

> 🚀 **A complete, beginner-friendly pipeline for fine-tuning LLMs on your NVIDIA GPU**

## Quick Start

### 1. Set Up Environment (Kali Linux Only)

```bash
# Make the setup script executable
chmod +x env_setup_kali.sh

# Run the setup (creates ~/unsloth_env)
./env_setup_kali.sh
```

### 2. Verify Setup

```bash
source ~/unsloth_env/bin/activate
python check_setup.py
```

### 3. Run Your First Training

```bash
# Test that everything works (dry run)
python train_qlora.py --config configs/qlora_example.yaml --dry_run

# Train on sample data (~5 minutes)
python train_qlora.py --config configs/qlora_example.yaml
```

### 4. Evaluate & Export

```bash
# Compare base vs fine-tuned model
python evaluate_model.py --adapter_path ./outputs/qlora_example/lora_adapter

# Export for Ollama/llama.cpp
python export_lora_to_ollama_or_gguf.py \
    --adapter_path ./outputs/qlora_example/lora_adapter \
    --export_format gguf
```

## Directory Structure

```
local_kali_pipelines/
├── README.md               # This file
├── USER_GUIDE.md           # 📖 Complete beginner's guide
├── ENVIRONMENT.md          # Detailed environment setup
├── env_setup_kali.sh       # Automated setup script
├── check_setup.py          # Verify your installation
├── requirements.txt        # Python dependencies
│
├── configs/
│   ├── qlora_example.yaml  # QLoRA config (8GB GPU)
│   └── lora_example.yaml   # Standard LoRA config (12GB+ GPU)
│
├── datasets/
│   ├── README.md           # Dataset format guide
│   ├── prepare_dataset.py  # Data conversion utility
│   ├── sample_train.jsonl  # Example training data
│   └── sample_eval.jsonl   # Example evaluation data
│
├── train_qlora.py          # Main training script (QLoRA)
├── train_lora.py           # Standard LoRA training
├── evaluate_model.py       # Model evaluation/comparison
├── export_lora_to_ollama_or_gguf.py  # Export for inference
│
└── vision/                 # (Optional) Vision-language models
    ├── README.md
    ├── requirements_vision.txt
    └── run_llava_demo.py
```

## Key Features

- ✅ **QLoRA Training**: Fine-tune 7B models on 8GB VRAM
- ✅ **Standard LoRA**: Higher quality training for 12GB+ GPUs
- ✅ **Model Evaluation**: Compare base vs fine-tuned performance
- ✅ **Export to GGUF**: Use with Ollama, llama.cpp, GPT4All
- ✅ **Dataset Utilities**: Prepare your own training data
- ✅ **Vision Support**: Optional LLaVA integration

## Hardware Requirements

| GPU VRAM | Recommended Model Size | Script |
|----------|----------------------|--------|
| 6-8 GB | 1B-3B parameters | `train_qlora.py` |
| 8-12 GB | 3B-7B parameters | `train_qlora.py` |
| 12-16 GB | 7B parameters | `train_lora.py` |
| 16+ GB | 7B-13B parameters | `train_lora.py` |

## Documentation

- **[USER_GUIDE.md](USER_GUIDE.md)** - Complete walkthrough for beginners
- **[ENVIRONMENT.md](ENVIRONMENT.md)** - Detailed environment setup
- **[datasets/README.md](datasets/README.md)** - Dataset format guide
- **[vision/README.md](vision/README.md)** - Vision model guide

## License

This pipeline uses Unsloth, which is Apache 2.0 licensed. The pipeline code itself is MIT licensed. Base models have their own licenses - check Hugging Face for details.

