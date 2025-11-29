# User Guide: Fine-tuning LLMs with Unsloth

> **Your Complete Beginner's Guide to Training Custom AI Models**

---

## Table of Contents

1. [What is Unsloth and What Did You Set Up For Me?](#section-1-what-is-unsloth-and-what-did-you-set-up-for-me)
2. [Kali GPU Setup – Copy-Paste Commands](#section-2-kali-gpu-setup--copy-paste-commands)
3. [Run Your First Tiny Training](#section-3-run-your-first-tiny-training)
4. [Swap In Your Own Dataset](#section-4-swap-in-your-own-dataset)
5. [Compare Base vs Fine-Tuned](#section-5-compare-base-vs-fine-tuned)
6. [Export to Ollama / GGUF](#section-6-export-to-ollama--gguf)
7. [How to Extend to Bigger Models and Real Benchmarks](#section-7-how-to-extend-to-bigger-models-and-real-benchmarks)

---

## Section 1: What is Unsloth and What Did You Set Up For Me?

### What is Unsloth?

**Unsloth** is an open-source library that makes fine-tuning Large Language Models (LLMs) **2-5x faster** and uses **up to 70% less memory** compared to standard methods. It does this through:

- Optimized CUDA kernels
- Memory-efficient backpropagation
- Smart gradient checkpointing
- 4-bit quantization support (QLoRA)

### What is QLoRA?

**QLoRA** (Quantized Low-Rank Adaptation) is a technique that:
1. **Quantizes** the base model to 4-bit (saves ~75% VRAM)
2. Adds small **trainable adapter layers** (LoRA)
3. Only trains these tiny adapters (~0.1-1% of model parameters)

Result: You can fine-tune a 7B parameter model on an 8GB GPU! 🎉

### What I Set Up For You

```
local_kali_pipelines/
├── ENVIRONMENT.md          # Detailed Kali setup instructions
├── USER_GUIDE.md           # This file!
├── env_setup_kali.sh       # Automated setup script
├── requirements.txt        # Python dependencies
├── configs/
│   └── qlora_example.yaml  # Training configuration
├── datasets/
│   ├── README.md           # Dataset format guide
│   ├── prepare_dataset.py  # Data preparation utility
│   ├── sample_train.jsonl  # Tiny example training set
│   └── sample_eval.jsonl   # Tiny example eval set
├── train_qlora.py          # Main training script
├── evaluate_model.py       # Model comparison tool
├── export_lora_to_ollama_or_gguf.py  # Export for inference
└── vision/                 # (Optional) Vision model support
    ├── README.md
    ├── requirements_vision.txt
    └── run_llava_demo.py
```

---

## Section 2: Kali GPU Setup – Copy-Paste Commands

> ⚠️ **RUN ON KALI GPU ONLY** – These commands require a Kali Linux machine with NVIDIA GPU.

### Step 1: Verify NVIDIA Driver

```bash
# Check if NVIDIA driver is working
nvidia-smi
```

If this shows your GPU info, proceed to Step 2. If not:

```bash
# Install NVIDIA driver
sudo apt update
sudo apt install -y nvidia-driver
sudo reboot
```

### Step 2: Run the Setup Script

```bash
# Navigate to the pipelines folder
cd /path/to/local_kali_pipelines

# Make the script executable
chmod +x env_setup_kali.sh

# Run the setup (takes 5-10 minutes)
./env_setup_kali.sh
```

The script will:
- Create a virtual environment at `~/unsloth_env`
- Install CUDA-enabled PyTorch
- Install Unsloth and all dependencies
- Verify everything works

### Step 3: Activate Environment (Every Session)

```bash
# Activate the virtual environment
source ~/unsloth_env/bin/activate

# Navigate to the pipelines folder
cd /path/to/local_kali_pipelines
```

### Quick Verification

```bash
python3 -c "
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
from unsloth import FastLanguageModel
print('Unsloth: OK')
"
```

---

## Section 3: Run Your First Tiny Training

> 🎯 **GOOD FIRST RUN** – This is your starting point!

### Step 1: Dry Run (No Training)

First, test that everything loads correctly:

```bash
# ⚠️ RUN ON KALI GPU ONLY
python train_qlora.py \
    --config configs/qlora_example.yaml \
    --dry_run
```

This will:
- Load the model
- Load the sample dataset
- Print VRAM usage
- NOT train (just verification)

Expected output:
```
Loading model: unsloth/Llama-3.2-1B-Instruct-bnb-4bit
...
Trainable parameters: 3,407,872 (0.34%)
GPU Memory Used: ~2.5 GB
✅ Dry run complete!
```

### Step 2: Real Training (Tiny Dataset)

```bash
# ⚠️ RUN ON KALI GPU ONLY
python train_qlora.py \
    --config configs/qlora_example.yaml \
    --max_samples 20
```

This will:
- Train on 20 examples (takes ~2-5 minutes)
- Save the LoRA adapter to `./outputs/qlora_example/lora_adapter`
- Save training metrics to `./outputs/qlora_example/training_metrics.json`

### Step 3: Check the Output

```bash
# View training metrics
cat outputs/qlora_example/training_metrics.json

# List saved files
ls -la outputs/qlora_example/
```

### What You Should See

```
outputs/qlora_example/
├── lora_adapter/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── tokenizer files...
├── training_metrics.json
└── loss_history.json
```

🎉 **Congratulations!** You just fine-tuned an LLM!

---

## Section 4: Swap In Your Own Dataset

### Step 1: Prepare Your Data

Your data should be in JSON Lines format (`.jsonl`) with this structure:

```json
{"instruction": "Your task/question here", "input": "Optional context", "output": "Expected response"}
{"instruction": "Another task", "input": "", "output": "Another response"}
```

### Step 2: Convert Your Data (If Needed)

If you have a CSV or different column names:

```bash
# Convert CSV to JSONL with column remapping
python datasets/prepare_dataset.py \
    --input your_data.csv \
    --output datasets/my_train.jsonl \
    --instruction_col "question" \
    --output_col "answer" \
    --split 0.1
```

This creates:
- `datasets/my_train.jsonl` (90% for training)
- `datasets/my_train_val.jsonl` (10% for validation)

### Step 3: Create Your Config File

Copy and modify the example config:

```bash
cp configs/qlora_example.yaml configs/my_experiment.yaml
```

Edit `configs/my_experiment.yaml`:

```yaml
# Key changes:
dataset:
  path: "datasets/my_train.jsonl"  # Your dataset
  max_samples: null  # Use all data (or set a number for testing)

training:
  output_dir: "./outputs/my_experiment"
  num_train_epochs: 3  # More epochs for real training
  learning_rate: 2.0e-4
```

### Step 4: Train on Your Data

```bash
# ⚠️ RUN ON KALI GPU ONLY
python train_qlora.py --config configs/my_experiment.yaml
```

### Recommended Dataset Sizes

| Examples | Training Time | Notes |
|----------|--------------|-------|
| 50-200 | 5-15 min | Proof of concept only |
| 500-2000 | 30-90 min | Small but meaningful |
| 5000+ | 4+ hours | Production-ready |

---

## Section 5: Compare Base vs Fine-Tuned

### Run the Evaluation

```bash
# ⚠️ RUN ON KALI GPU ONLY
python evaluate_model.py \
    --adapter_path ./outputs/qlora_example/lora_adapter \
    --eval_dataset datasets/sample_eval.jsonl
```

### What You'll See

```
=====================================
EVALUATION COMPARISON REPORT
=====================================

📊 METRICS SUMMARY
----------------------------------------
Metric                    Base            Fine-tuned
----------------------------------------
Exact Match              10.00%          30.00%

✅ Fine-tuned model improved by 20.00%

=====================================
EXAMPLE COMPARISONS
=====================================

--- Example 1 ---
📝 Instruction: What is deep learning?
✓ Expected: Deep learning is a subset of...
🔵 Base: Deep learning refers to... ✗
🟢 Fine-tuned: Deep learning is a subset of... ✓
```

### Understanding the Results

- **Exact Match**: How often the model's output exactly matches the expected output
- Improvements of 10-30% on small datasets are common
- Larger improvements need more training data

---

## Section 6: Export to Ollama / GGUF

### Option 1: Export to GGUF (For Ollama)

```bash
# ⚠️ RUN ON KALI GPU ONLY
python export_lora_to_ollama_or_gguf.py \
    --adapter_path ./outputs/qlora_example/lora_adapter \
    --export_format gguf \
    --quantization q4_k_m \
    --generate_modelfile \
    --model_name my-custom-llama
```

This creates:
- `export_gguf/` directory with the GGUF file
- `Modelfile` for Ollama

### Option 2: Use with Ollama

```bash
# Navigate to export directory
cd outputs/qlora_example/export_gguf

# Create model in Ollama
ollama create my-custom-llama -f Modelfile

# Run your model!
ollama run my-custom-llama
```

### Option 3: Use with llama.cpp

```bash
# Run inference with llama.cpp
./llama-cli -m path/to/model.gguf \
    -p "Your prompt here" \
    -n 256 \
    --temp 0.7
```

### Quantization Options

| Method | Size | Quality | Use Case |
|--------|------|---------|----------|
| `q4_k_m` | ~4GB (for 7B) | Good | Default, balanced |
| `q5_k_m` | ~5GB | Better | If you have space |
| `q8_0` | ~8GB | Best | Quality priority |
| `f16` | ~14GB | Perfect | No quantization loss |

---

## Section 7: How to Extend to Bigger Models and Real Benchmarks

### Using Larger Models

The default config uses a 1B model. To use larger models:

```yaml
# In your config file:
model:
  # 3B model (fits in 8GB with care)
  name: "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
  
  # 7B model (needs 10-12GB VRAM)
  # name: "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
  
  # Reduce sequence length to save memory
  max_seq_length: 1024
```

If you run out of memory:
- Reduce `per_device_train_batch_size` to 1
- Reduce `max_seq_length` to 512 or 1024
- Enable gradient checkpointing (enabled by default)

### Other Supported Models

Unsloth supports many model families:

```yaml
# Llama family
name: "unsloth/Llama-3.2-1B-Instruct-bnb-4bit"
name: "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"

# Qwen family
name: "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
name: "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"

# Mistral family
name: "unsloth/mistral-7b-instruct-v0.3-bnb-4bit"

# Phi family
name: "unsloth/Phi-3.5-mini-instruct-bnb-4bit"
```

### Integrating Real Benchmarks

The `evaluate_model.py` script is designed to be extended. To add lm-evaluation-harness:

```bash
# Install lm-eval
pip install lm-eval

# Run benchmarks (example)
lm_eval --model hf \
    --model_args pretrained=./outputs/my_model,peft=./outputs/lora_adapter \
    --tasks hellaswag,arc_easy,mmlu \
    --batch_size 4
```

### Best Practices for Production Training

1. **More Data**: Aim for 5,000+ high-quality examples
2. **More Epochs**: Train for 3-5 epochs on larger datasets
3. **Learning Rate Schedule**: Use warmup + cosine decay
4. **Validation**: Always have a separate validation set
5. **Checkpointing**: Save checkpoints frequently
6. **Logging**: Enable wandb or tensorboard for tracking

Example production config changes:

```yaml
training:
  num_train_epochs: 3
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 8  # Effective batch = 32
  learning_rate: 1.0e-4
  warmup_ratio: 0.05
  lr_scheduler_type: "cosine"
  save_steps: 500
  logging_steps: 10
  report_to: "wandb"  # Enable experiment tracking
```

---

## Quick Reference Card

### Essential Commands

```bash
# Activate environment
source ~/unsloth_env/bin/activate

# Dry run (test setup)
python train_qlora.py --config configs/qlora_example.yaml --dry_run

# Train on sample data
python train_qlora.py --config configs/qlora_example.yaml

# Evaluate
python evaluate_model.py --adapter_path ./outputs/qlora_example/lora_adapter

# Export to GGUF
python export_lora_to_ollama_or_gguf.py \
    --adapter_path ./outputs/qlora_example/lora_adapter \
    --export_format gguf
```

### File Locations

| What | Where |
|------|-------|
| Training configs | `configs/*.yaml` |
| Datasets | `datasets/*.jsonl` |
| Trained models | `outputs/*/lora_adapter/` |
| Training logs | `outputs/*/training_metrics.json` |
| Exported models | `outputs/*/export_gguf/` |

### Troubleshooting

| Problem | Solution |
|---------|----------|
| Out of Memory | Reduce batch_size, max_seq_length, or use smaller model |
| CUDA not found | Reinstall PyTorch with correct CUDA version |
| Model download slow | Check internet connection or use cached model |
| Poor results | More data, more epochs, lower learning rate |

---

## Getting Help

1. **Unsloth Documentation**: https://github.com/unslothai/unsloth
2. **Unsloth Discord**: Active community for questions
3. **This Pipeline**: Open an issue or check the README

---

**Happy Fine-Tuning! 🚀**

