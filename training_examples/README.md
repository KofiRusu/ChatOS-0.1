# ChatOS Training Examples

This directory contains example scripts for fine-tuning LLMs using Unsloth integration with ChatOS.

## 🦥 What is Unsloth?

[Unsloth](https://github.com/unslothai/unsloth) is a library that makes LLM fine-tuning:
- **2x faster** than standard training
- **70% less VRAM** usage
- Supports QLoRA, LoRA, and full fine-tuning
- Easy export to GGUF for Ollama/llama.cpp

## 📁 Files

| File | Description |
|------|-------------|
| `quickstart_finetune.py` | Basic fine-tuning script for instruction following |
| `grpo_reasoning.py` | GRPO-style reasoning training (like DeepSeek-R1) |
| `sample_dataset.json` | Sample training data in Alpaca format |

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install unsloth
# or for CUDA 12.x:
pip install unsloth[cu121]
```

### 2. Run Basic Fine-tuning

```bash
cd training_examples
python quickstart_finetune.py
```

### 3. Try Reasoning Training

```bash
python grpo_reasoning.py
```

## 📊 Dataset Formats

### Alpaca Format (Recommended)
```json
{
  "instruction": "What is the capital of France?",
  "input": "",
  "output": "The capital of France is Paris."
}
```

### ShareGPT Format (Conversations)
```json
{
  "conversations": [
    {"from": "human", "value": "Hello!"},
    {"from": "gpt", "value": "Hi there! How can I help you?"}
  ]
}
```

### Raw Text Format
```json
{
  "text": "This is a sample document for continued pretraining..."
}
```

## 🔧 Using the ChatOS Training UI

1. Start ChatOS: `./run.sh`
2. Open http://localhost:8000/training
3. Select a model preset or enter custom model
4. Upload your dataset
5. Configure hyperparameters
6. Click "Create Job" and "Start"

## 💡 Tips

### Choosing a Model
- **Qwen2.5-1.5B**: Great for testing, fits on 6GB VRAM
- **Qwen2.5-7B**: Good balance of quality and speed
- **Llama-3.1-8B**: Strong general performance
- **DeepSeek-R1-8B**: For reasoning tasks

### VRAM Requirements (with QLoRA)
| Model Size | Minimum VRAM |
|------------|--------------|
| 1.5B | 6 GB |
| 7-8B | 12 GB |
| 14B | 16 GB |
| 32B | 24 GB |
| 70B | 48 GB |

### Best Practices
1. Start with a small max_steps (50-100) to verify setup
2. Use learning_rate of 2e-4 for QLoRA, 2e-5 for full fine-tuning
3. Batch size 2 with gradient accumulation 4 works well
4. Always validate on held-out examples

## 📤 Exporting to Ollama

After training, export your model for use with Ollama:

```python
# In Python
model.save_pretrained_gguf("./output", tokenizer, quantization_method="q4_k_m")
```

Then create an Ollama model:
```bash
# Create Modelfile
echo 'FROM ./output/unsloth.Q4_K_M.gguf' > Modelfile

# Create Ollama model
ollama create my-model -f Modelfile

# Test it
ollama run my-model
```

## 🔗 Resources

- [Unsloth Documentation](https://docs.unsloth.ai)
- [HuggingFace TRL](https://huggingface.co/docs/trl)
- [Alpaca Dataset](https://huggingface.co/datasets/tatsu-lab/alpaca)
- [GRPO Paper](https://arxiv.org/abs/2402.03300)

