# Dataset Format Guide

This directory contains datasets for fine-tuning and a utility script to prepare your own data.

## Expected Dataset Formats

### 1. Alpaca Format (Recommended for instruction tuning)

This is the most common format for instruction-following datasets.

**JSONL file** (`dataset.jsonl`):
```json
{"instruction": "Explain quantum computing", "input": "", "output": "Quantum computing uses quantum bits..."}
{"instruction": "Translate to French", "input": "Hello, how are you?", "output": "Bonjour, comment allez-vous?"}
{"instruction": "Write a poem about", "input": "autumn leaves", "output": "Crimson and gold..."}
```

**CSV file** (`dataset.csv`):
```csv
instruction,input,output
"Explain quantum computing","","Quantum computing uses quantum bits..."
"Translate to French","Hello, how are you?","Bonjour, comment allez-vous?"
```

**Columns:**
- `instruction` (required): The task or question
- `input` (optional): Additional context for the instruction
- `output` (required): The expected response

### 2. Chat/ShareGPT Format (For multi-turn conversations)

**JSONL file** (`chat_dataset.jsonl`):
```json
{"conversations": [{"from": "human", "value": "Hello!"}, {"from": "gpt", "value": "Hi there! How can I help you today?"}]}
{"conversations": [{"from": "human", "value": "What's 2+2?"}, {"from": "gpt", "value": "2+2 equals 4."}]}
```

**With system message:**
```json
{"conversations": [{"from": "system", "value": "You are a helpful math tutor."}, {"from": "human", "value": "What's 2+2?"}, {"from": "gpt", "value": "2+2 equals 4."}]}
```

### 3. Simple Q&A Format

**JSONL file** (`qa_dataset.jsonl`):
```json
{"question": "What is Python?", "answer": "Python is a programming language..."}
{"question": "How do I install pip?", "answer": "Run 'python -m ensurepip'..."}
```

### 4. Completion Format (For raw text fine-tuning)

**JSONL file** (`completion_dataset.jsonl`):
```json
{"text": "Complete text of document 1..."}
{"text": "Complete text of document 2..."}
```

---

## Preparing Your Dataset

### Option 1: Use the prepare_dataset.py script

```bash
# Convert CSV to proper format
python datasets/prepare_dataset.py \
    --input your_data.csv \
    --output datasets/prepared_train.jsonl \
    --format alpaca \
    --split 0.1

# Convert with column remapping
python datasets/prepare_dataset.py \
    --input your_data.csv \
    --output datasets/prepared_train.jsonl \
    --instruction_col "question" \
    --output_col "answer" \
    --format alpaca
```

### Option 2: Manual preparation

1. Create a JSONL file with one JSON object per line
2. Ensure each object has the required columns for your format
3. Save as UTF-8 encoded text

---

## Sample Datasets Included

### `sample_train.jsonl`
A tiny (20 examples) instruction-following dataset for testing the training pipeline.
DO NOT use this for real training - it's only for verifying the setup works.

### `sample_eval.jsonl`
A tiny (10 examples) evaluation set matching the training format.

---

## Recommended Dataset Sizes

| Use Case | Dataset Size | Training Time (8GB GPU) |
|----------|-------------|------------------------|
| Quick test | 10-50 | 1-5 minutes |
| Proof of concept | 100-500 | 10-30 minutes |
| Small fine-tune | 1,000-5,000 | 1-4 hours |
| Production | 10,000+ | 8+ hours |

---

## Tips for Good Datasets

1. **Quality over quantity**: 1,000 high-quality examples often beat 10,000 low-quality ones
2. **Diverse instructions**: Cover the range of tasks you want the model to perform
3. **Consistent formatting**: Keep your output format consistent across examples
4. **Reasonable length**: Very long examples use more VRAM; truncate if necessary
5. **Clean data**: Remove empty rows, fix encoding issues, validate JSON

---

## Column Mapping in Config

If your dataset uses different column names, map them in `configs/qlora_example.yaml`:

```yaml
dataset:
  column_mapping:
    instruction: "question"     # Your column name for instructions
    input: "context"            # Your column name for additional input
    output: "response"          # Your column name for expected output
    system: "system_prompt"     # Your column name for system messages
```

