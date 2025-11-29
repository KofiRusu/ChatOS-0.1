#!/usr/bin/env python3
"""
ChatOS + Unsloth Quickstart Fine-tuning Script

This script demonstrates how to fine-tune a local LLM using Unsloth's
optimized training routines. It trains 2x faster with 70% less VRAM.

Usage:
    python quickstart_finetune.py

Requirements:
    pip install unsloth
"""

import os
import sys

# Add unsloth to path if running from ChatOS directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "unsloth"))

# Important: Import unsloth FIRST before other ML libraries
from unsloth import FastLanguageModel, FastModel
import torch
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

# =============================================================================
# Configuration
# =============================================================================

# Model settings
MODEL_NAME = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"  # Small model for testing
MAX_SEQ_LENGTH = 2048
LOAD_IN_4BIT = True  # Use 4-bit quantization for less VRAM

# LoRA settings
LORA_R = 16  # Rank - higher = more parameters
LORA_ALPHA = 16
LORA_DROPOUT = 0.0

# Training settings
OUTPUT_DIR = "./outputs"
MAX_STEPS = 60  # Short for demo, increase for real training
BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 4
LEARNING_RATE = 2e-4
WARMUP_STEPS = 5

# Dataset
DATASET_PATH = os.path.join(os.path.dirname(__file__), "sample_dataset.json")


def main():
    print("🦥 ChatOS + Unsloth Fine-tuning")
    print("=" * 50)
    
    # ==========================================================================
    # Step 1: Load Model
    # ==========================================================================
    print(f"\n📥 Loading model: {MODEL_NAME}")
    
    model, tokenizer = FastModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=LOAD_IN_4BIT,
        # load_in_8bit=False,  # Alternative: 8-bit quantization
        # full_finetuning=False,  # Set True for full fine-tuning
    )
    
    print(f"✅ Model loaded! VRAM used: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    
    # ==========================================================================
    # Step 2: Apply LoRA Adapters
    # ==========================================================================
    print(f"\n🔧 Applying LoRA adapters (r={LORA_R})")
    
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
            "gate_proj", "up_proj", "down_proj",     # MLP
        ],
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",  # 30% less VRAM
        random_state=3407,
        max_seq_length=MAX_SEQ_LENGTH,
    )
    
    print("✅ LoRA adapters applied!")
    
    # ==========================================================================
    # Step 3: Load Dataset
    # ==========================================================================
    print(f"\n📚 Loading dataset...")
    
    # Load from local file or HuggingFace
    if os.path.exists(DATASET_PATH):
        dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
    else:
        # Fallback to Alpaca dataset from HuggingFace
        print("   Using Alpaca dataset from HuggingFace...")
        dataset = load_dataset("tatsu-lab/alpaca", split="train[:1000]")
    
    print(f"✅ Loaded {len(dataset)} examples")
    
    # Format dataset
    def format_prompt(example):
        """Format into instruction-following prompt."""
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        output = example.get("output", "")
        
        if input_text:
            text = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output}"""
        else:
            text = f"""### Instruction:
{instruction}

### Response:
{output}"""
        
        return {"text": text}
    
    dataset = dataset.map(format_prompt)
    
    # ==========================================================================
    # Step 4: Create Trainer
    # ==========================================================================
    print(f"\n🏋️ Creating trainer...")
    
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        tokenizer=tokenizer,
        args=SFTConfig(
            max_seq_length=MAX_SEQ_LENGTH,
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION,
            warmup_steps=WARMUP_STEPS,
            max_steps=MAX_STEPS,
            learning_rate=LEARNING_RATE,
            logging_steps=10,
            output_dir=OUTPUT_DIR,
            optim="adamw_8bit",
            seed=3407,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
        ),
    )
    
    # ==========================================================================
    # Step 5: Train!
    # ==========================================================================
    print(f"\n🚀 Starting training for {MAX_STEPS} steps...")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Gradient accumulation: {GRADIENT_ACCUMULATION}")
    print(f"   Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION}")
    print(f"   Learning rate: {LEARNING_RATE}")
    print("-" * 50)
    
    trainer.train()
    
    print("\n✅ Training complete!")
    
    # ==========================================================================
    # Step 6: Save Model
    # ==========================================================================
    print(f"\n💾 Saving model to {OUTPUT_DIR}...")
    
    # Save LoRA adapter
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("✅ Model saved!")
    
    # ==========================================================================
    # Step 7: Optional - Export to GGUF for Ollama
    # ==========================================================================
    export_to_gguf = input("\n🦙 Export to GGUF for Ollama/llama.cpp? (y/n): ").lower() == "y"
    
    if export_to_gguf:
        print("\n📤 Exporting to GGUF (q4_k_m quantization)...")
        
        model.save_pretrained_gguf(
            f"{OUTPUT_DIR}/gguf",
            tokenizer,
            quantization_method="q4_k_m",
        )
        
        print(f"✅ GGUF saved to {OUTPUT_DIR}/gguf/")
        print("\n📋 To use with Ollama:")
        print(f"   1. Create a Modelfile pointing to the GGUF")
        print(f"   2. Run: ollama create my-model -f Modelfile")
    
    # ==========================================================================
    # Step 8: Test the Model
    # ==========================================================================
    print("\n🧪 Testing the fine-tuned model...")
    
    # Enable inference mode
    FastLanguageModel.for_inference(model)
    
    test_prompt = """### Instruction:
Explain what fine-tuning a language model means in simple terms.

### Response:
"""
    
    inputs = tokenizer(test_prompt, return_tensors="pt").to("cuda")
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        temperature=0.7,
        top_p=0.9,
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n" + response)
    
    print("\n" + "=" * 50)
    print("🎉 Fine-tuning complete!")
    print(f"   Model saved to: {OUTPUT_DIR}")
    print("   Next steps:")
    print("   - Export to GGUF: model.save_pretrained_gguf(...)")
    print("   - Push to HuggingFace: model.push_to_hub(...)")
    print("   - Use with ChatOS: Configure in Settings → Models")


if __name__ == "__main__":
    main()

