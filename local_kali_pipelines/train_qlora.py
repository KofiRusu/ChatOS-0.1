#!/usr/bin/env python3
"""
==============================================================================
QLoRA Fine-tuning Script using Unsloth
==============================================================================

This script implements QLoRA (Quantized LoRA) fine-tuning of language models
using Unsloth's optimized training pipeline.

⚠️  RUN ON KALI GPU ONLY ⚠️
This script requires an NVIDIA GPU with CUDA support.
It will NOT work on macOS Apple Silicon.

Usage:
    # Training with config file
    python train_qlora.py --config configs/qlora_example.yaml
    
    # Dry run (loads model and data, prints info, no training)
    python train_qlora.py --config configs/qlora_example.yaml --dry_run
    
    # Override config options via CLI
    python train_qlora.py --config configs/qlora_example.yaml \\
        --output_dir ./my_output \\
        --num_epochs 3 \\
        --learning_rate 1e-4

Author: Your ML Pipeline
License: MIT
==============================================================================
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from tqdm import tqdm

# ==============================================================================
# IMPORTANT: Check environment before importing heavy libraries
# ==============================================================================

def check_environment():
    """Verify the training environment is properly set up."""
    print("=" * 60)
    print("Checking environment...")
    print("=" * 60)
    
    # Check Python version
    py_version = sys.version_info
    print(f"Python version: {py_version.major}.{py_version.minor}.{py_version.micro}")
    
    # Check PyTorch and CUDA
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        cuda_available = torch.cuda.is_available()
        print(f"CUDA available: {cuda_available}")
        
        if cuda_available:
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"GPU memory: {gpu_mem:.2f} GB")
        else:
            print("\n⚠️  WARNING: CUDA not available!")
            print("This script requires an NVIDIA GPU with CUDA.")
            print("If you're on macOS, this is expected - run on Kali Linux instead.")
            if not os.environ.get("FORCE_CPU", False):
                sys.exit(1)
    except ImportError as e:
        print(f"ERROR: Failed to import PyTorch: {e}")
        sys.exit(1)
    
    # Check Unsloth
    try:
        from unsloth import FastLanguageModel
        print("Unsloth: OK")
    except ImportError as e:
        print(f"ERROR: Failed to import Unsloth: {e}")
        print("Install with: pip install unsloth")
        sys.exit(1)
    
    print("=" * 60)
    print("Environment check passed!")
    print("=" * 60)
    print()


# ==============================================================================
# Configuration Loading
# ==============================================================================

def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def merge_config_with_args(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Override config values with command line arguments."""
    # Override output directory
    if args.output_dir:
        config['training']['output_dir'] = args.output_dir
    
    # Override training parameters
    if args.num_epochs:
        config['training']['num_train_epochs'] = args.num_epochs
    if args.max_steps:
        config['training']['max_steps'] = args.max_steps
    if args.learning_rate:
        config['training']['learning_rate'] = args.learning_rate
    if args.batch_size:
        config['training']['per_device_train_batch_size'] = args.batch_size
    
    # Override model
    if args.model_name:
        config['model']['name'] = args.model_name
    
    # Override dataset
    if args.dataset_path:
        config['dataset']['path'] = args.dataset_path
    if args.max_samples:
        config['dataset']['max_samples'] = args.max_samples
    
    return config


# ==============================================================================
# Dataset Loading and Formatting
# ==============================================================================

def get_chat_template(template_name: str, tokenizer) -> str:
    """Get the appropriate chat template for the model."""
    # Unsloth handles most templates automatically
    # This is a fallback for custom templates
    templates = {
        "alpaca": """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}""",
        
        "alpaca_no_input": """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
{output}""",
    }
    
    return templates.get(template_name, templates["alpaca"])


def formatting_prompts_func(examples, tokenizer, config: Dict[str, Any]):
    """Format examples into the expected prompt format for training."""
    from unsloth.chat_templates import get_chat_template
    
    dataset_config = config.get('dataset', {})
    column_mapping = dataset_config.get('column_mapping', {})
    
    # Get column names from mapping or use defaults
    instruction_col = column_mapping.get('instruction', 'instruction')
    input_col = column_mapping.get('input', 'input')
    output_col = column_mapping.get('output', 'output')
    system_col = column_mapping.get('system', 'system')
    
    # Get the chat template
    chat_template_name = dataset_config.get('chat_template', 'llama-3')
    
    texts = []
    for i in range(len(examples[instruction_col])):
        instruction = examples[instruction_col][i] or ""
        input_text = examples.get(input_col, [""] * len(examples[instruction_col]))[i] or ""
        output = examples[output_col][i] or ""
        system = examples.get(system_col, [""] * len(examples[instruction_col]))[i] or ""
        
        # Combine instruction and input
        if input_text:
            user_message = f"{instruction}\n\n{input_text}"
        else:
            user_message = instruction
        
        # Format as chat messages
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_message})
        messages.append({"role": "assistant", "content": output})
        
        # Apply chat template
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        texts.append(text)
    
    return {"text": texts}


def load_dataset_from_config(config: Dict[str, Any], tokenizer):
    """Load and prepare dataset based on configuration."""
    from datasets import load_dataset, Dataset
    
    dataset_config = config.get('dataset', {})
    dataset_path = dataset_config.get('path', 'datasets/sample_train.jsonl')
    max_samples = dataset_config.get('max_samples')
    validation_split = dataset_config.get('validation_split', 0.1)
    shuffle = dataset_config.get('shuffle', True)
    
    print(f"\nLoading dataset from: {dataset_path}")
    
    # Determine file type and load accordingly
    if dataset_path.endswith('.jsonl') or dataset_path.endswith('.json'):
        dataset = load_dataset('json', data_files=dataset_path, split='train')
    elif dataset_path.endswith('.csv'):
        dataset = load_dataset('csv', data_files=dataset_path, split='train')
    elif '/' in dataset_path and not os.path.exists(dataset_path):
        # Assume it's a Hugging Face dataset
        dataset = load_dataset(dataset_path, split='train')
    else:
        raise ValueError(f"Unsupported dataset format: {dataset_path}")
    
    print(f"Loaded {len(dataset)} examples")
    
    # Shuffle if requested
    if shuffle:
        dataset = dataset.shuffle(seed=config.get('training', {}).get('seed', 42))
    
    # Limit samples if specified
    if max_samples and max_samples < len(dataset):
        dataset = dataset.select(range(max_samples))
        print(f"Limited to {max_samples} samples")
    
    # Format the dataset
    dataset = dataset.map(
        lambda x: formatting_prompts_func(x, tokenizer, config),
        batched=True,
        remove_columns=dataset.column_names
    )
    
    # Split into train/validation
    if validation_split and validation_split > 0:
        split = dataset.train_test_split(test_size=validation_split, seed=42)
        train_dataset = split['train']
        eval_dataset = split['test']
        print(f"Split: {len(train_dataset)} train, {len(eval_dataset)} validation")
    else:
        train_dataset = dataset
        eval_dataset = None
        print(f"No validation split (using all {len(train_dataset)} for training)")
    
    return train_dataset, eval_dataset


# ==============================================================================
# Model Loading
# ==============================================================================

def load_model_and_tokenizer(config: Dict[str, Any]):
    """Load the base model with Unsloth's optimizations."""
    from unsloth import FastLanguageModel
    
    model_config = config.get('model', {})
    model_name = model_config.get('name', 'unsloth/Llama-3.2-1B-Instruct-bnb-4bit')
    max_seq_length = model_config.get('max_seq_length', 2048)
    dtype = model_config.get('dtype')
    load_in_4bit = model_config.get('load_in_4bit', True)
    
    print(f"\n{'='*60}")
    print(f"Loading model: {model_name}")
    print(f"Max sequence length: {max_seq_length}")
    print(f"4-bit quantization: {load_in_4bit}")
    print(f"{'='*60}\n")
    
    # Load model with Unsloth's optimizations
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
    )
    
    return model, tokenizer


def apply_lora_adapters(model, config: Dict[str, Any]):
    """Apply LoRA adapters to the model."""
    from unsloth import FastLanguageModel
    
    lora_config = config.get('lora', {})
    
    r = lora_config.get('r', 16)
    lora_alpha = lora_config.get('lora_alpha', 16)
    lora_dropout = lora_config.get('lora_dropout', 0.0)
    target_modules = lora_config.get('target_modules', [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])
    use_rslora = lora_config.get('use_rslora', True)
    use_gradient_checkpointing = lora_config.get('use_gradient_checkpointing', 'unsloth')
    
    print(f"\nApplying LoRA adapters:")
    print(f"  Rank (r): {r}")
    print(f"  Alpha: {lora_alpha}")
    print(f"  Dropout: {lora_dropout}")
    print(f"  Target modules: {target_modules}")
    print(f"  RSLoRA: {use_rslora}")
    print(f"  Gradient checkpointing: {use_gradient_checkpointing}")
    
    model = FastLanguageModel.get_peft_model(
        model,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        use_rslora=use_rslora,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTrainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    print(f"Total parameters: {total_params:,}")
    
    return model


# ==============================================================================
# Training
# ==============================================================================

def create_trainer(model, tokenizer, train_dataset, eval_dataset, config: Dict[str, Any]):
    """Create the SFT trainer with configuration."""
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from unsloth import is_bfloat16_supported
    
    training_config = config.get('training', {})
    eval_config = config.get('evaluation', {})
    
    # Create output directory
    output_dir = training_config.get('output_dir', './outputs/qlora_run')
    os.makedirs(output_dir, exist_ok=True)
    
    # Determine eval strategy
    do_eval = eval_config.get('do_eval', True) and eval_dataset is not None
    eval_strategy = eval_config.get('eval_strategy', 'steps') if do_eval else 'no'
    eval_steps = eval_config.get('eval_steps', 50) if do_eval else None
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=training_config.get('num_train_epochs', 1),
        max_steps=training_config.get('max_steps', -1),
        per_device_train_batch_size=training_config.get('per_device_train_batch_size', 2),
        per_device_eval_batch_size=training_config.get('per_device_eval_batch_size', 2),
        gradient_accumulation_steps=training_config.get('gradient_accumulation_steps', 4),
        learning_rate=training_config.get('learning_rate', 2e-4),
        weight_decay=training_config.get('weight_decay', 0.01),
        warmup_ratio=training_config.get('warmup_ratio', 0.03),
        lr_scheduler_type=training_config.get('lr_scheduler_type', 'linear'),
        optim=training_config.get('optim', 'adamw_8bit'),
        logging_steps=training_config.get('logging_steps', 10),
        save_steps=training_config.get('save_steps', 100),
        save_total_limit=training_config.get('save_total_limit', 3),
        seed=training_config.get('seed', 42),
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        report_to=training_config.get('report_to', 'none'),
        push_to_hub=training_config.get('push_to_hub', False),
    )
    
    # Get dataset text field
    dataset_text_field = "text"
    
    # Create trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        dataset_text_field=dataset_text_field,
        max_seq_length=config.get('model', {}).get('max_seq_length', 2048),
        packing=config.get('advanced', {}).get('packing', False),
    )
    
    return trainer


def train(trainer, config: Dict[str, Any]):
    """Run the training loop."""
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60 + "\n")
    
    # Train
    trainer_stats = trainer.train()
    
    return trainer_stats


def save_model_and_metrics(model, tokenizer, trainer, trainer_stats, config: Dict[str, Any]):
    """Save the trained model, adapter weights, and training metrics."""
    from unsloth import FastLanguageModel
    
    export_config = config.get('export', {})
    training_config = config.get('training', {})
    output_dir = training_config.get('output_dir', './outputs/qlora_run')
    
    print("\n" + "=" * 60)
    print("Saving model and metrics...")
    print("=" * 60)
    
    # Save LoRA adapter
    if export_config.get('save_lora_adapter', True):
        adapter_path = os.path.join(output_dir, 'lora_adapter')
        print(f"\nSaving LoRA adapter to: {adapter_path}")
        model.save_pretrained(adapter_path)
        tokenizer.save_pretrained(adapter_path)
    
    # Save merged model (if requested)
    if export_config.get('save_merged_model', False):
        merged_path = os.path.join(output_dir, 'merged_model')
        print(f"\nSaving merged model to: {merged_path}")
        model.save_pretrained_merged(merged_path, tokenizer, save_method="merged_16bit")
    
    # Export to GGUF (if requested)
    if export_config.get('export_gguf', False):
        gguf_path = os.path.join(output_dir, 'gguf')
        quantization = export_config.get('gguf_quantization', 'q4_k_m')
        print(f"\nExporting to GGUF ({quantization}) at: {gguf_path}")
        model.save_pretrained_gguf(gguf_path, tokenizer, quantization_method=quantization)
    
    # Save training metrics
    metrics_path = os.path.join(output_dir, 'training_metrics.json')
    metrics = {
        'training_loss': trainer_stats.training_loss if hasattr(trainer_stats, 'training_loss') else None,
        'train_runtime': trainer_stats.metrics.get('train_runtime'),
        'train_samples_per_second': trainer_stats.metrics.get('train_samples_per_second'),
        'train_steps_per_second': trainer_stats.metrics.get('train_steps_per_second'),
        'total_flos': trainer_stats.metrics.get('total_flos'),
        'train_loss': trainer_stats.metrics.get('train_loss'),
        'epoch': trainer_stats.metrics.get('epoch'),
        'timestamp': datetime.now().isoformat(),
        'config': {
            'model': config.get('model', {}),
            'lora': config.get('lora', {}),
            'training': {k: v for k, v in training_config.items() if k != 'output_dir'},
        }
    }
    
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\nSaved training metrics to: {metrics_path}")
    
    # Save loss history if available
    if hasattr(trainer.state, 'log_history') and trainer.state.log_history:
        loss_history_path = os.path.join(output_dir, 'loss_history.json')
        with open(loss_history_path, 'w') as f:
            json.dump(trainer.state.log_history, f, indent=2)
        print(f"Saved loss history to: {loss_history_path}")
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)
    
    return output_dir


# ==============================================================================
# Dry Run Mode
# ==============================================================================

def dry_run(model, tokenizer, train_dataset, eval_dataset, config: Dict[str, Any]):
    """Perform a dry run: load model and data, print info, no training."""
    import torch
    
    print("\n" + "=" * 60)
    print("DRY RUN MODE - No training will be performed")
    print("=" * 60)
    
    print("\n📊 Dataset Summary:")
    print(f"  Training examples: {len(train_dataset)}")
    if eval_dataset:
        print(f"  Validation examples: {len(eval_dataset)}")
    
    print("\n📝 Sample formatted example:")
    sample = train_dataset[0]['text']
    print("-" * 40)
    print(sample[:1000] + "..." if len(sample) > 1000 else sample)
    print("-" * 40)
    
    print("\n🧠 Model Summary:")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total:,}")
    print(f"  Trainable parameters: {trainable:,} ({100*trainable/total:.2f}%)")
    
    if torch.cuda.is_available():
        print("\n💾 GPU Memory Usage:")
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Reserved: {reserved:.2f} GB")
        print(f"  Total available: {total_mem:.2f} GB")
        print(f"  Free: {total_mem - reserved:.2f} GB")
    
    print("\n✅ Dry run complete!")
    print("To start training, remove the --dry_run flag.")
    print("=" * 60)


# ==============================================================================
# Main Entry Point
# ==============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="QLoRA fine-tuning script using Unsloth",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic training with config file
  python train_qlora.py --config configs/qlora_example.yaml
  
  # Dry run (no training, just load and inspect)
  python train_qlora.py --config configs/qlora_example.yaml --dry_run
  
  # Override config settings
  python train_qlora.py --config configs/qlora_example.yaml \\
      --output_dir ./my_output \\
      --num_epochs 3 \\
      --learning_rate 1e-4
        """
    )
    
    # Required arguments
    parser.add_argument(
        '--config', type=str, required=True,
        help='Path to YAML configuration file'
    )
    
    # Optional overrides
    parser.add_argument(
        '--output_dir', type=str, default=None,
        help='Output directory for checkpoints and logs'
    )
    parser.add_argument(
        '--model_name', type=str, default=None,
        help='Override model name from config'
    )
    parser.add_argument(
        '--dataset_path', type=str, default=None,
        help='Override dataset path from config'
    )
    parser.add_argument(
        '--num_epochs', type=int, default=None,
        help='Override number of training epochs'
    )
    parser.add_argument(
        '--max_steps', type=int, default=None,
        help='Override maximum training steps (overrides epochs)'
    )
    parser.add_argument(
        '--learning_rate', type=float, default=None,
        help='Override learning rate'
    )
    parser.add_argument(
        '--batch_size', type=int, default=None,
        help='Override per-device batch size'
    )
    parser.add_argument(
        '--max_samples', type=int, default=None,
        help='Limit dataset to N samples (for testing)'
    )
    
    # Mode flags
    parser.add_argument(
        '--dry_run', action='store_true',
        help='Load model and data, print info, but do not train'
    )
    parser.add_argument(
        '--skip_env_check', action='store_true',
        help='Skip environment verification (use with caution)'
    )
    
    return parser.parse_args()


def main():
    """Main training pipeline."""
    args = parse_args()
    
    # Check environment
    if not args.skip_env_check:
        check_environment()
    
    # Load and merge configuration
    print(f"\nLoading configuration from: {args.config}")
    config = load_config(args.config)
    config = merge_config_with_args(config, args)
    
    # Print configuration summary
    print("\n📋 Configuration Summary:")
    print(f"  Model: {config['model']['name']}")
    print(f"  Max sequence length: {config['model']['max_seq_length']}")
    print(f"  LoRA rank: {config['lora']['r']}")
    print(f"  Learning rate: {config['training']['learning_rate']}")
    print(f"  Batch size: {config['training']['per_device_train_batch_size']}")
    print(f"  Output directory: {config['training']['output_dir']}")
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(config)
    
    # Apply LoRA adapters
    model = apply_lora_adapters(model, config)
    
    # Load dataset
    train_dataset, eval_dataset = load_dataset_from_config(config, tokenizer)
    
    if args.dry_run:
        # Dry run mode
        dry_run(model, tokenizer, train_dataset, eval_dataset, config)
    else:
        # Create trainer
        trainer = create_trainer(model, tokenizer, train_dataset, eval_dataset, config)
        
        # Run training
        trainer_stats = train(trainer, config)
        
        # Save model and metrics
        output_dir = save_model_and_metrics(model, tokenizer, trainer, trainer_stats, config)
        
        print(f"\n🎉 All outputs saved to: {output_dir}")
        print("\nNext steps:")
        print(f"  1. Evaluate: python evaluate_model.py --adapter_path {output_dir}/lora_adapter")
        print(f"  2. Export: python export_lora_to_ollama_or_gguf.py --adapter_path {output_dir}/lora_adapter")


if __name__ == '__main__':
    main()

