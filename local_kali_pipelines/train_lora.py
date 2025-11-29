#!/usr/bin/env python3
"""
==============================================================================
Standard LoRA Fine-tuning Script (16-bit, No Quantization)
==============================================================================

This script implements standard LoRA fine-tuning WITHOUT 4-bit quantization.
Use this when you have enough VRAM (12GB+) and want slightly better quality.

⚠️  RUN ON KALI GPU ONLY ⚠️
Requires more VRAM than QLoRA (16-bit instead of 4-bit).

Key Differences from QLoRA:
- Uses 16-bit precision (not 4-bit quantization)
- Needs ~2x more VRAM than QLoRA
- Slightly faster training per step
- May produce marginally better results

Usage:
    python train_lora.py --config configs/lora_example.yaml
    python train_lora.py --config configs/lora_example.yaml --dry_run

When to use LoRA vs QLoRA:
- Use QLoRA (train_qlora.py): 8GB VRAM, most cases
- Use LoRA (this script): 16GB+ VRAM, maximum quality

Author: Your ML Pipeline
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

# Reuse most functionality from train_qlora
from train_qlora import (
    check_environment,
    load_config,
    merge_config_with_args,
    load_dataset_from_config,
    create_trainer,
    train,
    save_model_and_metrics,
    dry_run,
    parse_args as parse_args_base
)


def load_model_and_tokenizer_16bit(config: Dict[str, Any]):
    """Load the base model in 16-bit precision (no quantization)."""
    from unsloth import FastLanguageModel
    
    model_config = config.get('model', {})
    model_name = model_config.get('name', 'unsloth/Llama-3.2-1B-Instruct')
    max_seq_length = model_config.get('max_seq_length', 2048)
    dtype = model_config.get('dtype')
    
    # Remove "-bnb-4bit" suffix if present in model name
    # LoRA uses the non-quantized base model
    if "-bnb-4bit" in model_name:
        # Try to find the non-quantized version
        base_model_name = model_name.replace("-bnb-4bit", "")
        print(f"Note: Switching from 4-bit model to base model: {base_model_name}")
        model_name = base_model_name
    
    print(f"\n{'='*60}")
    print(f"Loading model: {model_name}")
    print(f"Mode: 16-bit (standard LoRA, no quantization)")
    print(f"Max sequence length: {max_seq_length}")
    print(f"{'='*60}\n")
    
    # Load model WITHOUT 4-bit quantization
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=False,  # Key difference from QLoRA
    )
    
    return model, tokenizer


def apply_lora_adapters_16bit(model, config: Dict[str, Any]):
    """Apply LoRA adapters to the 16-bit model."""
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
    
    print(f"\nApplying LoRA adapters (16-bit):")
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


def main():
    """Main training pipeline for standard LoRA."""
    args = parse_args_base()
    
    # Check environment
    if not args.skip_env_check:
        check_environment()
    
    # Load and merge configuration
    print(f"\nLoading configuration from: {args.config}")
    config = load_config(args.config)
    config = merge_config_with_args(config, args)
    
    # Override to disable 4-bit loading
    config['model']['load_in_4bit'] = False
    
    # Print configuration summary
    print("\n📋 Configuration Summary (Standard LoRA - 16-bit):")
    print(f"  Model: {config['model']['name']}")
    print(f"  Quantization: None (16-bit)")
    print(f"  Max sequence length: {config['model']['max_seq_length']}")
    print(f"  LoRA rank: {config['lora']['r']}")
    print(f"  Learning rate: {config['training']['learning_rate']}")
    print(f"  Batch size: {config['training']['per_device_train_batch_size']}")
    print(f"  Output directory: {config['training']['output_dir']}")
    
    print("\n⚠️  Note: 16-bit LoRA uses ~2x more VRAM than 4-bit QLoRA")
    
    # Load model and tokenizer (16-bit)
    model, tokenizer = load_model_and_tokenizer_16bit(config)
    
    # Apply LoRA adapters
    model = apply_lora_adapters_16bit(model, config)
    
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

