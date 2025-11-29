#!/usr/bin/env python3
"""
==============================================================================
Model Evaluation Script
==============================================================================

This script evaluates and compares base models with fine-tuned LoRA adapters.
It provides simple metrics and side-by-side comparison of model outputs.

⚠️  RUN ON KALI GPU ONLY ⚠️
This script requires an NVIDIA GPU with CUDA support.

Usage:
    # Compare base model vs fine-tuned adapter
    python evaluate_model.py \
        --base_model "unsloth/Llama-3.2-1B-Instruct-bnb-4bit" \
        --adapter_path "./outputs/qlora_example/lora_adapter" \
        --eval_dataset "datasets/sample_eval.jsonl"
    
    # Quick evaluation with just the adapter
    python evaluate_model.py \
        --adapter_path "./outputs/qlora_example/lora_adapter" \
        --eval_dataset "datasets/sample_eval.jsonl"
    
    # Custom number of samples
    python evaluate_model.py \
        --adapter_path "./outputs/qlora_example/lora_adapter" \
        --max_samples 5

Author: Your ML Pipeline
==============================================================================
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm import tqdm


# ==============================================================================
# Evaluation Interface
# ==============================================================================

def run_eval(model, tokenizer, dataset: List[Dict[str, Any]], 
             max_new_tokens: int = 256, 
             temperature: float = 0.1) -> List[Dict[str, Any]]:
    """
    Run evaluation on a dataset and return predictions.
    
    This is the main interface function that can be extended for 
    external benchmarks like lm-evaluation-harness.
    
    Args:
        model: The language model to evaluate
        tokenizer: The tokenizer for the model
        dataset: List of evaluation examples with 'instruction', 'input', 'output'
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (lower = more deterministic)
    
    Returns:
        List of dicts with 'instruction', 'expected', 'predicted', 'match'
    
    TODO: Integration with lm-evaluation-harness
        To integrate with lm-evaluation-harness, you can:
        1. Install: pip install lm-eval
        2. Create a custom task that uses this model
        3. Or export the model and run lm-eval directly
        
        Example:
        ```python
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM
        
        lm = HFLM(pretrained=model, tokenizer=tokenizer)
        results = evaluator.simple_evaluate(
            model=lm,
            tasks=["hellaswag", "arc_easy"],
            num_fewshot=0,
        )
        ```
    """
    from unsloth import FastLanguageModel
    
    # Enable inference mode for faster generation
    FastLanguageModel.for_inference(model)
    
    results = []
    
    for example in tqdm(dataset, desc="Evaluating"):
        instruction = example.get('instruction', '')
        input_text = example.get('input', '')
        expected = example.get('output', '')
        
        # Combine instruction and input
        if input_text:
            user_message = f"{instruction}\n\n{input_text}"
        else:
            user_message = instruction
        
        # Format as chat
        messages = [{"role": "user", "content": user_message}]
        
        # Apply chat template
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.eos_token_id,
            )
        
        # Decode only the new tokens
        generated_tokens = outputs[0][inputs['input_ids'].shape[1]:]
        predicted = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        
        # Check for match (simple exact match or fuzzy)
        exact_match = predicted.lower().strip() == expected.lower().strip()
        
        results.append({
            'instruction': instruction,
            'input': input_text,
            'expected': expected,
            'predicted': predicted,
            'exact_match': exact_match
        })
    
    return results


# ==============================================================================
# Metrics Computation
# ==============================================================================

def compute_metrics(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute evaluation metrics from results."""
    total = len(results)
    if total == 0:
        return {'exact_match': 0.0}
    
    exact_matches = sum(1 for r in results if r.get('exact_match', False))
    
    metrics = {
        'total_examples': total,
        'exact_match': exact_matches / total,
        'exact_match_count': exact_matches
    }
    
    # TODO: Add more sophisticated metrics
    # - BLEU score for translation tasks
    # - ROUGE score for summarization
    # - F1 for QA tasks
    # 
    # Example:
    # from rouge_score import rouge_scorer
    # scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    # for r in results:
    #     scores = scorer.score(r['expected'], r['predicted'])
    #     r['rouge1'] = scores['rouge1'].fmeasure
    #     r['rougeL'] = scores['rougeL'].fmeasure
    
    return metrics


def compute_length_match_score(expected: str, predicted: str) -> float:
    """Compute a simple length-based similarity score."""
    if not expected or not predicted:
        return 0.0
    
    len_ratio = min(len(predicted), len(expected)) / max(len(predicted), len(expected))
    return len_ratio


def compute_word_overlap(expected: str, predicted: str) -> float:
    """Compute word overlap ratio between expected and predicted."""
    if not expected or not predicted:
        return 0.0
    
    expected_words = set(expected.lower().split())
    predicted_words = set(predicted.lower().split())
    
    if not expected_words:
        return 0.0
    
    overlap = expected_words & predicted_words
    return len(overlap) / len(expected_words)


# ==============================================================================
# Model Loading
# ==============================================================================

def load_base_model(model_name: str, max_seq_length: int = 2048):
    """Load the base model without any adapters."""
    from unsloth import FastLanguageModel
    
    print(f"\nLoading base model: {model_name}")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )
    
    return model, tokenizer


def load_finetuned_model(adapter_path: str, max_seq_length: int = 2048):
    """Load a fine-tuned model from adapter weights."""
    from unsloth import FastLanguageModel
    from peft import PeftModel
    
    # Load adapter config to get base model name
    adapter_config_path = os.path.join(adapter_path, 'adapter_config.json')
    
    if os.path.exists(adapter_config_path):
        with open(adapter_config_path, 'r') as f:
            adapter_config = json.load(f)
        base_model_name = adapter_config.get('base_model_name_or_path')
        print(f"\nDetected base model from adapter: {base_model_name}")
    else:
        # Try to load from the adapter path directly
        base_model_name = adapter_path
        print(f"\nNo adapter config found, using path as model: {adapter_path}")
    
    # Load base model
    print(f"Loading base model: {base_model_name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )
    
    # Load and apply adapter
    print(f"Loading adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    
    return model, tokenizer, base_model_name


# ==============================================================================
# Dataset Loading
# ==============================================================================

def load_eval_dataset(dataset_path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load evaluation dataset from file."""
    print(f"\nLoading evaluation dataset: {dataset_path}")
    
    data = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        if dataset_path.endswith('.jsonl'):
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        else:
            data = json.load(f)
    
    if max_samples and len(data) > max_samples:
        data = data[:max_samples]
        print(f"Limited to {max_samples} samples")
    
    print(f"Loaded {len(data)} evaluation examples")
    return data


# ==============================================================================
# Comparison and Reporting
# ==============================================================================

def compare_models(base_results: List[Dict], finetuned_results: List[Dict]) -> Dict[str, Any]:
    """Compare results from base and fine-tuned models."""
    comparison = {
        'base_metrics': compute_metrics(base_results),
        'finetuned_metrics': compute_metrics(finetuned_results),
        'examples': []
    }
    
    for base, finetuned in zip(base_results, finetuned_results):
        example_comparison = {
            'instruction': base['instruction'],
            'input': base.get('input', ''),
            'expected': base['expected'],
            'base_prediction': base['predicted'],
            'finetuned_prediction': finetuned['predicted'],
            'base_match': base.get('exact_match', False),
            'finetuned_match': finetuned.get('exact_match', False),
        }
        comparison['examples'].append(example_comparison)
    
    return comparison


def print_comparison_report(comparison: Dict[str, Any], max_examples: int = 5):
    """Print a formatted comparison report."""
    print("\n" + "=" * 70)
    print("EVALUATION COMPARISON REPORT")
    print("=" * 70)
    
    base_metrics = comparison['base_metrics']
    ft_metrics = comparison['finetuned_metrics']
    
    print("\n📊 METRICS SUMMARY")
    print("-" * 40)
    print(f"{'Metric':<25} {'Base':<15} {'Fine-tuned':<15}")
    print("-" * 40)
    print(f"{'Exact Match':<25} {base_metrics.get('exact_match', 0):.2%}         {ft_metrics.get('exact_match', 0):.2%}")
    print(f"{'Total Examples':<25} {base_metrics.get('total_examples', 0):<15} {ft_metrics.get('total_examples', 0):<15}")
    
    improvement = ft_metrics.get('exact_match', 0) - base_metrics.get('exact_match', 0)
    if improvement > 0:
        print(f"\n✅ Fine-tuned model improved by {improvement:.2%}")
    elif improvement < 0:
        print(f"\n⚠️ Fine-tuned model decreased by {abs(improvement):.2%}")
    else:
        print("\n➡️ No change in exact match score")
    
    print("\n" + "=" * 70)
    print("EXAMPLE COMPARISONS")
    print("=" * 70)
    
    examples = comparison.get('examples', [])[:max_examples]
    
    for i, ex in enumerate(examples, 1):
        print(f"\n--- Example {i} ---")
        print(f"📝 Instruction: {ex['instruction'][:100]}...")
        if ex.get('input'):
            print(f"📥 Input: {ex['input'][:50]}...")
        print(f"✓ Expected: {ex['expected'][:100]}...")
        print(f"🔵 Base: {ex['base_prediction'][:100]}..." + (" ✓" if ex['base_match'] else " ✗"))
        print(f"🟢 Fine-tuned: {ex['finetuned_prediction'][:100]}..." + (" ✓" if ex['finetuned_match'] else " ✗"))
    
    if len(comparison.get('examples', [])) > max_examples:
        print(f"\n... and {len(comparison['examples']) - max_examples} more examples")
    
    print("\n" + "=" * 70)


def save_results(results: Dict[str, Any], output_path: str):
    """Save evaluation results to JSON file."""
    results['timestamp'] = datetime.now().isoformat()
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Results saved to: {output_path}")


# ==============================================================================
# Main Entry Point
# ==============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate and compare base vs fine-tuned models",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--base_model', type=str, default=None,
        help='Base model name (auto-detected from adapter if not specified)'
    )
    parser.add_argument(
        '--adapter_path', type=str, required=True,
        help='Path to the fine-tuned LoRA adapter'
    )
    parser.add_argument(
        '--eval_dataset', type=str, default='datasets/sample_eval.jsonl',
        help='Path to evaluation dataset (JSONL format)'
    )
    parser.add_argument(
        '--output_path', type=str, default=None,
        help='Path to save results JSON (default: adapter_path/eval_results.json)'
    )
    parser.add_argument(
        '--max_samples', type=int, default=None,
        help='Maximum number of samples to evaluate'
    )
    parser.add_argument(
        '--max_new_tokens', type=int, default=256,
        help='Maximum tokens to generate per response'
    )
    parser.add_argument(
        '--max_seq_length', type=int, default=2048,
        help='Maximum sequence length for the model'
    )
    parser.add_argument(
        '--compare_base', action='store_true', default=True,
        help='Compare with base model (default: True)'
    )
    parser.add_argument(
        '--no_compare_base', action='store_false', dest='compare_base',
        help='Skip comparison with base model'
    )
    
    return parser.parse_args()


def main():
    """Main evaluation pipeline."""
    args = parse_args()
    
    print("=" * 60)
    print("Model Evaluation Script")
    print("=" * 60)
    
    # Check CUDA
    if torch.cuda.is_available():
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ WARNING: CUDA not available. Evaluation will be slow.")
    
    # Load evaluation dataset
    eval_data = load_eval_dataset(args.eval_dataset, args.max_samples)
    
    # Load fine-tuned model
    finetuned_model, tokenizer, base_model_name = load_finetuned_model(
        args.adapter_path, 
        args.max_seq_length
    )
    
    # Run evaluation on fine-tuned model
    print("\n" + "=" * 40)
    print("Evaluating FINE-TUNED model...")
    print("=" * 40)
    finetuned_results = run_eval(
        finetuned_model, 
        tokenizer, 
        eval_data,
        max_new_tokens=args.max_new_tokens
    )
    finetuned_metrics = compute_metrics(finetuned_results)
    
    # Free memory
    del finetuned_model
    torch.cuda.empty_cache()
    
    results = {
        'finetuned': {
            'adapter_path': args.adapter_path,
            'metrics': finetuned_metrics,
            'results': finetuned_results
        }
    }
    
    # Compare with base model if requested
    if args.compare_base:
        base_model_name = args.base_model or base_model_name
        
        print("\n" + "=" * 40)
        print("Evaluating BASE model for comparison...")
        print("=" * 40)
        
        base_model, tokenizer = load_base_model(base_model_name, args.max_seq_length)
        base_results = run_eval(
            base_model, 
            tokenizer, 
            eval_data,
            max_new_tokens=args.max_new_tokens
        )
        base_metrics = compute_metrics(base_results)
        
        results['base'] = {
            'model_name': base_model_name,
            'metrics': base_metrics,
            'results': base_results
        }
        
        # Generate comparison
        comparison = compare_models(base_results, finetuned_results)
        results['comparison'] = comparison
        
        # Print comparison report
        print_comparison_report(comparison)
        
        del base_model
        torch.cuda.empty_cache()
    else:
        # Just print fine-tuned results
        print("\n📊 Fine-tuned Model Metrics:")
        print(f"  Exact Match: {finetuned_metrics.get('exact_match', 0):.2%}")
        print(f"  Total Examples: {finetuned_metrics.get('total_examples', 0)}")
    
    # Save results
    output_path = args.output_path or os.path.join(
        os.path.dirname(args.adapter_path), 
        'eval_results.json'
    )
    save_results(results, output_path)
    
    print("\n✅ Evaluation complete!")


if __name__ == '__main__':
    main()

