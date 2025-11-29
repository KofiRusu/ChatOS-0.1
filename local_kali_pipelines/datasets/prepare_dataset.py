#!/usr/bin/env python3
"""
==============================================================================
Dataset Preparation Utility
==============================================================================

This script converts various data formats into a standardized format for
fine-tuning with Unsloth.

Features:
- Converts CSV, JSON, JSONL files to training-ready format
- Validates and cleans data (removes empty rows, fixes encoding)
- Splits data into train/validation sets
- Supports column remapping for different dataset schemas

Usage:
    # Basic conversion
    python prepare_dataset.py --input data.csv --output train.jsonl
    
    # With train/val split
    python prepare_dataset.py --input data.csv --output train.jsonl --split 0.1
    
    # With column remapping
    python prepare_dataset.py --input data.csv --output train.jsonl \
        --instruction_col "question" --output_col "answer"

Author: Your ML Pipeline
==============================================================================
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_csv(file_path: str) -> List[Dict[str, Any]]:
    """Load data from a CSV file."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(dict(row))
    return data


def load_json(file_path: str) -> List[Dict[str, Any]]:
    """Load data from a JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    else:
        raise ValueError("JSON file must contain a list of objects")


def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """Load data from a JSONL file (one JSON object per line)."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"Warning: Skipping invalid JSON on line {line_num}: {e}")
    return data


def load_data(file_path: str) -> List[Dict[str, Any]]:
    """Load data from file, auto-detecting format."""
    file_path = str(file_path)
    
    if file_path.endswith('.csv'):
        print(f"Loading CSV file: {file_path}")
        return load_csv(file_path)
    elif file_path.endswith('.jsonl'):
        print(f"Loading JSONL file: {file_path}")
        return load_jsonl(file_path)
    elif file_path.endswith('.json'):
        print(f"Loading JSON file: {file_path}")
        return load_json(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path}")


def remap_columns(
    data: List[Dict[str, Any]],
    instruction_col: str = "instruction",
    input_col: str = "input",
    output_col: str = "output",
    system_col: str = "system"
) -> List[Dict[str, Any]]:
    """Remap columns to standard Alpaca format."""
    remapped = []
    
    for i, row in enumerate(data):
        new_row = {
            "instruction": row.get(instruction_col, ""),
            "input": row.get(input_col, ""),
            "output": row.get(output_col, ""),
        }
        
        # Include system if present
        if system_col in row and row[system_col]:
            new_row["system"] = row[system_col]
        
        remapped.append(new_row)
    
    return remapped


def validate_and_clean(data: List[Dict[str, Any]], format_type: str = "alpaca") -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Validate data and remove invalid rows."""
    valid_data = []
    stats = {
        "total": len(data),
        "valid": 0,
        "empty_instruction": 0,
        "empty_output": 0,
        "other_issues": 0
    }
    
    for row in data:
        if format_type == "alpaca":
            # Check required fields
            instruction = str(row.get("instruction", "")).strip()
            output = str(row.get("output", "")).strip()
            
            if not instruction:
                stats["empty_instruction"] += 1
                continue
            
            if not output:
                stats["empty_output"] += 1
                continue
            
            # Clean and store
            valid_row = {
                "instruction": instruction,
                "input": str(row.get("input", "")).strip(),
                "output": output
            }
            
            if "system" in row and row["system"]:
                valid_row["system"] = str(row["system"]).strip()
            
            valid_data.append(valid_row)
            stats["valid"] += 1
        
        elif format_type == "completion":
            text = str(row.get("text", "")).strip()
            if text:
                valid_data.append({"text": text})
                stats["valid"] += 1
            else:
                stats["other_issues"] += 1
        
        else:
            valid_data.append(row)
            stats["valid"] += 1
    
    return valid_data, stats


def split_dataset(
    data: List[Dict[str, Any]],
    split_ratio: float = 0.1,
    seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split dataset into train and validation sets."""
    random.seed(seed)
    shuffled = data.copy()
    random.shuffle(shuffled)
    
    split_idx = int(len(shuffled) * (1 - split_ratio))
    train_data = shuffled[:split_idx]
    val_data = shuffled[split_idx:]
    
    return train_data, val_data


def truncate_text(text: str, max_length: int) -> str:
    """Truncate text to maximum length."""
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."


def save_jsonl(data: List[Dict[str, Any]], file_path: str):
    """Save data as JSONL file."""
    with open(file_path, 'w', encoding='utf-8') as f:
        for row in data:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f"Saved {len(data)} examples to: {file_path}")


def save_json(data: List[Dict[str, Any]], file_path: str):
    """Save data as JSON file."""
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(data)} examples to: {file_path}")


def print_sample(data: List[Dict[str, Any]], n: int = 2):
    """Print sample entries from the dataset."""
    print("\n📝 Sample entries:")
    print("-" * 50)
    for i, row in enumerate(data[:n]):
        print(f"\nExample {i + 1}:")
        for key, value in row.items():
            value_str = str(value)
            if len(value_str) > 100:
                value_str = value_str[:100] + "..."
            print(f"  {key}: {value_str}")
    print("-" * 50)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare and convert datasets for fine-tuning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic CSV to JSONL conversion
    python prepare_dataset.py --input data.csv --output train.jsonl
    
    # With validation split (10%)
    python prepare_dataset.py --input data.csv --output train.jsonl --split 0.1
    
    # Remap columns from your format to Alpaca format
    python prepare_dataset.py --input data.csv --output train.jsonl \\
        --instruction_col "question" \\
        --output_col "answer"
    
    # Limit to first N samples (for testing)
    python prepare_dataset.py --input data.csv --output train.jsonl --max_samples 100
        """
    )
    
    # Input/Output
    parser.add_argument(
        '--input', '-i', type=str, required=True,
        help='Input file path (CSV, JSON, or JSONL)'
    )
    parser.add_argument(
        '--output', '-o', type=str, required=True,
        help='Output file path (will create JSONL)'
    )
    
    # Format options
    parser.add_argument(
        '--format', type=str, default='alpaca',
        choices=['alpaca', 'completion', 'passthrough'],
        help='Output format type (default: alpaca)'
    )
    
    # Column remapping
    parser.add_argument(
        '--instruction_col', type=str, default='instruction',
        help='Source column name for instruction (default: instruction)'
    )
    parser.add_argument(
        '--input_col', type=str, default='input',
        help='Source column name for input context (default: input)'
    )
    parser.add_argument(
        '--output_col', type=str, default='output',
        help='Source column name for output/response (default: output)'
    )
    parser.add_argument(
        '--system_col', type=str, default='system',
        help='Source column name for system prompt (default: system)'
    )
    
    # Processing options
    parser.add_argument(
        '--split', type=float, default=0.0,
        help='Validation split ratio (0.0-0.5, default: 0 = no split)'
    )
    parser.add_argument(
        '--max_samples', type=int, default=None,
        help='Maximum number of samples to process'
    )
    parser.add_argument(
        '--max_length', type=int, default=None,
        help='Maximum character length for any field'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed for shuffling and splitting'
    )
    parser.add_argument(
        '--no_shuffle', action='store_true',
        help='Do not shuffle data before splitting'
    )
    
    args = parser.parse_args()
    
    # Load data
    print(f"\n{'='*60}")
    print("Dataset Preparation Utility")
    print(f"{'='*60}\n")
    
    data = load_data(args.input)
    print(f"Loaded {len(data)} rows")
    
    # Remap columns if needed
    if args.format == 'alpaca':
        if (args.instruction_col != 'instruction' or 
            args.input_col != 'input' or 
            args.output_col != 'output'):
            print(f"\nRemapping columns:")
            print(f"  {args.instruction_col} -> instruction")
            print(f"  {args.input_col} -> input")
            print(f"  {args.output_col} -> output")
            data = remap_columns(
                data,
                instruction_col=args.instruction_col,
                input_col=args.input_col,
                output_col=args.output_col,
                system_col=args.system_col
            )
    
    # Validate and clean
    print("\nValidating data...")
    data, stats = validate_and_clean(data, args.format)
    print(f"  Total rows: {stats['total']}")
    print(f"  Valid rows: {stats['valid']}")
    if stats['empty_instruction'] > 0:
        print(f"  Removed (empty instruction): {stats['empty_instruction']}")
    if stats['empty_output'] > 0:
        print(f"  Removed (empty output): {stats['empty_output']}")
    
    # Truncate if needed
    if args.max_length:
        print(f"\nTruncating fields to {args.max_length} characters...")
        for row in data:
            for key in row:
                if isinstance(row[key], str):
                    row[key] = truncate_text(row[key], args.max_length)
    
    # Limit samples if needed
    if args.max_samples and len(data) > args.max_samples:
        if not args.no_shuffle:
            random.seed(args.seed)
            random.shuffle(data)
        data = data[:args.max_samples]
        print(f"\nLimited to {args.max_samples} samples")
    
    # Split if requested
    if args.split > 0:
        print(f"\nSplitting data ({1-args.split:.0%} train, {args.split:.0%} val)...")
        train_data, val_data = split_dataset(data, args.split, args.seed)
        
        # Save train set
        save_jsonl(train_data, args.output)
        
        # Save validation set
        val_output = args.output.replace('.jsonl', '_val.jsonl')
        if val_output == args.output:
            val_output = args.output + '.val'
        save_jsonl(val_data, val_output)
        
        print_sample(train_data)
    else:
        # Save single file
        save_jsonl(data, args.output)
        print_sample(data)
    
    print("\n✅ Dataset preparation complete!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

