#!/usr/bin/env python3
"""
==============================================================================
LLaVA Vision-Language Model Demo
==============================================================================

This script demonstrates how to use LLaVA (Large Language and Vision Assistant)
with Unsloth's optimizations for image understanding tasks.

⚠️  RUN ON KALI GPU ONLY ⚠️
Vision models require significant VRAM (6-8GB minimum for 7B models).

Features:
- Image captioning: Describe what's in an image
- Visual Q&A: Answer questions about images
- Document understanding: Extract text/info from screenshots, charts

Usage:
    # Basic image captioning
    python run_llava_demo.py --image path/to/image.jpg
    
    # Custom prompt
    python run_llava_demo.py --image path/to/image.jpg \
        --prompt "What objects can you see in this image?"
    
    # Interactive mode
    python run_llava_demo.py --image path/to/image.jpg --interactive

Author: Your ML Pipeline
==============================================================================
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import torch
from PIL import Image


def check_environment():
    """Check that the environment is properly set up for vision models."""
    print("=" * 60)
    print("Checking vision environment...")
    print("=" * 60)
    
    # Check CUDA
    if torch.cuda.is_available():
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"✓ VRAM: {vram:.2f} GB")
        
        if vram < 6:
            print("⚠️ WARNING: Less than 6GB VRAM. Vision models may not fit.")
    else:
        print("✗ CUDA not available. Vision models require GPU.")
        sys.exit(1)
    
    # Check PIL
    try:
        from PIL import Image
        print("✓ Pillow installed")
    except ImportError:
        print("✗ Pillow not installed. Run: pip install Pillow")
        sys.exit(1)
    
    # Check Unsloth
    try:
        from unsloth import FastVisionModel
        print("✓ Unsloth vision support available")
    except ImportError:
        try:
            from unsloth import FastLanguageModel
            print("⚠️ Unsloth installed but FastVisionModel not found")
            print("   You may need to update Unsloth for vision support")
        except ImportError:
            print("✗ Unsloth not installed")
            sys.exit(1)
    
    print("=" * 60)
    print()


def load_llava_model(model_name: str = "unsloth/llava-v1.6-mistral-7b-hf-bnb-4bit"):
    """
    Load a LLaVA model with Unsloth optimizations.
    
    Recommended models for 8GB VRAM:
    - "unsloth/llava-v1.6-mistral-7b-hf-bnb-4bit" (7B, ~6-8GB)
    - "unsloth/llava-1.5-7b-hf-bnb-4bit" (7B, ~5-7GB)
    
    Larger models (need 12GB+ VRAM):
    - "unsloth/llava-v1.6-vicuna-13b-hf-bnb-4bit" (13B)
    """
    print(f"\n🔄 Loading LLaVA model: {model_name}")
    print("   This may take a minute on first run (downloading weights)...")
    
    try:
        # Try the newer FastVisionModel API
        from unsloth import FastVisionModel
        
        model, tokenizer = FastVisionModel.from_pretrained(
            model_name=model_name,
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
        )
        
        # Enable inference mode
        FastVisionModel.for_inference(model)
        
        print(f"✓ Model loaded successfully")
        return model, tokenizer, "vision"
        
    except (ImportError, AttributeError):
        # Fall back to transformers LlavaForConditionalGeneration
        print("   FastVisionModel not available, using transformers...")
        
        from transformers import LlavaForConditionalGeneration, AutoProcessor
        
        model = LlavaForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            load_in_4bit=True,
        )
        
        processor = AutoProcessor.from_pretrained(model_name)
        
        print(f"✓ Model loaded successfully")
        return model, processor, "transformers"


def load_image(image_path: str) -> Image.Image:
    """Load and prepare an image for the model."""
    print(f"\n📷 Loading image: {image_path}")
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Load image
    image = Image.open(image_path)
    
    # Convert to RGB if necessary
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    print(f"   Size: {image.size[0]}x{image.size[1]}")
    print(f"   Mode: {image.mode}")
    
    return image


def generate_caption_vision(model, tokenizer, image: Image.Image, prompt: str) -> str:
    """Generate a response using FastVisionModel."""
    from unsloth import FastVisionModel
    
    # Format the conversation
    messages = [
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": prompt}
        ]}
    ]
    
    # Apply chat template
    input_text = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
    )
    
    # Prepare inputs
    inputs = tokenizer(
        image,
        input_text,
        add_special_tokens=False,
        return_tensors="pt",
    ).to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            do_sample=True,
            use_cache=True,
        )
    
    # Decode
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract just the assistant's response
    if "assistant" in response.lower():
        response = response.split("assistant")[-1].strip()
    
    return response


def generate_caption_transformers(model, processor, image: Image.Image, prompt: str) -> str:
    """Generate a response using transformers LlavaProcessor."""
    # Format prompt for LLaVA
    formatted_prompt = f"USER: <image>\n{prompt}\nASSISTANT:"
    
    # Process inputs
    inputs = processor(
        text=formatted_prompt,
        images=image,
        return_tensors="pt"
    ).to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
        )
    
    # Decode
    response = processor.decode(outputs[0], skip_special_tokens=True)
    
    # Extract just the assistant's response
    if "ASSISTANT:" in response:
        response = response.split("ASSISTANT:")[-1].strip()
    
    return response


def run_interactive(model, tokenizer_or_processor, image: Image.Image, model_type: str):
    """Run interactive Q&A session about the image."""
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE")
    print("=" * 60)
    print("Ask questions about the image. Type 'quit' to exit.\n")
    
    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nExiting...")
            break
        
        if not prompt:
            continue
        
        if prompt.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        print("\nThinking...", end=" ", flush=True)
        
        if model_type == "vision":
            response = generate_caption_vision(model, tokenizer_or_processor, image, prompt)
        else:
            response = generate_caption_transformers(model, tokenizer_or_processor, image, prompt)
        
        print(f"\r🤖 LLaVA: {response}\n")


def main():
    parser = argparse.ArgumentParser(
        description="LLaVA Vision-Language Model Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--image', type=str, required=True,
        help='Path to the image file'
    )
    parser.add_argument(
        '--prompt', type=str, default="Describe this image in detail.",
        help='Prompt/question about the image'
    )
    parser.add_argument(
        '--model', type=str, default="unsloth/llava-v1.6-mistral-7b-hf-bnb-4bit",
        help='Model name or path'
    )
    parser.add_argument(
        '--interactive', action='store_true',
        help='Run in interactive Q&A mode'
    )
    
    args = parser.parse_args()
    
    # Check environment
    check_environment()
    
    # Load image
    image = load_image(args.image)
    
    # Load model
    model, tokenizer_or_processor, model_type = load_llava_model(args.model)
    
    # Print GPU memory usage
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        print(f"\n💾 GPU memory used: {allocated:.2f} GB")
    
    if args.interactive:
        # Interactive mode
        run_interactive(model, tokenizer_or_processor, image, model_type)
    else:
        # Single generation
        print(f"\n📝 Prompt: {args.prompt}")
        print("\n🤖 Generating response...")
        
        if model_type == "vision":
            response = generate_caption_vision(model, tokenizer_or_processor, image, args.prompt)
        else:
            response = generate_caption_transformers(model, tokenizer_or_processor, image, args.prompt)
        
        print("\n" + "=" * 60)
        print("RESPONSE")
        print("=" * 60)
        print(response)
        print("=" * 60)


if __name__ == '__main__':
    main()

