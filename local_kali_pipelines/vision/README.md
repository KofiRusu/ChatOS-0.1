# Vision Stack: LLaVA + Unsloth

> ⚠️ **ADVANCED / OPTIONAL** - This section is for vision-language models.
> These models require more VRAM than text-only models.

## Overview

This subfolder contains tools for working with vision-language models (VLMs) using Unsloth's optimizations. The main model family supported is **LLaVA** (Large Language and Vision Assistant).

## What is LLaVA?

LLaVA combines a vision encoder (like CLIP) with a language model to understand and generate text about images. It can:

- Describe images in detail
- Answer questions about visual content
- Extract information from charts, diagrams, and documents
- Perform visual reasoning tasks

## How LLaVA + Unsloth + BitsAndBytes Work Together

```
┌─────────────────────────────────────────────────────────────────┐
│                        LLaVA Architecture                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌──────────────┐     ┌────────────────┐     ┌──────────────┐  │
│   │    Image     │ ──► │  CLIP Vision   │ ──► │   Projector  │  │
│   │   (Input)    │     │    Encoder     │     │    Layer     │  │
│   └──────────────┘     └────────────────┘     └──────┬───────┘  │
│                                                       │          │
│                                                       ▼          │
│   ┌──────────────┐                           ┌──────────────┐   │
│   │    Text      │ ─────────────────────────►│   Language   │   │
│   │  (Prompt)    │                           │    Model     │   │
│   └──────────────┘                           │  (4-bit/LoRA)│   │
│                                               └──────┬───────┘   │
│                                                       │          │
│                                                       ▼          │
│                                               ┌──────────────┐   │
│                                               │   Response   │   │
│                                               │   (Output)   │   │
│                                               └──────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘

Where Unsloth & BitsAndBytes fit:
- BitsAndBytes: Quantizes the language model to 4-bit, reducing VRAM usage by ~4x
- Unsloth: Optimizes training/inference with fused kernels, 2-3x speed improvement
- Together: Enable running/training 7B+ VLMs on consumer GPUs (8-16GB VRAM)
```

## VRAM Requirements

| Model | Parameters | 4-bit VRAM | Notes |
|-------|------------|------------|-------|
| LLaVA-1.6-Vicuna-7B | 7B | ~6-8GB | Fits on 8GB GPU |
| LLaVA-1.6-Vicuna-13B | 13B | ~10-12GB | Needs 12GB+ GPU |
| LLaVA-NeXT-Llama-3-8B | 8B | ~7-9GB | Fits on 8GB with care |
| Llava-v1.5-7b | 7B | ~5-7GB | Fits well on 8GB GPU |

> **Note for 8GB VRAM**: Use smaller batch sizes, shorter context, and gradient checkpointing.

## Getting Started

### 1. Install Vision Dependencies

```bash
pip install -r requirements_vision.txt
```

### 2. Run the Demo

```bash
# ⚠️ RUN ON KALI GPU ONLY
python run_llava_demo.py --image /path/to/your/image.jpg
```

### 3. Try with Sample Image

```bash
# Download a sample image first
curl -o sample_image.jpg "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/300px-PNG_transparency_demonstration_1.png"

# Run demo
python run_llava_demo.py --image sample_image.jpg
```

## Files in This Directory

- `README.md` - This documentation
- `requirements_vision.txt` - Extra dependencies for vision models
- `run_llava_demo.py` - Demo script for image captioning/QA

## Advanced: Fine-tuning LLaVA

Fine-tuning vision-language models is more complex than text-only models. Key considerations:

1. **Dataset Format**: Need image-text pairs with proper formatting
2. **VRAM Usage**: Higher than text-only due to vision encoder
3. **Training Time**: Longer due to image processing

Example dataset format for LLaVA:
```json
{
  "image": "path/to/image.jpg",
  "conversations": [
    {"from": "human", "value": "<image>\nDescribe this image."},
    {"from": "gpt", "value": "This image shows..."}
  ]
}
```

For full fine-tuning instructions, see the Unsloth documentation:
https://github.com/unslothai/unsloth#vision-models

## CLIP Interrogator (Optional)

CLIP Interrogator is a tool that generates text prompts from images - the reverse of image generation. It can be useful for:

- Creating training data descriptions
- Understanding what features CLIP sees in images
- Generating prompts for Stable Diffusion

To use CLIP Interrogator:
```bash
pip install clip-interrogator
```

```python
from clip_interrogator import Config, Interrogator

ci = Interrogator(Config(clip_model_name="ViT-L-14/openai"))
description = ci.interrogate(image)
print(description)
```

## Troubleshooting

### Out of Memory (OOM)

- Reduce image resolution (resize before processing)
- Use a smaller model variant
- Reduce batch size to 1
- Enable gradient checkpointing

### Slow Inference

- Ensure you're running on GPU (`torch.cuda.is_available()`)
- Check that Flash Attention is installed
- Use 4-bit quantization

### Poor Image Understanding

- Try different prompts
- Use higher resolution images
- Check if the model supports your image format

## References

- [LLaVA Official Repo](https://github.com/haotian-liu/LLaVA)
- [Unsloth Vision Models](https://github.com/unslothai/unsloth#vision-models)
- [CLIP Interrogator](https://github.com/pharmapsychotic/clip-interrogator)

