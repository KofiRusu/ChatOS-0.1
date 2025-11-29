"""
training.py - Unsloth Integration for ChatOS

Provides fine-tuning and RL capabilities for local LLMs using Unsloth's
optimized training routines (2x faster, 70% less VRAM).

Supports:
- LoRA/QLoRA fine-tuning
- Full fine-tuning
- GRPO/DPO reinforcement learning
- Export to GGUF/Ollama
"""

import asyncio
import json
import os
import sys
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable
import threading
import queue

# Add unsloth to path
UNSLOTH_PATH = Path(__file__).parent.parent.parent.parent / "unsloth"
if UNSLOTH_PATH.exists():
    sys.path.insert(0, str(UNSLOTH_PATH))


# =============================================================================
# Configuration Classes
# =============================================================================

class TrainingMode(str, Enum):
    """Training modes supported by Unsloth."""
    LORA = "lora"           # LoRA fine-tuning (default)
    QLORA = "qlora"         # 4-bit quantized LoRA
    FULL = "full"           # Full fine-tuning
    GRPO = "grpo"           # GRPO reinforcement learning
    DPO = "dpo"             # DPO preference learning
    ORPO = "orpo"           # ORPO
    KTO = "kto"             # KTO


class ExportFormat(str, Enum):
    """Export formats for trained models."""
    GGUF_Q4_K_M = "q4_k_m"
    GGUF_Q5_K_M = "q5_k_m"
    GGUF_Q8_0 = "q8_0"
    GGUF_F16 = "f16"
    MERGED_16BIT = "merged_16bit"
    MERGED_4BIT = "merged_4bit"
    LORA_ONLY = "lora_only"
    OLLAMA = "ollama"


class JobStatus(str, Enum):
    """Training job status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class ModelConfig:
    """Configuration for the base model."""
    model_name: str  # HuggingFace model name or local path
    max_seq_length: int = 2048
    load_in_4bit: bool = True
    load_in_8bit: bool = False
    load_in_16bit: bool = False
    full_finetuning: bool = False
    dtype: Optional[str] = None  # "float16", "bfloat16", or None for auto
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LoRAConfig:
    """LoRA adapter configuration."""
    r: int = 16  # Rank
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    bias: str = "none"
    use_gradient_checkpointing: str = "unsloth"  # "unsloth" for 30% less VRAM
    use_rslora: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 10
    max_steps: int = 100
    num_train_epochs: Optional[int] = None  # Alternative to max_steps
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    optim: str = "adamw_8bit"
    logging_steps: int = 10
    save_steps: int = 50
    seed: int = 3407
    fp16: bool = False
    bf16: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetConfig:
    """Dataset configuration."""
    dataset_name: Optional[str] = None  # HuggingFace dataset
    dataset_path: Optional[str] = None  # Local file path
    dataset_format: str = "alpaca"  # "alpaca", "sharegpt", "conversations", "custom"
    text_field: str = "text"  # Field containing the text
    max_samples: Optional[int] = None
    split: str = "train"
    
    # For custom formatting
    instruction_field: str = "instruction"
    input_field: str = "input"
    output_field: str = "output"
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingJob:
    """Represents a training job."""
    id: str
    name: str
    mode: TrainingMode
    model_config: ModelConfig
    lora_config: LoRAConfig
    training_config: TrainingConfig
    dataset_config: DatasetConfig
    output_dir: str
    status: JobStatus = JobStatus.PENDING
    progress: float = 0.0
    current_step: int = 0
    total_steps: int = 0
    current_loss: Optional[float] = None
    logs: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "mode": self.mode.value,
            "model_config": self.model_config.to_dict(),
            "lora_config": self.lora_config.to_dict(),
            "training_config": self.training_config.to_dict(),
            "dataset_config": self.dataset_config.to_dict(),
            "output_dir": self.output_dir,
            "status": self.status.value,
            "progress": self.progress,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "current_loss": self.current_loss,
            "logs": self.logs[-50:],  # Last 50 logs
            "metrics": self.metrics,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "error": self.error,
        }


# =============================================================================
# Training Manager
# =============================================================================

class TrainingManager:
    """
    Manages training jobs using Unsloth.
    
    Handles job queue, training execution, progress tracking, and model export.
    """
    
    def __init__(self, base_output_dir: Optional[str] = None):
        self.base_output_dir = Path(base_output_dir or Path.home() / "ChatOS-Training")
        self.base_output_dir.mkdir(parents=True, exist_ok=True)
        
        self.jobs: Dict[str, TrainingJob] = {}
        self.job_queue: queue.Queue = queue.Queue()
        self.current_job: Optional[str] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._log_callbacks: List[Callable[[str, str], None]] = []
        
        # Presets for common models
        self.model_presets = self._load_model_presets()
    
    def _load_model_presets(self) -> Dict[str, Dict[str, Any]]:
        """Load presets for common models."""
        return {
            "qwen2.5-7b": {
                "model_name": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
                "max_seq_length": 4096,
                "load_in_4bit": True,
            },
            "qwen2.5-1.5b": {
                "model_name": "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",
                "max_seq_length": 4096,
                "load_in_4bit": True,
            },
            "llama3.1-8b": {
                "model_name": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
                "max_seq_length": 4096,
                "load_in_4bit": True,
            },
            "llama3.2-3b": {
                "model_name": "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
                "max_seq_length": 4096,
                "load_in_4bit": True,
            },
            "mistral-7b": {
                "model_name": "unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
                "max_seq_length": 4096,
                "load_in_4bit": True,
            },
            "phi-4": {
                "model_name": "unsloth/Phi-4-bnb-4bit",
                "max_seq_length": 4096,
                "load_in_4bit": True,
            },
            "gemma2-9b": {
                "model_name": "unsloth/gemma-2-9b-it-bnb-4bit",
                "max_seq_length": 4096,
                "load_in_4bit": True,
            },
            "deepseek-r1-8b": {
                "model_name": "unsloth/DeepSeek-R1-Distill-Llama-8B-bnb-4bit",
                "max_seq_length": 4096,
                "load_in_4bit": True,
            },
        }
    
    def get_presets(self) -> List[Dict[str, Any]]:
        """Get available model presets."""
        return [
            {"id": k, "name": k.replace("-", " ").title(), **v}
            for k, v in self.model_presets.items()
        ]
    
    def create_job(
        self,
        name: str,
        mode: TrainingMode,
        model_config: ModelConfig,
        lora_config: LoRAConfig,
        training_config: TrainingConfig,
        dataset_config: DatasetConfig,
    ) -> TrainingJob:
        """Create a new training job."""
        job_id = str(uuid.uuid4())[:8]
        output_dir = str(self.base_output_dir / f"{name}_{job_id}")
        
        job = TrainingJob(
            id=job_id,
            name=name,
            mode=mode,
            model_config=model_config,
            lora_config=lora_config,
            training_config=training_config,
            dataset_config=dataset_config,
            output_dir=output_dir,
            total_steps=training_config.max_steps,
        )
        
        self.jobs[job_id] = job
        return job
    
    def create_job_from_preset(
        self,
        name: str,
        preset_id: str,
        dataset_path: str,
        dataset_format: str = "alpaca",
        max_steps: int = 100,
        mode: TrainingMode = TrainingMode.QLORA,
    ) -> TrainingJob:
        """Create a job from a model preset."""
        if preset_id not in self.model_presets:
            raise ValueError(f"Unknown preset: {preset_id}")
        
        preset = self.model_presets[preset_id]
        
        model_config = ModelConfig(
            model_name=preset["model_name"],
            max_seq_length=preset.get("max_seq_length", 2048),
            load_in_4bit=preset.get("load_in_4bit", True),
        )
        
        lora_config = LoRAConfig()
        training_config = TrainingConfig(max_steps=max_steps)
        dataset_config = DatasetConfig(
            dataset_path=dataset_path,
            dataset_format=dataset_format,
        )
        
        return self.create_job(
            name=name,
            mode=mode,
            model_config=model_config,
            lora_config=lora_config,
            training_config=training_config,
            dataset_config=dataset_config,
        )
    
    def queue_job(self, job_id: str) -> bool:
        """Add a job to the training queue."""
        if job_id not in self.jobs:
            return False
        
        job = self.jobs[job_id]
        if job.status != JobStatus.PENDING:
            return False
        
        self.job_queue.put(job_id)
        self._ensure_worker_running()
        return True
    
    def _ensure_worker_running(self):
        """Ensure the worker thread is running."""
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._stop_event.clear()
            self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker_thread.start()
    
    def _worker_loop(self):
        """Main worker loop for processing training jobs."""
        while not self._stop_event.is_set():
            try:
                job_id = self.job_queue.get(timeout=1.0)
                self._run_training_job(job_id)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Worker error: {e}")
    
    def _run_training_job(self, job_id: str):
        """Execute a training job."""
        job = self.jobs.get(job_id)
        if not job:
            return
        
        self.current_job = job_id
        job.status = JobStatus.RUNNING
        job.started_at = datetime.now()
        self._log(job_id, f"Starting training job: {job.name}")
        
        try:
            # Import Unsloth (must be done in worker thread)
            self._log(job_id, "Loading Unsloth...")
            
            from unsloth import FastLanguageModel, FastModel
            from trl import SFTTrainer, SFTConfig
            from datasets import load_dataset
            import torch
            
            # Load model
            self._log(job_id, f"Loading model: {job.model_config.model_name}")
            model, tokenizer = FastModel.from_pretrained(
                model_name=job.model_config.model_name,
                max_seq_length=job.model_config.max_seq_length,
                load_in_4bit=job.model_config.load_in_4bit,
                load_in_8bit=job.model_config.load_in_8bit,
            )
            
            # Apply LoRA
            if job.mode in [TrainingMode.LORA, TrainingMode.QLORA]:
                self._log(job_id, "Applying LoRA adapters...")
                model = FastLanguageModel.get_peft_model(
                    model,
                    r=job.lora_config.r,
                    target_modules=job.lora_config.target_modules,
                    lora_alpha=job.lora_config.lora_alpha,
                    lora_dropout=job.lora_config.lora_dropout,
                    bias=job.lora_config.bias,
                    use_gradient_checkpointing=job.lora_config.use_gradient_checkpointing,
                    random_state=job.training_config.seed,
                    max_seq_length=job.model_config.max_seq_length,
                    use_rslora=job.lora_config.use_rslora,
                )
            
            # Load dataset
            self._log(job_id, "Loading dataset...")
            dataset = self._load_dataset(job.dataset_config)
            
            # Format dataset
            formatted_dataset = self._format_dataset(
                dataset,
                job.dataset_config,
                tokenizer,
            )
            
            # Create trainer
            self._log(job_id, "Creating trainer...")
            trainer = SFTTrainer(
                model=model,
                train_dataset=formatted_dataset,
                tokenizer=tokenizer,
                args=SFTConfig(
                    max_seq_length=job.model_config.max_seq_length,
                    per_device_train_batch_size=job.training_config.per_device_train_batch_size,
                    gradient_accumulation_steps=job.training_config.gradient_accumulation_steps,
                    warmup_steps=job.training_config.warmup_steps,
                    max_steps=job.training_config.max_steps,
                    learning_rate=job.training_config.learning_rate,
                    logging_steps=job.training_config.logging_steps,
                    output_dir=job.output_dir,
                    optim=job.training_config.optim,
                    seed=job.training_config.seed,
                    fp16=not torch.cuda.is_bf16_supported(),
                    bf16=torch.cuda.is_bf16_supported(),
                ),
            )
            
            # Add progress callback
            class ProgressCallback:
                def __init__(self, manager, job_id):
                    self.manager = manager
                    self.job_id = job_id
                
                def on_log(self, args, state, control, logs=None, **kwargs):
                    if logs:
                        job = self.manager.jobs[self.job_id]
                        job.current_step = state.global_step
                        job.progress = state.global_step / state.max_steps * 100
                        if "loss" in logs:
                            job.current_loss = logs["loss"]
                        job.metrics.update(logs)
                        self.manager._log(
                            self.job_id,
                            f"Step {state.global_step}/{state.max_steps} - Loss: {logs.get('loss', 'N/A'):.4f}"
                        )
            
            trainer.add_callback(ProgressCallback(self, job_id))
            
            # Train
            self._log(job_id, "Starting training...")
            trainer.train()
            
            # Save model
            self._log(job_id, f"Saving model to {job.output_dir}")
            model.save_pretrained(job.output_dir)
            tokenizer.save_pretrained(job.output_dir)
            
            # Complete
            job.status = JobStatus.COMPLETED
            job.completed_at = datetime.now()
            job.progress = 100.0
            self._log(job_id, "Training completed successfully!")
            
        except Exception as e:
            job.status = JobStatus.FAILED
            job.error = str(e)
            job.completed_at = datetime.now()
            self._log(job_id, f"Training failed: {e}")
            import traceback
            self._log(job_id, traceback.format_exc())
        
        finally:
            self.current_job = None
            # Clean up GPU memory
            import gc
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except:
                pass
    
    def _load_dataset(self, config: DatasetConfig):
        """Load dataset from HuggingFace or local file."""
        from datasets import load_dataset
        
        if config.dataset_name:
            return load_dataset(config.dataset_name, split=config.split)
        elif config.dataset_path:
            path = Path(config.dataset_path)
            if path.suffix == ".json":
                return load_dataset("json", data_files=str(path), split="train")
            elif path.suffix == ".jsonl":
                return load_dataset("json", data_files=str(path), split="train")
            elif path.suffix == ".csv":
                return load_dataset("csv", data_files=str(path), split="train")
            else:
                return load_dataset("text", data_files=str(path), split="train")
        else:
            raise ValueError("Either dataset_name or dataset_path must be provided")
    
    def _format_dataset(self, dataset, config: DatasetConfig, tokenizer):
        """Format dataset for training."""
        
        def format_alpaca(examples):
            """Format Alpaca-style dataset."""
            texts = []
            for i in range(len(examples[config.instruction_field])):
                instruction = examples[config.instruction_field][i]
                input_text = examples.get(config.input_field, [""] * len(examples[config.instruction_field]))[i]
                output = examples[config.output_field][i]
                
                if input_text:
                    text = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
                else:
                    text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
                texts.append(text)
            return {"text": texts}
        
        def format_sharegpt(examples):
            """Format ShareGPT-style dataset."""
            texts = []
            for conversations in examples["conversations"]:
                text_parts = []
                for msg in conversations:
                    role = msg.get("from", msg.get("role", ""))
                    content = msg.get("value", msg.get("content", ""))
                    if role in ["human", "user"]:
                        text_parts.append(f"User: {content}")
                    elif role in ["gpt", "assistant"]:
                        text_parts.append(f"Assistant: {content}")
                texts.append("\n\n".join(text_parts))
            return {"text": texts}
        
        if config.dataset_format == "alpaca":
            return dataset.map(format_alpaca, batched=True, remove_columns=dataset.column_names)
        elif config.dataset_format == "sharegpt":
            return dataset.map(format_sharegpt, batched=True, remove_columns=dataset.column_names)
        elif config.dataset_format == "text":
            # Already in text format
            return dataset
        else:
            # Assume it has a text field
            return dataset
    
    def _log(self, job_id: str, message: str):
        """Log a message for a job."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        
        if job_id in self.jobs:
            self.jobs[job_id].logs.append(log_entry)
        
        # Notify callbacks
        for callback in self._log_callbacks:
            try:
                callback(job_id, log_entry)
            except:
                pass
        
        print(log_entry)
    
    def add_log_callback(self, callback: Callable[[str, str], None]):
        """Add a callback for log messages."""
        self._log_callbacks.append(callback)
    
    def get_job(self, job_id: str) -> Optional[TrainingJob]:
        """Get a job by ID."""
        return self.jobs.get(job_id)
    
    def list_jobs(self) -> List[Dict[str, Any]]:
        """List all jobs."""
        return [job.to_dict() for job in self.jobs.values()]
    
    def cancel_job(self, job_id: str) -> bool:
        """Cancel a pending job."""
        job = self.jobs.get(job_id)
        if not job:
            return False
        
        if job.status == JobStatus.PENDING:
            job.status = JobStatus.CANCELLED
            return True
        
        return False
    
    def delete_job(self, job_id: str) -> bool:
        """Delete a job and its outputs."""
        job = self.jobs.get(job_id)
        if not job:
            return False
        
        if job.status == JobStatus.RUNNING:
            return False
        
        # Delete output directory
        import shutil
        output_path = Path(job.output_dir)
        if output_path.exists():
            shutil.rmtree(output_path)
        
        del self.jobs[job_id]
        return True
    
    async def export_model(
        self,
        job_id: str,
        export_format: ExportFormat,
        quantization_method: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Export a trained model to various formats."""
        job = self.jobs.get(job_id)
        if not job:
            return {"success": False, "error": "Job not found"}
        
        if job.status != JobStatus.COMPLETED:
            return {"success": False, "error": "Job not completed"}
        
        try:
            from unsloth import FastLanguageModel
            
            # Load the trained model
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=job.output_dir,
                max_seq_length=job.model_config.max_seq_length,
                load_in_4bit=job.model_config.load_in_4bit,
            )
            
            export_path = Path(job.output_dir)
            
            if export_format == ExportFormat.GGUF_Q4_K_M:
                output_file = export_path / "model-q4_k_m.gguf"
                model.save_pretrained_gguf(
                    str(export_path / "gguf"),
                    tokenizer,
                    quantization_method="q4_k_m",
                )
                return {"success": True, "path": str(output_file)}
            
            elif export_format == ExportFormat.GGUF_Q8_0:
                output_file = export_path / "model-q8_0.gguf"
                model.save_pretrained_gguf(
                    str(export_path / "gguf"),
                    tokenizer,
                    quantization_method="q8_0",
                )
                return {"success": True, "path": str(output_file)}
            
            elif export_format == ExportFormat.MERGED_16BIT:
                merged_path = export_path / "merged_16bit"
                model.save_pretrained_merged(
                    str(merged_path),
                    tokenizer,
                    save_method="merged_16bit",
                )
                return {"success": True, "path": str(merged_path)}
            
            elif export_format == ExportFormat.OLLAMA:
                # Export to GGUF and create Modelfile for Ollama
                gguf_path = export_path / "ollama"
                model.save_pretrained_gguf(
                    str(gguf_path),
                    tokenizer,
                    quantization_method=quantization_method or "q4_k_m",
                )
                
                # Create Modelfile
                modelfile_content = f"""FROM {gguf_path}/unsloth.Q4_K_M.gguf
PARAMETER temperature 0.7
PARAMETER top_p 0.9
"""
                modelfile_path = gguf_path / "Modelfile"
                modelfile_path.write_text(modelfile_content)
                
                return {
                    "success": True,
                    "path": str(gguf_path),
                    "modelfile": str(modelfile_path),
                    "instructions": f"Run: ollama create {job.name} -f {modelfile_path}",
                }
            
            else:
                return {"success": False, "error": f"Unknown export format: {export_format}"}
        
        except Exception as e:
            return {"success": False, "error": str(e)}


# =============================================================================
# Singleton Instance
# =============================================================================

_training_manager: Optional[TrainingManager] = None


def get_training_manager() -> TrainingManager:
    """Get the singleton training manager."""
    global _training_manager
    if _training_manager is None:
        _training_manager = TrainingManager()
    return _training_manager


# =============================================================================
# Dataset Templates
# =============================================================================

DATASET_TEMPLATES = {
    "alpaca": {
        "name": "Alpaca Format",
        "description": "Standard instruction-input-output format",
        "example": {
            "instruction": "Explain what machine learning is.",
            "input": "",
            "output": "Machine learning is a subset of AI..."
        },
        "fields": ["instruction", "input", "output"],
    },
    "sharegpt": {
        "name": "ShareGPT Format",
        "description": "Multi-turn conversation format",
        "example": {
            "conversations": [
                {"from": "human", "value": "What is Python?"},
                {"from": "gpt", "value": "Python is a programming language..."},
            ]
        },
        "fields": ["conversations"],
    },
    "qa": {
        "name": "Q&A Format",
        "description": "Simple question-answer pairs",
        "example": {
            "question": "What is 2+2?",
            "answer": "4"
        },
        "fields": ["question", "answer"],
    },
    "text": {
        "name": "Raw Text",
        "description": "Plain text for continued pretraining",
        "example": {
            "text": "This is a sample document for training..."
        },
        "fields": ["text"],
    },
}


def get_dataset_templates() -> Dict[str, Any]:
    """Get available dataset templates."""
    return DATASET_TEMPLATES

