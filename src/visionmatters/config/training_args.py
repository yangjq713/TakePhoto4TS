"""
Training Arguments Configuration

Defines all training hyperparameters including:
- Optimizer settings
- Learning rate scheduler settings
- Training loop settings
- Distributed training settings
- Logging and checkpointing settings
"""

from dataclasses import dataclass, field
from typing import List, Optional, Literal


@dataclass
class TrainingArguments:
    """Configuration for training VisionMatters model."""

    # ==================== Output ====================
    output_dir: str = "./outputs"
    run_name: Optional[str] = None
    overwrite_output_dir: bool = False

    # ==================== Training Loop ====================
    num_epochs: int = 10
    max_steps: int = -1  # -1 means use num_epochs
    eval_steps: int = 1000
    save_steps: int = 5000
    logging_steps: int = 100

    # ==================== Batch Size ====================
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 16
    gradient_accumulation_steps: int = 4

    # ==================== Optimizer ====================
    optimizer_name: str = "adamw"
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0

    # ==================== Learning Rate Scheduler ====================
    scheduler_type: str = "cosine"  # linear, cosine, constant
    warmup_steps: int = 1000
    warmup_ratio: float = 0.0  # Alternative to warmup_steps
    min_lr_ratio: float = 0.01

    # ==================== Mixed Precision ====================
    fp16: bool = False
    bf16: bool = True

    # ==================== Distributed Training ====================
    distributed_strategy: Literal["dp", "ddp", "fsdp", "deepspeed"] = "ddp"
    local_rank: int = -1

    # ==================== Checkpointing ====================
    save_total_limit: int = 3
    save_best_only: bool = True
    resume_from_checkpoint: Optional[str] = None
    load_best_model_at_end: bool = True

    # ==================== Early Stopping ====================
    early_stopping_enabled: bool = True
    early_stopping_patience: int = 5
    early_stopping_metric: str = "eval_mse"
    early_stopping_mode: str = "min"  # min or max

    # ==================== Logging ====================
    use_wandb: bool = True
    use_tensorboard: bool = True
    wandb_project: str = "visionmatters"
    wandb_entity: Optional[str] = None
    log_level: str = "INFO"

    # ==================== Reproducibility ====================
    seed: int = 42
    deterministic: bool = False

    # ==================== Data Loading ====================
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True
    dataloader_prefetch_factor: int = 2

    def __post_init__(self):
        """Validate and process arguments."""
        if self.warmup_ratio > 0 and self.warmup_steps > 0:
            raise ValueError("Cannot specify both warmup_ratio and warmup_steps")

    @property
    def effective_batch_size(self) -> int:
        """Calculate effective batch size including gradient accumulation."""
        return self.per_device_train_batch_size * self.gradient_accumulation_steps

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

    @classmethod
    def from_dict(cls, config_dict: dict) -> "TrainingArguments":
        """Create from dictionary."""
        return cls(**{
            k: v for k, v in config_dict.items()
            if k in cls.__dataclass_fields__
        })

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "TrainingArguments":
        """Load from YAML file."""
        import yaml
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict.get('training', config_dict))
