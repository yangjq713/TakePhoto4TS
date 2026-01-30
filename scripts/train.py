#!/usr/bin/env python
"""
VisionMatters Training Script

Usage:
    # Basic training
    python scripts/train.py

    # With config overrides
    python scripts/train.py data.batch_size=64 training.learning_rate=5e-5

    # Use different configs
    python scripts/train.py --config-name=experiment/debug

    # Distributed training
    torchrun --nproc_per_node=4 scripts/train.py
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from torch.utils.data import DataLoader

from visionmatters.config import VisionMattersConfig, TrainingArguments
from visionmatters.models import VisionMattersForPrediction
from visionmatters.data import UnifiedDataLoader, VisionMattersDataset, VisionMattersCollator
from visionmatters.training import VisionMattersTrainer
from visionmatters.training.callbacks import (
    EarlyStoppingCallback,
    CheckpointCallback,
    LoggingCallback,
)
from visionmatters.utils.logging import setup_logging, get_logger


def load_config(config_path: str = None):
    """Load configuration from YAML or use defaults."""
    if config_path and Path(config_path).exists():
        import yaml
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}


def build_model_config(cfg: dict) -> VisionMattersConfig:
    """Build model config from dict."""
    model_cfg = cfg.get("model", {})

    return VisionMattersConfig(
        # ViTAR
        vitar_model_name=model_cfg.get("vitar", {}).get("model_name", "google/vit-base-patch16-224"),
        vitar_hidden_size=model_cfg.get("vitar", {}).get("hidden_size", 768),
        vitar_patch_size=model_cfg.get("vitar", {}).get("patch_size", 16),
        vitar_freeze=model_cfg.get("vitar", {}).get("freeze", False),

        # Resolution predictor
        use_learnable_resolution=model_cfg.get("resolution_predictor", {}).get("enabled", True),
        resolution_feature_dim=model_cfg.get("resolution_predictor", {}).get("feature_dim", 64),
        resolution_hidden_dim=model_cfg.get("resolution_predictor", {}).get("hidden_dim", 128),
        min_resolution=model_cfg.get("resolution_predictor", {}).get("min_resolution", 56),
        max_resolution=model_cfg.get("resolution_predictor", {}).get("max_resolution", 448),

        # Q-Former
        qformer_hidden_size=model_cfg.get("qformer", {}).get("hidden_size", 768),
        qformer_num_layers=model_cfg.get("qformer", {}).get("num_layers", 6),
        qformer_num_heads=model_cfg.get("qformer", {}).get("num_heads", 12),
        qformer_num_query_tokens=model_cfg.get("qformer", {}).get("num_query_tokens", 32),
        qformer_dropout=model_cfg.get("qformer", {}).get("dropout", 0.1),

        # VLM
        vlm_model_name=model_cfg.get("vlm", {}).get("model_name"),
        vlm_hidden_size=model_cfg.get("vlm", {}).get("hidden_size", 1536),

        # LoRA
        lora_enabled=model_cfg.get("lora", {}).get("enabled", False),
        lora_r=model_cfg.get("lora", {}).get("r", 16),
        lora_alpha=model_cfg.get("lora", {}).get("alpha", 32),
        lora_dropout=model_cfg.get("lora", {}).get("dropout", 0.05),

        # Head
        prediction_length=model_cfg.get("head", {}).get("prediction_length", 96),
        head_hidden_dim=model_cfg.get("head", {}).get("hidden_dim", 768),
        head_dropout=model_cfg.get("head", {}).get("dropout", 0.1),
        head_num_layers=model_cfg.get("head", {}).get("num_layers", 2),

        # Renderer
        renderer_sigma=model_cfg.get("renderer", {}).get("sigma", 1.5),
        renderer_num_colors=model_cfg.get("renderer", {}).get("num_colors", 64),
    )


def build_training_args(cfg: dict) -> TrainingArguments:
    """Build training args from dict."""
    train_cfg = cfg.get("training", {})

    return TrainingArguments(
        output_dir=train_cfg.get("output_dir", "./outputs"),
        num_epochs=train_cfg.get("num_epochs", 10),
        max_steps=train_cfg.get("max_steps", -1),
        eval_steps=train_cfg.get("eval_steps", 1000),
        save_steps=train_cfg.get("save_steps", 5000),
        logging_steps=train_cfg.get("logging_steps", 100),
        per_device_train_batch_size=train_cfg.get("per_device_train_batch_size", 8),
        per_device_eval_batch_size=train_cfg.get("per_device_eval_batch_size", 16),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 4),
        learning_rate=train_cfg.get("optimizer", {}).get("lr", 1e-4),
        weight_decay=train_cfg.get("optimizer", {}).get("weight_decay", 0.01),
        max_grad_norm=train_cfg.get("max_grad_norm", 1.0),
        fp16=train_cfg.get("fp16", False),
        bf16=train_cfg.get("bf16", True),
        warmup_steps=train_cfg.get("scheduler", {}).get("warmup_steps", 1000),
        save_total_limit=train_cfg.get("save_total_limit", 3),
        early_stopping_enabled=train_cfg.get("early_stopping", {}).get("enabled", True),
        early_stopping_patience=train_cfg.get("early_stopping", {}).get("patience", 5),
        use_wandb=train_cfg.get("use_wandb", False),
        use_tensorboard=train_cfg.get("use_tensorboard", True),
        seed=cfg.get("seed", 42),
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train VisionMatters")
    parser.add_argument("--config", type=str, default=None, help="Config file path")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--datasets", nargs="+", default=["ETTh1"])
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config)

    # Override with command line args
    if args.output_dir:
        cfg.setdefault("training", {})["output_dir"] = args.output_dir
    if args.batch_size:
        cfg.setdefault("training", {})["per_device_train_batch_size"] = args.batch_size
    if args.learning_rate:
        cfg.setdefault("training", {}).setdefault("optimizer", {})["lr"] = args.learning_rate
    if args.num_epochs:
        cfg.setdefault("training", {})["num_epochs"] = args.num_epochs
    if args.max_steps:
        cfg.setdefault("training", {})["max_steps"] = args.max_steps

    # Setup logging
    logger = setup_logging(level="INFO")
    logger.info("Starting VisionMatters training")

    # Build configs
    model_config = build_model_config(cfg)
    training_args = build_training_args(cfg)

    logger.info(f"Model config: {model_config.to_dict()}")
    logger.info(f"Training args: {training_args.to_dict()}")

    # Set seed
    torch.manual_seed(training_args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training_args.seed)

    # Load data
    logger.info(f"Loading datasets: {args.datasets}")
    data_loader = UnifiedDataLoader(data_root=args.data_root)

    all_data = []
    for ds_name in args.datasets:
        try:
            data = data_loader.load(ds_name, split="train")
            all_data.extend(data)
            logger.info(f"Loaded {len(data)} samples from {ds_name}")
        except Exception as e:
            logger.warning(f"Failed to load {ds_name}: {e}")

    if not all_data:
        logger.error("No data loaded!")
        return

    # Create datasets
    data_cfg = cfg.get("data", {})
    context_length = data_cfg.get("context_length", 512)
    prediction_length = data_cfg.get("prediction_length", 96)

    train_dataset = VisionMattersDataset(
        data=all_data,
        context_length=context_length,
        prediction_length=prediction_length,
    )

    logger.info(f"Train dataset: {len(train_dataset)} samples")

    # Create dataloader
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=training_args.per_device_train_batch_size,
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 4),
        pin_memory=data_cfg.get("pin_memory", True),
        collate_fn=VisionMattersCollator(),
    )

    # Build model
    logger.info("Building model...")
    model = VisionMattersForPrediction(model_config)
    logger.info(f"Model parameters: {model.get_total_params():,} total, {model.get_trainable_params():,} trainable")

    # Setup callbacks
    callbacks = [
        LoggingCallback(
            output_dir=training_args.output_dir,
            use_wandb=training_args.use_wandb,
            use_tensorboard=training_args.use_tensorboard,
        ),
        CheckpointCallback(
            output_dir=training_args.output_dir,
            save_steps=training_args.save_steps,
            save_total_limit=training_args.save_total_limit,
        ),
    ]

    if training_args.early_stopping_enabled:
        callbacks.append(EarlyStoppingCallback(
            patience=training_args.early_stopping_patience,
            metric=training_args.early_stopping_metric,
        ))

    # Create trainer
    trainer = VisionMattersTrainer(
        model=model,
        args=training_args,
        train_dataloader=train_dataloader,
        callbacks=callbacks,
    )

    # Train
    logger.info("Starting training...")
    metrics = trainer.train()

    logger.info(f"Training complete. Final metrics: {metrics}")


if __name__ == "__main__":
    main()
