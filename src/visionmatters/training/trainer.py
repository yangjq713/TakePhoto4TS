"""
VisionMatters Trainer

Main training loop with support for:
- Mixed precision training
- Gradient accumulation
- Distributed training
- Checkpointing
- Early stopping
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler
from torch.cuda.amp import autocast, GradScaler
from typing import Dict, Optional, List, Callable, Any
from pathlib import Path
import logging
import time

from ..config import VisionMattersConfig, TrainingArguments
from ..models import VisionMattersForPrediction
from .metrics import MetricsCalculator
from .callbacks import TrainingCallback

logger = logging.getLogger(__name__)


class VisionMattersTrainer:
    """
    Trainer for VisionMatters model.

    Handles the complete training loop including:
    - Forward/backward passes
    - Gradient accumulation
    - Mixed precision
    - Evaluation
    - Checkpointing
    """

    def __init__(
        self,
        model: VisionMattersForPrediction,
        args: TrainingArguments,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        callbacks: Optional[List[TrainingCallback]] = None,
    ):
        self.model = model
        self.args = args
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.callbacks = callbacks or []

        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

        # Setup optimizer
        self.optimizer = optimizer or self._create_optimizer()
        self.scheduler = scheduler or self._create_scheduler()

        # Mixed precision
        self.scaler = GradScaler() if args.fp16 else None
        self.use_amp = args.fp16 or args.bf16
        self.amp_dtype = torch.float16 if args.fp16 else torch.bfloat16

        # Metrics
        self.metrics_calculator = MetricsCalculator()

        # State
        self.global_step = 0
        self.epoch = 0
        self.best_metric = float('inf')

    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer based on config."""
        # Separate parameters for different learning rates
        no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]

        optimizer_grouped_params = [
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if not any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": self.args.weight_decay,
            },
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": 0.0,
            },
        ]

        if self.args.optimizer_name.lower() == "adamw":
            return torch.optim.AdamW(
                optimizer_grouped_params,
                lr=self.args.learning_rate,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
            )
        elif self.args.optimizer_name.lower() == "adam":
            return torch.optim.Adam(
                optimizer_grouped_params,
                lr=self.args.learning_rate,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
            )
        else:
            return torch.optim.SGD(
                optimizer_grouped_params,
                lr=self.args.learning_rate,
                momentum=0.9,
            )

    def _create_scheduler(self):
        """Create learning rate scheduler."""
        total_steps = self._get_total_steps()
        warmup_steps = self.args.warmup_steps

        if self.args.warmup_ratio > 0:
            warmup_steps = int(total_steps * self.args.warmup_ratio)

        if self.args.scheduler_type == "linear":
            from torch.optim.lr_scheduler import LinearLR
            return LinearLR(
                self.optimizer,
                start_factor=0.1,
                total_iters=warmup_steps,
            )
        elif self.args.scheduler_type == "cosine":
            from torch.optim.lr_scheduler import CosineAnnealingLR
            return CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps - warmup_steps,
                eta_min=self.args.learning_rate * self.args.min_lr_ratio,
            )
        else:
            return None

    def _get_total_steps(self) -> int:
        """Calculate total training steps."""
        if self.args.max_steps > 0:
            return self.args.max_steps

        steps_per_epoch = len(self.train_dataloader) // self.args.gradient_accumulation_steps
        return steps_per_epoch * self.args.num_epochs

    def train(self) -> Dict[str, float]:
        """
        Main training loop.

        Returns:
            Dict of final metrics
        """
        logger.info("Starting training...")
        logger.info(f"  Total epochs: {self.args.num_epochs}")
        logger.info(f"  Batch size: {self.args.per_device_train_batch_size}")
        logger.info(f"  Gradient accumulation: {self.args.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps: {self._get_total_steps()}")

        # Callbacks: on_train_begin
        for callback in self.callbacks:
            callback.on_train_begin(self)

        self.model.train()
        total_loss = 0.0
        start_time = time.time()

        for epoch in range(self.args.num_epochs):
            self.epoch = epoch
            epoch_loss = self._train_epoch()

            # Evaluation
            if self.eval_dataloader is not None:
                eval_metrics = self.evaluate()
                logger.info(f"Epoch {epoch} eval: {eval_metrics}")

                # Check for best model
                metric_value = eval_metrics.get(self.args.early_stopping_metric, eval_metrics.get("mse", float('inf')))
                if metric_value < self.best_metric:
                    self.best_metric = metric_value
                    self._save_checkpoint("best")

            # Callbacks: on_epoch_end
            for callback in self.callbacks:
                should_stop = callback.on_epoch_end(self, epoch_loss)
                if should_stop:
                    logger.info("Early stopping triggered")
                    break

            if self.args.max_steps > 0 and self.global_step >= self.args.max_steps:
                break

        # Callbacks: on_train_end
        for callback in self.callbacks:
            callback.on_train_end(self)

        elapsed = time.time() - start_time
        logger.info(f"Training completed in {elapsed:.2f}s")

        return {"final_loss": total_loss / max(1, self.global_step)}

    def _train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        epoch_loss = 0.0
        num_batches = 0

        for step, batch in enumerate(self.train_dataloader):
            loss = self._train_step(batch)
            epoch_loss += loss

            # Gradient accumulation
            if (step + 1) % self.args.gradient_accumulation_steps == 0:
                self._optimizer_step()
                self.global_step += 1
                num_batches += 1

                # Logging
                if self.global_step % self.args.logging_steps == 0:
                    avg_loss = epoch_loss / num_batches
                    lr = self.optimizer.param_groups[0]['lr']
                    logger.info(
                        f"Step {self.global_step} | Loss: {avg_loss:.4f} | LR: {lr:.2e}"
                    )

                    # Callbacks: on_log
                    for callback in self.callbacks:
                        callback.on_log(self, {"loss": avg_loss, "lr": lr})

                # Save checkpoint
                if self.global_step % self.args.save_steps == 0:
                    self._save_checkpoint(f"step_{self.global_step}")

                # Evaluation
                if self.eval_dataloader and self.global_step % self.args.eval_steps == 0:
                    eval_metrics = self.evaluate()
                    self.model.train()

                # Check max steps
                if self.args.max_steps > 0 and self.global_step >= self.args.max_steps:
                    break

        return epoch_loss / max(1, num_batches)

    def _train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        """Single training step."""
        target = batch["target"].to(self.device)
        channel_mask = batch.get("channel_mask")
        if channel_mask is not None:
            channel_mask = channel_mask.to(self.device)
        num_channels = batch["num_channels"].max().item()

        # Use pre-rendered images if available, else fall back to context
        if "images" in batch:
            model_input = batch["images"].to(self.device)
            fwd_kwargs = dict(
                images=model_input, labels=target,
                num_channels=num_channels, channel_mask=channel_mask,
            )
        else:
            model_input = batch["context"].to(self.device)
            fwd_kwargs = dict(time_series=model_input, labels=target)

        # Forward pass with optional AMP
        if self.use_amp:
            with autocast(dtype=self.amp_dtype):
                outputs = self.model(**fwd_kwargs)
                loss = outputs["loss"] / self.args.gradient_accumulation_steps
        else:
            outputs = self.model(**fwd_kwargs)
            loss = outputs["loss"] / self.args.gradient_accumulation_steps

        # Backward pass
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        return loss.item() * self.args.gradient_accumulation_steps

    def _optimizer_step(self):
        """Optimizer step with gradient clipping."""
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.args.max_grad_norm,
        )

        # Optimizer step
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        # Scheduler step
        if self.scheduler is not None:
            self.scheduler.step()

        # Zero gradients
        self.optimizer.zero_grad()

    def evaluate(self) -> Dict[str, float]:
        """
        Evaluate model on eval dataset.

        Returns:
            Dict of evaluation metrics
        """
        self.model.eval()
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch in self.eval_dataloader:
                target = batch["target"].to(self.device)
                num_channels = batch["num_channels"].max().item()

                if "images" in batch:
                    outputs = self.model(
                        images=batch["images"].to(self.device),
                        num_channels=num_channels,
                    )
                else:
                    outputs = self.model(batch["context"].to(self.device))
                predictions = outputs["predictions"]

                all_preds.append(predictions.cpu())
                all_targets.append(target.cpu())

        # Concatenate
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)

        # Calculate metrics
        metrics = self.metrics_calculator.compute(all_preds, all_targets)

        return metrics

    def _save_checkpoint(self, name: str):
        """Save model checkpoint."""
        output_dir = Path(self.args.output_dir) / "checkpoints"
        output_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "global_step": self.global_step,
            "epoch": self.epoch,
            "best_metric": self.best_metric,
        }

        path = output_dir / f"{name}.pt"
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved: {path}")

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.global_step = checkpoint.get("global_step", 0)
        self.epoch = checkpoint.get("epoch", 0)
        self.best_metric = checkpoint.get("best_metric", float('inf'))

        logger.info(f"Checkpoint loaded from {path}")
