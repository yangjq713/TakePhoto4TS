"""
Training Callbacks

Provides hooks for customizing training behavior:
- Early stopping
- Checkpointing
- Logging
- Custom callbacks
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pathlib import Path
import logging
import json

logger = logging.getLogger(__name__)


class TrainingCallback(ABC):
    """Base class for training callbacks."""

    def on_train_begin(self, trainer) -> None:
        """Called at the start of training."""
        pass

    def on_train_end(self, trainer) -> None:
        """Called at the end of training."""
        pass

    def on_epoch_begin(self, trainer, epoch: int) -> None:
        """Called at the start of each epoch."""
        pass

    def on_epoch_end(self, trainer, loss: float) -> bool:
        """
        Called at the end of each epoch.

        Returns:
            True to stop training, False to continue
        """
        return False

    def on_step_begin(self, trainer, step: int) -> None:
        """Called at the start of each step."""
        pass

    def on_step_end(self, trainer, outputs: Dict[str, Any]) -> None:
        """Called at the end of each step."""
        pass

    def on_log(self, trainer, logs: Dict[str, float]) -> None:
        """Called when logging metrics."""
        pass

    def on_evaluate(self, trainer, metrics: Dict[str, float]) -> None:
        """Called after evaluation."""
        pass


class EarlyStoppingCallback(TrainingCallback):
    """
    Early stopping based on validation metric.

    Stops training when metric doesn't improve for `patience` epochs.
    """

    def __init__(
        self,
        patience: int = 5,
        metric: str = "mse",
        mode: str = "min",
        min_delta: float = 0.0,
    ):
        """
        Args:
            patience: Number of epochs to wait for improvement
            metric: Metric name to monitor
            mode: "min" or "max" - whether lower or higher is better
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.min_delta = min_delta

        self.best_value = float('inf') if mode == "min" else float('-inf')
        self.counter = 0
        self.best_epoch = 0

    def on_evaluate(self, trainer, metrics: Dict[str, float]) -> None:
        """Check if metric improved."""
        if self.metric not in metrics:
            return

        current = metrics[self.metric]

        if self.mode == "min":
            improved = current < self.best_value - self.min_delta
        else:
            improved = current > self.best_value + self.min_delta

        if improved:
            self.best_value = current
            self.counter = 0
            self.best_epoch = trainer.epoch
            logger.info(f"New best {self.metric}: {current:.4f}")
        else:
            self.counter += 1
            logger.info(
                f"No improvement in {self.metric} for {self.counter} epochs "
                f"(best: {self.best_value:.4f} at epoch {self.best_epoch})"
            )

    def on_epoch_end(self, trainer, loss: float) -> bool:
        """Check if should stop."""
        if self.counter >= self.patience:
            logger.info(f"Early stopping triggered after {trainer.epoch} epochs")
            return True
        return False


class CheckpointCallback(TrainingCallback):
    """
    Save checkpoints during training.

    Supports:
    - Periodic saving
    - Best model saving
    - Checkpoint rotation
    """

    def __init__(
        self,
        output_dir: str,
        save_steps: int = 1000,
        save_total_limit: int = 3,
        save_best: bool = True,
        metric: str = "mse",
        mode: str = "min",
    ):
        self.output_dir = Path(output_dir)
        self.save_steps = save_steps
        self.save_total_limit = save_total_limit
        self.save_best = save_best
        self.metric = metric
        self.mode = mode

        self.best_value = float('inf') if mode == "min" else float('-inf')
        self.saved_checkpoints = []

    def on_train_begin(self, trainer) -> None:
        """Create output directory."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def on_evaluate(self, trainer, metrics: Dict[str, float]) -> None:
        """Save best model if improved."""
        if not self.save_best or self.metric not in metrics:
            return

        current = metrics[self.metric]

        if self.mode == "min":
            improved = current < self.best_value
        else:
            improved = current > self.best_value

        if improved:
            self.best_value = current
            self._save_checkpoint(trainer, "best")

    def _save_checkpoint(self, trainer, name: str) -> None:
        """Save a checkpoint."""
        import torch

        path = self.output_dir / f"checkpoint_{name}.pt"

        checkpoint = {
            "model_state_dict": trainer.model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "global_step": trainer.global_step,
            "epoch": trainer.epoch,
        }

        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint: {path}")

        # Track for rotation
        if name != "best":
            self.saved_checkpoints.append(path)
            self._rotate_checkpoints()

    def _rotate_checkpoints(self) -> None:
        """Remove old checkpoints if exceeding limit."""
        while len(self.saved_checkpoints) > self.save_total_limit:
            old_path = self.saved_checkpoints.pop(0)
            if old_path.exists():
                old_path.unlink()
                logger.info(f"Removed old checkpoint: {old_path}")


class LoggingCallback(TrainingCallback):
    """
    Logging callback for training metrics.

    Supports:
    - Console logging
    - File logging
    - WandB logging
    - TensorBoard logging
    """

    def __init__(
        self,
        output_dir: str,
        use_wandb: bool = False,
        use_tensorboard: bool = True,
        project_name: str = "visionmatters",
        run_name: Optional[str] = None,
    ):
        self.output_dir = Path(output_dir)
        self.use_wandb = use_wandb
        self.use_tensorboard = use_tensorboard
        self.project_name = project_name
        self.run_name = run_name

        self.wandb_run = None
        self.tb_writer = None
        self.metrics_history = []

    def on_train_begin(self, trainer) -> None:
        """Initialize logging backends."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # WandB
        if self.use_wandb:
            try:
                import wandb
                self.wandb_run = wandb.init(
                    project=self.project_name,
                    name=self.run_name,
                    dir=str(self.output_dir),
                )
            except ImportError:
                logger.warning("wandb not installed, skipping")

        # TensorBoard
        if self.use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                tb_dir = self.output_dir / "tensorboard"
                self.tb_writer = SummaryWriter(log_dir=str(tb_dir))
            except ImportError:
                logger.warning("tensorboard not installed, skipping")

    def on_log(self, trainer, logs: Dict[str, float]) -> None:
        """Log metrics."""
        step = trainer.global_step

        # Add to history
        self.metrics_history.append({"step": step, **logs})

        # WandB
        if self.wandb_run:
            import wandb
            wandb.log(logs, step=step)

        # TensorBoard
        if self.tb_writer:
            for key, value in logs.items():
                self.tb_writer.add_scalar(f"train/{key}", value, step)

    def on_evaluate(self, trainer, metrics: Dict[str, float]) -> None:
        """Log evaluation metrics."""
        step = trainer.global_step

        # WandB
        if self.wandb_run:
            import wandb
            wandb.log({f"eval/{k}": v for k, v in metrics.items()}, step=step)

        # TensorBoard
        if self.tb_writer:
            for key, value in metrics.items():
                self.tb_writer.add_scalar(f"eval/{key}", value, step)

    def on_train_end(self, trainer) -> None:
        """Finalize logging."""
        # Save metrics history
        history_path = self.output_dir / "metrics_history.json"
        with open(history_path, "w") as f:
            json.dump(self.metrics_history, f, indent=2)

        # Close backends
        if self.tb_writer:
            self.tb_writer.close()

        if self.wandb_run:
            import wandb
            wandb.finish()


class GradientMonitorCallback(TrainingCallback):
    """Monitor gradient statistics during training."""

    def __init__(self, log_every: int = 100):
        self.log_every = log_every

    def on_step_end(self, trainer, outputs: Dict[str, Any]) -> None:
        """Log gradient statistics."""
        if trainer.global_step % self.log_every != 0:
            return

        total_norm = 0.0
        for p in trainer.model.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        total_norm = total_norm ** 0.5

        logger.debug(f"Step {trainer.global_step} | Gradient norm: {total_norm:.4f}")
