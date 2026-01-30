"""
Logging utilities for VisionMatters.

Provides unified logging across console, file, and external services.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    name: str = "visionmatters",
) -> logging.Logger:
    """
    Setup logging configuration.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional file path for logging
        name: Logger name

    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    # Clear existing handlers
    logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))
    console_format = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "visionmatters") -> logging.Logger:
    """Get a logger instance."""
    return logging.getLogger(name)


class LoggerManager:
    """
    Unified logger manager with support for multiple backends.

    Supports:
    - Console logging
    - File logging
    - WandB (optional)
    - TensorBoard (optional)
    """

    def __init__(
        self,
        project_name: str = "visionmatters",
        run_name: Optional[str] = None,
        output_dir: str = "./outputs",
        use_wandb: bool = False,
        use_tensorboard: bool = True,
        log_level: str = "INFO",
    ):
        self.project_name = project_name
        self.run_name = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(output_dir) / self.run_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup Python logger
        self.logger = setup_logging(
            level=log_level,
            log_file=str(self.output_dir / "train.log"),
            name=project_name,
        )

        # External backends
        self.wandb_run = None
        self.tb_writer = None

        if use_wandb:
            self._init_wandb()
        if use_tensorboard:
            self._init_tensorboard()

        # Metrics history
        self.metrics_history = []

    def _init_wandb(self):
        """Initialize WandB."""
        try:
            import wandb
            self.wandb_run = wandb.init(
                project=self.project_name,
                name=self.run_name,
                dir=str(self.output_dir),
            )
            self.logger.info("WandB initialized")
        except ImportError:
            self.logger.warning("wandb not installed")

    def _init_tensorboard(self):
        """Initialize TensorBoard."""
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb_dir = self.output_dir / "tensorboard"
            self.tb_writer = SummaryWriter(log_dir=str(tb_dir))
            self.logger.info(f"TensorBoard initialized at {tb_dir}")
        except ImportError:
            self.logger.warning("tensorboard not installed")

    def log_metrics(
        self,
        metrics: dict,
        step: int,
        prefix: str = "train",
    ):
        """Log metrics to all backends."""
        # Add prefix
        prefixed = {f"{prefix}/{k}": v for k, v in metrics.items()}

        # Console
        metrics_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        self.logger.info(f"Step {step} | {metrics_str}")

        # WandB
        if self.wandb_run:
            import wandb
            wandb.log(prefixed, step=step)

        # TensorBoard
        if self.tb_writer:
            for k, v in prefixed.items():
                self.tb_writer.add_scalar(k, v, step)

        # History
        self.metrics_history.append({"step": step, **prefixed})

    def log_config(self, config: dict):
        """Log configuration."""
        import json

        # Save to file
        config_path = self.output_dir / "config.json"
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2, default=str)

        # WandB
        if self.wandb_run:
            import wandb
            wandb.config.update(config)

        self.logger.info(f"Config saved to {config_path}")

    def finish(self):
        """Finalize logging."""
        import json

        # Save history
        history_path = self.output_dir / "metrics_history.json"
        with open(history_path, "w") as f:
            json.dump(self.metrics_history, f, indent=2)

        # Close backends
        if self.tb_writer:
            self.tb_writer.close()

        if self.wandb_run:
            import wandb
            wandb.finish()

        self.logger.info(f"Logging finished. Output: {self.output_dir}")
