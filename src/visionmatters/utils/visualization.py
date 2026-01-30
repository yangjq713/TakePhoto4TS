"""
Visualization utilities for VisionMatters.

Provides plotting functions for:
- Time series predictions
- Rendered images
- Training metrics
"""

import torch
import numpy as np
from typing import Optional, List, Tuple
from pathlib import Path


def plot_predictions(
    context: torch.Tensor,
    predictions: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    channel_idx: int = 0,
    save_path: Optional[str] = None,
    title: str = "Time Series Prediction",
):
    """
    Plot time series predictions.

    Args:
        context: (C, T_ctx) historical context
        predictions: (C, T_pred) predicted values
        targets: Optional (C, T_pred) ground truth
        channel_idx: Which channel to plot
        save_path: Optional path to save figure
        title: Plot title
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot")
        return

    # Convert to numpy
    if isinstance(context, torch.Tensor):
        context = context.detach().cpu().numpy()
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if targets is not None and isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    # Get channel data
    ctx = context[channel_idx]
    pred = predictions[channel_idx]
    tgt = targets[channel_idx] if targets is not None else None

    T_ctx = len(ctx)
    T_pred = len(pred)

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 4))

    # Plot context
    ax.plot(range(T_ctx), ctx, 'b-', label='Context', linewidth=1.5)

    # Plot predictions
    pred_x = range(T_ctx, T_ctx + T_pred)
    ax.plot(pred_x, pred, 'r-', label='Prediction', linewidth=1.5)

    # Plot targets if available
    if tgt is not None:
        ax.plot(pred_x, tgt, 'g--', label='Ground Truth', linewidth=1.5, alpha=0.7)

    # Vertical line at prediction start
    ax.axvline(x=T_ctx, color='gray', linestyle='--', alpha=0.5)

    ax.set_xlabel('Time Step')
    ax.set_ylabel('Value')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_time_series_image(
    image: torch.Tensor,
    save_path: Optional[str] = None,
    title: str = "Time Series Image",
):
    """
    Plot rendered time series image.

    Args:
        image: (3, H, W) RGB image tensor
        save_path: Optional path to save
        title: Plot title
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot")
        return

    # Convert to numpy
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()

    # Transpose to (H, W, 3)
    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))

    # Clip to valid range
    image = np.clip(image, 0, 1)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image)
    ax.set_title(title)
    ax.axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_multi_channel(
    data: torch.Tensor,
    channel_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    title: str = "Multi-Channel Time Series",
):
    """
    Plot multiple channels in subplots.

    Args:
        data: (C, T) time series data
        channel_names: Optional list of channel names
        save_path: Optional path to save
        title: Plot title
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot")
        return

    if isinstance(data, torch.Tensor):
        data = data.detach().cpu().numpy()

    C, T = data.shape
    channel_names = channel_names or [f"Channel {i}" for i in range(C)]

    # Create subplots
    fig, axes = plt.subplots(C, 1, figsize=(12, 2 * C), sharex=True)
    if C == 1:
        axes = [axes]

    for i, (ax, name) in enumerate(zip(axes, channel_names)):
        ax.plot(data[i], linewidth=1)
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time Step')
    fig.suptitle(title)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_training_curves(
    metrics_history: List[dict],
    metrics: List[str] = None,
    save_path: Optional[str] = None,
):
    """
    Plot training curves from metrics history.

    Args:
        metrics_history: List of {step, metric1, metric2, ...}
        metrics: Which metrics to plot
        save_path: Optional path to save
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot")
        return

    if not metrics_history:
        return

    # Get available metrics
    all_metrics = set()
    for entry in metrics_history:
        all_metrics.update(k for k in entry.keys() if k != "step")

    metrics = metrics or list(all_metrics)[:4]  # Plot up to 4 metrics

    # Extract data
    steps = [e["step"] for e in metrics_history]

    # Create subplots
    n_metrics = len(metrics)
    fig, axes = plt.subplots(n_metrics, 1, figsize=(10, 3 * n_metrics), sharex=True)
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        values = [e.get(metric, np.nan) for e in metrics_history]
        ax.plot(steps, values, linewidth=1)
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Step')
    fig.suptitle('Training Curves')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
