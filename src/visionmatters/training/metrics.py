"""
Evaluation Metrics for Time Series Prediction

Provides standard metrics:
- MSE, MAE, RMSE
- MAPE, SMAPE
- R², Correlation
"""

import torch
import numpy as np
from typing import Dict, Optional


class MetricsCalculator:
    """
    Calculator for time series prediction metrics.

    All metrics are computed per-sample and then averaged.
    """

    def compute(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Compute all metrics.

        Args:
            predictions: (B, C, T) predicted values
            targets: (B, C, T) ground truth
            mask: Optional (B, C, T) mask for valid values

        Returns:
            Dict of metric name -> value
        """
        if mask is not None:
            predictions = predictions * mask
            targets = targets * mask
            n_valid = mask.sum()
        else:
            n_valid = predictions.numel()

        metrics = {}

        # MSE
        mse = ((predictions - targets) ** 2).sum() / n_valid
        metrics["mse"] = mse.item()

        # RMSE
        metrics["rmse"] = np.sqrt(mse.item())

        # MAE
        mae = (predictions - targets).abs().sum() / n_valid
        metrics["mae"] = mae.item()

        # MAPE (with epsilon to avoid division by zero)
        eps = 1e-8
        mape = ((predictions - targets).abs() / (targets.abs() + eps)).sum() / n_valid
        metrics["mape"] = mape.item() * 100  # Percentage

        # SMAPE (Symmetric MAPE)
        smape = (2 * (predictions - targets).abs() / (predictions.abs() + targets.abs() + eps)).sum() / n_valid
        metrics["smape"] = smape.item() * 100

        # R² (coefficient of determination)
        ss_res = ((targets - predictions) ** 2).sum()
        ss_tot = ((targets - targets.mean()) ** 2).sum()
        r2 = 1 - ss_res / (ss_tot + eps)
        metrics["r2"] = r2.item()

        # Correlation
        pred_flat = predictions.flatten()
        target_flat = targets.flatten()
        pred_mean = pred_flat.mean()
        target_mean = target_flat.mean()

        cov = ((pred_flat - pred_mean) * (target_flat - target_mean)).mean()
        pred_std = pred_flat.std()
        target_std = target_flat.std()
        corr = cov / (pred_std * target_std + eps)
        metrics["correlation"] = corr.item()

        return metrics

    def compute_per_channel(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute metrics per channel.

        Args:
            predictions: (B, C, T)
            targets: (B, C, T)

        Returns:
            Dict of metric name -> (C,) tensor
        """
        B, C, T = predictions.shape

        metrics = {}

        # MSE per channel
        mse = ((predictions - targets) ** 2).mean(dim=(0, 2))  # (C,)
        metrics["mse"] = mse

        # MAE per channel
        mae = (predictions - targets).abs().mean(dim=(0, 2))
        metrics["mae"] = mae

        return metrics

    def compute_per_horizon(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        horizons: list = None,
    ) -> Dict[str, Dict[int, float]]:
        """
        Compute metrics at different prediction horizons.

        Args:
            predictions: (B, C, T)
            targets: (B, C, T)
            horizons: List of horizon indices to evaluate

        Returns:
            Dict of metric name -> {horizon: value}
        """
        T = predictions.shape[-1]
        horizons = horizons or [T // 4, T // 2, 3 * T // 4, T]

        results = {"mse": {}, "mae": {}}

        for h in horizons:
            if h > T:
                continue

            pred_h = predictions[:, :, :h]
            target_h = targets[:, :, :h]

            mse = ((pred_h - target_h) ** 2).mean().item()
            mae = (pred_h - target_h).abs().mean().item()

            results["mse"][h] = mse
            results["mae"][h] = mae

        return results


def mse_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """MSE loss."""
    return ((predictions - targets) ** 2).mean()


def mae_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """MAE loss."""
    return (predictions - targets).abs().mean()


def mape_loss(predictions: torch.Tensor, targets: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """MAPE loss."""
    return ((predictions - targets).abs() / (targets.abs() + eps)).mean()


def smape_loss(predictions: torch.Tensor, targets: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """SMAPE loss."""
    return (2 * (predictions - targets).abs() / (predictions.abs() + targets.abs() + eps)).mean()


def quantile_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    quantile: float = 0.5,
) -> torch.Tensor:
    """Quantile loss (pinball loss)."""
    errors = targets - predictions
    return torch.max(quantile * errors, (quantile - 1) * errors).mean()
