"""
Regression Head for Time Series Prediction

Converts VLM output to time series predictions.
Supports variable number of channels.
"""

import torch
import torch.nn as nn
from typing import Optional, Literal

from ..config import VisionMattersConfig


class RegressionHead(nn.Module):
    """
    Regression head for time series prediction.

    Takes VLM output and produces predictions for all channels.
    Supports dynamic channel count at inference time.
    """

    def __init__(self, config: VisionMattersConfig):
        super().__init__()
        self.config = config
        self.prediction_length = config.prediction_length
        self.hidden_dim = config.head_hidden_dim

        # MLP for feature transformation
        layers = []
        in_dim = config.vlm_hidden_size

        for i in range(config.head_num_layers):
            out_dim = config.head_hidden_dim if i < config.head_num_layers - 1 else config.head_hidden_dim
            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Dropout(config.head_dropout),
            ])
            in_dim = out_dim

        self.mlp = nn.Sequential(*layers)

        # Dynamic output projection (created on demand)
        self._output_projs = nn.ModuleDict()

    def _get_output_proj(self, num_channels: int) -> nn.Linear:
        """Get or create output projection for given channel count."""
        key = str(num_channels)
        if key not in self._output_projs:
            output_dim = num_channels * self.prediction_length
            self._output_projs[key] = nn.Linear(self.hidden_dim, output_dim)
            # Move to same device as other parameters
            device = next(self.mlp.parameters()).device
            self._output_projs[key] = self._output_projs[key].to(device)
        return self._output_projs[key]

    def forward(
        self,
        vlm_output: torch.Tensor,
        num_channels: int,
        pooling: Literal["last", "mean", "first"] = "last",
        channel_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate predictions from VLM output.

        Args:
            vlm_output: (B, S, D) VLM hidden states
            num_channels: Number of output channels
            pooling: How to pool sequence dimension
            channel_mask: Optional (B, C) mask for valid channels

        Returns:
            (B, C, T_pred) predictions
        """
        B = vlm_output.shape[0]

        # Pool sequence dimension
        if pooling == "last":
            pooled = vlm_output[:, -1, :]  # (B, D)
        elif pooling == "first":
            pooled = vlm_output[:, 0, :]   # (B, D)
        else:  # mean
            pooled = vlm_output.mean(dim=1)  # (B, D)

        # Transform through MLP
        hidden = self.mlp(pooled)  # (B, hidden_dim)

        # Get output projection
        output_proj = self._get_output_proj(num_channels)

        # Generate predictions
        output = output_proj(hidden)  # (B, C * T_pred)
        output = output.view(B, num_channels, self.prediction_length)

        # Apply channel mask if provided
        if channel_mask is not None:
            output = output * channel_mask.unsqueeze(-1)

        return output


class MultiHeadRegressionHead(nn.Module):
    """
    Multi-head regression for different prediction horizons.

    Useful for multi-horizon forecasting.
    """

    def __init__(
        self,
        config: VisionMattersConfig,
        horizons: list = None,
    ):
        super().__init__()
        self.horizons = horizons or [24, 48, 96, 192]

        # Shared feature extractor
        self.shared_mlp = nn.Sequential(
            nn.Linear(config.vlm_hidden_size, config.head_hidden_dim),
            nn.LayerNorm(config.head_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.head_dropout),
        )

        # Per-horizon heads
        self.heads = nn.ModuleDict({
            str(h): nn.Linear(config.head_hidden_dim, h)
            for h in self.horizons
        })

    def forward(
        self,
        vlm_output: torch.Tensor,
        num_channels: int,
        horizon: int = 96,
    ) -> torch.Tensor:
        """
        Generate predictions for specified horizon.

        Args:
            vlm_output: (B, S, D) VLM output
            num_channels: Number of channels
            horizon: Prediction horizon

        Returns:
            (B, C, horizon) predictions
        """
        B = vlm_output.shape[0]

        # Pool and transform
        pooled = vlm_output[:, -1, :]  # (B, D)
        hidden = self.shared_mlp(pooled)  # (B, hidden_dim)

        # Select appropriate head
        if str(horizon) in self.heads:
            head = self.heads[str(horizon)]
        else:
            # Find closest horizon
            closest = min(self.horizons, key=lambda x: abs(x - horizon))
            head = self.heads[str(closest)]

        # Generate per-channel predictions
        # Expand hidden for each channel
        hidden_expanded = hidden.unsqueeze(1).expand(-1, num_channels, -1)
        hidden_expanded = hidden_expanded.reshape(B * num_channels, -1)

        output = head(hidden_expanded)  # (B*C, horizon)
        output = output.view(B, num_channels, -1)

        return output


class ProbabilisticRegressionHead(nn.Module):
    """
    Probabilistic regression head that outputs distribution parameters.

    Outputs mean and variance for uncertainty quantification.
    """

    def __init__(self, config: VisionMattersConfig):
        super().__init__()
        self.prediction_length = config.prediction_length
        self.hidden_dim = config.head_hidden_dim

        # Shared MLP
        self.mlp = nn.Sequential(
            nn.Linear(config.vlm_hidden_size, config.head_hidden_dim),
            nn.LayerNorm(config.head_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.head_dropout),
            nn.Linear(config.head_hidden_dim, config.head_hidden_dim),
            nn.GELU(),
        )

        # Mean and variance heads (created dynamically)
        self._mean_projs = nn.ModuleDict()
        self._var_projs = nn.ModuleDict()

    def _get_projs(self, num_channels: int):
        """Get or create projection layers."""
        key = str(num_channels)
        output_dim = num_channels * self.prediction_length

        if key not in self._mean_projs:
            device = next(self.mlp.parameters()).device
            self._mean_projs[key] = nn.Linear(self.hidden_dim, output_dim).to(device)
            self._var_projs[key] = nn.Linear(self.hidden_dim, output_dim).to(device)

        return self._mean_projs[key], self._var_projs[key]

    def forward(
        self,
        vlm_output: torch.Tensor,
        num_channels: int,
    ) -> tuple:
        """
        Generate probabilistic predictions.

        Returns:
            mean: (B, C, T_pred) predicted means
            variance: (B, C, T_pred) predicted variances (positive)
        """
        B = vlm_output.shape[0]

        # Pool and transform
        pooled = vlm_output[:, -1, :]
        hidden = self.mlp(pooled)

        # Get projections
        mean_proj, var_proj = self._get_projs(num_channels)

        # Generate mean and variance
        mean = mean_proj(hidden).view(B, num_channels, self.prediction_length)
        log_var = var_proj(hidden).view(B, num_channels, self.prediction_length)
        variance = torch.exp(log_var)  # Ensure positive

        return mean, variance
