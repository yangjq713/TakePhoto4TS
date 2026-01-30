"""
Learnable Resolution Predictor

Predicts optimal image resolution for time series visualization
based on series characteristics (channels, length, complexity).
"""

import torch
import torch.nn as nn
from typing import Tuple

from ...config import VisionMattersConfig


class LearnableResolutionPredictor(nn.Module):
    """
    Predicts optimal (H, W) resolution for time series rendering.

    Uses time series statistics to determine the best resolution that:
    - Preserves information (complex series -> higher resolution)
    - Maintains efficiency (simple series -> lower resolution)
    - Aligns to ViT patch size for efficient processing
    """

    def __init__(self, config: VisionMattersConfig):
        super().__init__()
        self.patch_size = config.vitar_patch_size
        self.min_res = config.min_resolution
        self.max_res = config.max_resolution
        self.feature_dim = config.resolution_feature_dim
        self.hidden_dim = config.resolution_hidden_dim

        # Feature extraction network
        self.feature_net = nn.Sequential(
            nn.Linear(self.feature_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )

        # Resolution predictors
        self.h_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(self.hidden_dim // 2, 1),
        )

        self.w_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(self.hidden_dim // 2, 1),
        )

        # Domain embedding for domain-specific adjustments
        self.domain_embed = nn.Embedding(16, self.hidden_dim)

        # Learnable base resolution
        self.base_h = nn.Parameter(torch.tensor(112.0))
        self.base_w = nn.Parameter(torch.tensor(224.0))

    def extract_features(self, time_series: torch.Tensor) -> torch.Tensor:
        """
        Extract statistical features from time series.

        Args:
            time_series: (B, C, T) input

        Returns:
            features: (B, feature_dim) statistical features
        """
        B, C, T = time_series.shape
        device = time_series.device

        features = []

        # Per-channel statistics, then aggregate
        # Mean and std
        mean = time_series.mean(dim=-1)  # (B, C)
        std = time_series.std(dim=-1)    # (B, C)
        features.extend([mean.mean(dim=1), std.mean(dim=1)])  # (B,) each

        # Range
        ts_min = time_series.min(dim=-1)[0]  # (B, C)
        ts_max = time_series.max(dim=-1)[0]  # (B, C)
        ts_range = ts_max - ts_min
        features.append(ts_range.mean(dim=1))  # (B,)

        # First-order difference (trend/volatility)
        diff1 = time_series[:, :, 1:] - time_series[:, :, :-1]
        features.append(diff1.abs().mean(dim=(1, 2)))  # (B,)
        features.append(diff1.std(dim=-1).mean(dim=1))  # (B,)

        # Second-order difference (acceleration/complexity)
        diff2 = diff1[:, :, 1:] - diff1[:, :, :-1]
        features.append(diff2.abs().mean(dim=(1, 2)))  # (B,)

        # Zero-crossing rate (frequency indicator)
        zero_crossings = ((time_series[:, :, 1:] * time_series[:, :, :-1]) < 0).float()
        features.append(zero_crossings.mean(dim=(1, 2)))  # (B,)

        # Autocorrelation at lag 1
        ts_centered = time_series - time_series.mean(dim=-1, keepdim=True)
        autocorr = (ts_centered[:, :, 1:] * ts_centered[:, :, :-1]).mean(dim=-1)
        var = ts_centered.var(dim=-1) + 1e-8
        autocorr_norm = (autocorr / var).mean(dim=1)  # (B,)
        features.append(autocorr_norm)

        # Input dimensions (normalized)
        features.append(torch.full((B,), C / 100, device=device))
        features.append(torch.full((B,), T / 1000, device=device))

        # Stack and pad to feature_dim
        stacked = torch.stack(features, dim=1)  # (B, num_features)
        num_features = stacked.shape[1]

        if num_features < self.feature_dim:
            padding = torch.zeros(B, self.feature_dim - num_features, device=device)
            stacked = torch.cat([stacked, padding], dim=1)
        else:
            stacked = stacked[:, :self.feature_dim]

        return stacked

    def forward(
        self,
        time_series: torch.Tensor,
        domain_id: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict optimal resolution.

        Args:
            time_series: (B, C, T) input
            domain_id: Domain identifier

        Returns:
            H: (B,) predicted heights
            W: (B,) predicted widths
        """
        B, C, T = time_series.shape
        device = time_series.device

        # Extract features
        features = self.extract_features(time_series)  # (B, feature_dim)

        # Process through network
        hidden = self.feature_net(features)  # (B, hidden_dim)

        # Add domain bias
        domain_bias = self.domain_embed(
            torch.tensor([domain_id], device=device)
        ).expand(B, -1)
        hidden = hidden + 0.1 * domain_bias

        # Predict resolution adjustments
        h_adj = self.h_head(hidden).squeeze(-1)  # (B,)
        w_adj = self.w_head(hidden).squeeze(-1)  # (B,)

        # Apply adjustments to base resolution
        # Use tanh to bound adjustments, then scale
        h_scale = 1.0 + 0.5 * torch.tanh(h_adj)
        w_scale = 1.0 + 0.5 * torch.tanh(w_adj)

        # Base resolution adjusted by input dimensions
        base_h = self.base_h * (1 + 0.3 * torch.log(torch.tensor(C, dtype=torch.float, device=device)))
        base_w = self.base_w * (1 + 0.1 * torch.log(torch.tensor(T / 100, dtype=torch.float, device=device)))

        H = base_h * h_scale
        W = base_w * w_scale

        # Clamp to valid range
        H = torch.clamp(H, self.min_res, self.max_res)
        W = torch.clamp(W, self.min_res, self.max_res)

        # Align to patch size (use straight-through estimator for gradients)
        H_aligned = (torch.round(H / self.patch_size) * self.patch_size).detach() + (H - H.detach())
        W_aligned = (torch.round(W / self.patch_size) * self.patch_size).detach() + (W - W.detach())

        # Final clamp after alignment
        H_aligned = torch.clamp(H_aligned, self.min_res, self.max_res)
        W_aligned = torch.clamp(W_aligned, self.min_res, self.max_res)

        return H_aligned, W_aligned
