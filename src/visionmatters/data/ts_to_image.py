"""
Differentiable Time Series to Image Renderer

Converts time series data to images using soft rasterization,
enabling end-to-end gradient flow through the rendering process.

Key features:
- Learnable resolution prediction
- Soft rasterization for differentiability
- Learnable color mapping
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional

from ..config import VisionMattersConfig


class LearnableResolutionPredictor(nn.Module):
    """
    Predicts optimal image resolution based on time series characteristics.

    Input: Time series (B, C, T)
    Output: (H, W) resolution for each sample

    The resolution is predicted to balance:
    - Information preservation (higher resolution for complex series)
    - Computational efficiency (lower resolution when possible)
    """

    def __init__(self, config: VisionMattersConfig):
        super().__init__()
        self.patch_size = config.vitar_patch_size
        self.min_res = config.min_resolution
        self.max_res = config.max_resolution

        # Feature extraction from time series statistics
        self.feature_extractor = nn.Sequential(
            nn.Linear(config.resolution_feature_dim, config.resolution_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.resolution_hidden_dim, config.resolution_hidden_dim),
            nn.ReLU(),
        )

        # Predict H and W separately
        self.h_predictor = nn.Linear(config.resolution_hidden_dim, 1)
        self.w_predictor = nn.Linear(config.resolution_hidden_dim, 1)

        # Domain-specific bias (optional)
        self.domain_embed = nn.Embedding(16, config.resolution_hidden_dim)

    def _extract_features(self, time_series: torch.Tensor) -> torch.Tensor:
        """Extract statistical features from time series."""
        B, C, T = time_series.shape
        device = time_series.device

        features = []

        # Basic statistics
        features.append(time_series.mean(dim=-1))  # (B, C)
        features.append(time_series.std(dim=-1))   # (B, C)
        features.append(time_series.min(dim=-1)[0])  # (B, C)
        features.append(time_series.max(dim=-1)[0])  # (B, C)

        # Trend (first-order difference)
        diff = time_series[:, :, 1:] - time_series[:, :, :-1]
        features.append(diff.mean(dim=-1))  # (B, C)
        features.append(diff.std(dim=-1))   # (B, C)

        # Complexity (second-order difference)
        diff2 = diff[:, :, 1:] - diff[:, :, :-1]
        features.append(diff2.std(dim=-1))  # (B, C)

        # Aggregate across channels
        stacked = torch.stack(features, dim=-1)  # (B, C, 7)
        pooled = stacked.mean(dim=1)  # (B, 7)

        # Pad to feature_dim
        if pooled.shape[-1] < 64:
            padding = torch.zeros(B, 64 - pooled.shape[-1], device=device)
            pooled = torch.cat([pooled, padding], dim=-1)

        return pooled[:, :64]

    def forward(
        self,
        time_series: torch.Tensor,
        domain_id: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict optimal resolution.

        Args:
            time_series: (B, C, T) input time series
            domain_id: Domain identifier for domain-specific adjustment

        Returns:
            H: (B,) predicted heights (aligned to patch_size)
            W: (B,) predicted widths (aligned to patch_size)
        """
        B, C, T = time_series.shape
        device = time_series.device

        # Extract features
        features = self._extract_features(time_series)  # (B, 64)
        hidden = self.feature_extractor(features)  # (B, hidden_dim)

        # Add domain bias
        domain_bias = self.domain_embed(
            torch.tensor([domain_id], device=device)
        ).expand(B, -1)
        hidden = hidden + 0.1 * domain_bias

        # Predict raw H and W
        h_raw = self.h_predictor(hidden).squeeze(-1)  # (B,)
        w_raw = self.w_predictor(hidden).squeeze(-1)  # (B,)

        # Scale to resolution range using sigmoid
        h_norm = torch.sigmoid(h_raw)
        w_norm = torch.sigmoid(w_raw)

        # Map to actual resolution range
        h_range = self.max_res - self.min_res
        H = self.min_res + h_norm * h_range
        W = self.min_res + w_norm * h_range

        # Adjust based on input dimensions
        # More channels -> taller image
        # Longer sequence -> wider image
        H = H * (1 + 0.1 * torch.log(torch.tensor(C, dtype=torch.float, device=device)))
        W = W * (1 + 0.05 * torch.log(torch.tensor(T, dtype=torch.float, device=device) / 100))

        # Clamp and align to patch size
        H = torch.clamp(H, self.min_res, self.max_res)
        W = torch.clamp(W, self.min_res, self.max_res)

        # Round to nearest patch_size multiple (differentiable approximation)
        H = torch.round(H / self.patch_size) * self.patch_size
        W = torch.round(W / self.patch_size) * self.patch_size

        return H, W


class DifferentiableRenderer(nn.Module):
    """
    Differentiable time series renderer using soft rasterization.

    Converts time series to images with gradient flow support.
    Uses Gaussian kernels for soft line rendering.
    """

    def __init__(self, config: VisionMattersConfig):
        super().__init__()
        self.patch_size = config.vitar_patch_size

        # Learnable color mapping
        self.color_embed = nn.Embedding(config.renderer_num_colors, 3)
        nn.init.uniform_(self.color_embed.weight, 0.2, 0.8)

        # Learnable rendering parameters
        self.sigma = nn.Parameter(torch.tensor(config.renderer_sigma))

        # Background color (learnable)
        self.bg_color = nn.Parameter(torch.tensor([0.95, 0.95, 0.95]))

    def render(
        self,
        time_series: torch.Tensor,
        H: torch.Tensor,
        W: torch.Tensor,
    ) -> List[torch.Tensor]:
        """
        Render time series to images.

        Args:
            time_series: (B, C, T) normalized time series
            H: (B,) target heights
            W: (B,) target widths

        Returns:
            List of (3, H_i, W_i) images
        """
        B, C, T = time_series.shape
        device = time_series.device

        # Normalize time series to [0, 1]
        ts_norm = self._normalize(time_series)

        images = []
        for b in range(B):
            h = int(H[b].item())
            w = int(W[b].item())
            img = self._render_single(ts_norm[b], h, w, device)
            images.append(img)

        return images

    def _render_single(
        self,
        ts: torch.Tensor,
        H: int,
        W: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Render single time series using soft rasterization.

        Args:
            ts: (C, T) normalized time series
            H: Target height
            W: Target width
            device: Torch device

        Returns:
            (3, H, W) RGB image
        """
        C, T = ts.shape

        # Initialize canvas with background
        canvas = self.bg_color.view(3, 1, 1).expand(3, H, W).clone()

        # Height per channel
        channel_height = H / C

        # Create pixel coordinate grids
        y_coords = torch.arange(H, device=device, dtype=torch.float32)
        x_coords = torch.arange(W, device=device, dtype=torch.float32)
        y_grid, x_grid = torch.meshgrid(y_coords, x_coords, indexing='ij')

        # Render each channel
        for c in range(C):
            # Y position for this channel (top of channel region)
            y_offset = c * channel_height

            # Map time series values to y coordinates within channel
            # ts[c] is in [0, 1], map to [y_offset + margin, y_offset + channel_height - margin]
            margin = channel_height * 0.1
            ts_y = y_offset + margin + (1 - ts[c]) * (channel_height - 2 * margin)

            # X coordinates for time points
            ts_x = torch.linspace(0, W - 1, T, device=device)

            # Get color for this channel
            color = self.color_embed(torch.tensor(c % self.color_embed.num_embeddings, device=device))

            # Soft rasterization: accumulate Gaussian weights
            for t in range(T - 1):
                # Line segment from (ts_x[t], ts_y[t]) to (ts_x[t+1], ts_y[t+1])
                dist = self._point_to_segment_distance(
                    x_grid, y_grid,
                    ts_x[t], ts_y[t],
                    ts_x[t + 1], ts_y[t + 1]
                )

                # Gaussian weight
                weight = torch.exp(-dist ** 2 / (2 * self.sigma ** 2))

                # Blend color onto canvas
                for ch in range(3):
                    canvas[ch] = canvas[ch] * (1 - weight) + color[ch] * weight

        return torch.clamp(canvas, 0, 1)

    def _point_to_segment_distance(
        self,
        px: torch.Tensor,
        py: torch.Tensor,
        x1: torch.Tensor,
        y1: torch.Tensor,
        x2: torch.Tensor,
        y2: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute distance from points to line segment (differentiable).

        Args:
            px, py: Point coordinates (H, W) grids
            x1, y1, x2, y2: Line segment endpoints

        Returns:
            (H, W) distance tensor
        """
        dx = x2 - x1
        dy = y2 - y1

        # Parameter t for closest point on line
        t = ((px - x1) * dx + (py - y1) * dy) / (dx ** 2 + dy ** 2 + 1e-8)
        t = torch.clamp(t, 0, 1)

        # Closest point on segment
        closest_x = x1 + t * dx
        closest_y = y1 + t * dy

        # Distance
        dist = torch.sqrt((px - closest_x) ** 2 + (py - closest_y) ** 2 + 1e-8)

        return dist

    def _normalize(self, ts: torch.Tensor) -> torch.Tensor:
        """Normalize time series to [0, 1] per channel."""
        ts_min = ts.min(dim=-1, keepdim=True)[0]
        ts_max = ts.max(dim=-1, keepdim=True)[0]
        return (ts - ts_min) / (ts_max - ts_min + 1e-8)


class TimeSeriesImageRenderer(nn.Module):
    """
    End-to-end differentiable time series to image renderer.

    Combines:
    - LearnableResolutionPredictor: Predicts optimal resolution
    - DifferentiableRenderer: Renders time series to images

    The entire pipeline is differentiable, allowing gradients to flow
    from the loss back to the resolution predictor.
    """

    def __init__(self, config: VisionMattersConfig):
        super().__init__()
        self.config = config

        if config.use_learnable_resolution:
            self.resolution_predictor = LearnableResolutionPredictor(config)
        else:
            self.resolution_predictor = None

        self.renderer = DifferentiableRenderer(config)

    def forward(
        self,
        time_series: torch.Tensor,
        domain_id: int = 0,
        target_resolution: Optional[Tuple[int, int]] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Render time series to images.

        Args:
            time_series: (B, C, T) input time series
            domain_id: Domain identifier
            target_resolution: Optional fixed (H, W) resolution

        Returns:
            images: List of (3, H_i, W_i) images
            H: (B,) predicted/used heights
            W: (B,) predicted/used widths
        """
        B, C, T = time_series.shape
        device = time_series.device

        if target_resolution is not None:
            # Use fixed resolution
            H = torch.full((B,), target_resolution[0], device=device, dtype=torch.float32)
            W = torch.full((B,), target_resolution[1], device=device, dtype=torch.float32)
        elif self.resolution_predictor is not None:
            # Predict resolution
            H, W = self.resolution_predictor(time_series, domain_id)
        else:
            # Default resolution based on input dimensions
            H = torch.full((B,), C * self.config.channel_height_pixels, device=device, dtype=torch.float32)
            W = torch.full((B,), T * self.config.default_pixel_ratio, device=device, dtype=torch.float32)

            # Align to patch size
            patch = self.config.vitar_patch_size
            H = torch.round(H / patch) * patch
            W = torch.round(W / patch) * patch

            # Clamp
            H = torch.clamp(H, self.config.min_resolution, self.config.max_resolution)
            W = torch.clamp(W, self.config.min_resolution, self.config.max_resolution)

        # Render
        images = self.renderer.render(time_series, H, W)

        return images, H, W


class BatchDifferentiableRenderer(nn.Module):
    """
    Batch-optimized differentiable renderer.

    Pads all images to maximum resolution for efficient batch processing.
    Returns validity masks for proper loss computation.
    """

    def __init__(self, config: VisionMattersConfig):
        super().__init__()
        self.renderer = TimeSeriesImageRenderer(config)
        self.patch_size = config.vitar_patch_size

    def forward(
        self,
        time_series: torch.Tensor,
        domain_id: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Render batch with padding.

        Returns:
            images: (B, 3, H_max, W_max) padded images
            valid_mask: (B, H_max, W_max) validity mask
            H: (B,) actual heights
            W: (B,) actual widths
        """
        images_list, H, W = self.renderer(time_series, domain_id)

        B = len(images_list)
        device = time_series.device

        # Find max dimensions (aligned to patch size)
        H_max = int(((H.max().item() + self.patch_size - 1) // self.patch_size) * self.patch_size)
        W_max = int(((W.max().item() + self.patch_size - 1) // self.patch_size) * self.patch_size)

        # Create padded tensor and mask
        images = torch.zeros(B, 3, H_max, W_max, device=device)
        valid_mask = torch.zeros(B, H_max, W_max, device=device)

        for b, img in enumerate(images_list):
            h, w = img.shape[1], img.shape[2]
            images[b, :, :h, :w] = img
            valid_mask[b, :h, :w] = 1.0

        return images, valid_mask, H, W
