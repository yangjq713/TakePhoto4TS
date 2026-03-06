"""
PyTorch Dataset Classes for VisionMatters

Provides:
- VisionMattersDataset: Base dataset with windowing
- WindowDataset: Sliding window dataset for long sequences
"""

import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Callable, Any, Union
import numpy as np

from .static_renderer import render_ts_to_image


class VisionMattersDataset(Dataset):
    """
    Base dataset for VisionMatters.

    Handles time series data with configurable context and prediction lengths.
    Supports multiple data sources through the unified loader interface.
    """

    def __init__(
        self,
        data: List[Dict[str, Any]],
        context_length: int = 512,
        prediction_length: int = 96,
        stride: int = 1,
        transform: Optional[Callable] = None,
        normalize: bool = True,
        render_images: bool = True,
        image_size: int = 224,
        renderer_line_width: int = 2,
        renderer_layout: str = "stacked",
    ):
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.stride = stride
        self.transform = transform
        self.normalize = normalize
        self.render_images = render_images
        self.image_size = image_size
        self.renderer_line_width = renderer_line_width
        self.renderer_layout = renderer_layout

        # Build sample index
        self.samples = []
        self._build_samples(data)

    def _build_samples(self, data: List[Dict[str, Any]]):
        """Build list of (data_idx, start_idx) tuples for all valid windows."""
        total_length = self.context_length + self.prediction_length

        for data_idx, item in enumerate(data):
            values = item["values"]
            T = values.shape[-1]

            if T < total_length:
                # Use entire sequence if too short
                self.samples.append({
                    "data_idx": data_idx,
                    "start_idx": 0,
                    "values": values,
                    "domain": item.get("domain", "unknown"),
                    "item_id": item.get("item_id", str(data_idx)),
                    "pad_context": max(0, self.context_length - T + self.prediction_length),
                    "pad_target": max(0, total_length - T),
                })
            else:
                # Create sliding windows
                for start in range(0, T - total_length + 1, self.stride):
                    self.samples.append({
                        "data_idx": data_idx,
                        "start_idx": start,
                        "values": values,
                        "domain": item.get("domain", "unknown"),
                        "item_id": item.get("item_id", str(data_idx)),
                        "pad_context": 0,
                        "pad_target": 0,
                    })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        values = sample["values"]
        start = sample["start_idx"]

        # Extract context and target
        context_end = start + self.context_length
        target_end = context_end + self.prediction_length

        context = values[:, start:context_end].copy()
        target = values[:, context_end:target_end].copy()

        # Handle padding for short sequences
        if sample["pad_context"] > 0:
            context = np.pad(
                context,
                ((0, 0), (sample["pad_context"], 0)),
                mode='edge'
            )
        if sample["pad_target"] > 0:
            target = np.pad(
                target,
                ((0, 0), (0, sample["pad_target"])),
                mode='edge'
            )

        # Normalize
        if self.normalize:
            context, target, stats = self._normalize(context, target)
        else:
            stats = {}

        # Apply transform
        if self.transform:
            context, target = self.transform(context, target)

        result = {
            "context": torch.tensor(context, dtype=torch.float32),
            "target": torch.tensor(target, dtype=torch.float32),
            "num_channels": context.shape[0],
            "domain": sample["domain"],
            "item_id": sample["item_id"],
            "stats": stats,
        }

        if self.render_images:
            image = render_ts_to_image(
                context,
                height=self.image_size,
                width=self.image_size,
                line_width=self.renderer_line_width,
                layout=self.renderer_layout,
            )
            result["image"] = torch.tensor(image, dtype=torch.float32)

        return result

    def _normalize(
        self,
        context: np.ndarray,
        target: np.ndarray,
    ) -> tuple:
        """Normalize using context statistics."""
        mean = context.mean(axis=-1, keepdims=True)
        std = context.std(axis=-1, keepdims=True) + 1e-8

        context_norm = (context - mean) / std
        target_norm = (target - mean) / std

        stats = {
            "mean": mean.squeeze(-1),
            "std": std.squeeze(-1),
        }

        return context_norm, target_norm, stats


class WindowDataset(Dataset):
    """
    Sliding window dataset for long time series.

    More memory-efficient than VisionMattersDataset for very long sequences.
    """

    def __init__(
        self,
        values: np.ndarray,
        context_length: int = 512,
        prediction_length: int = 96,
        stride: int = 1,
        domain: str = "unknown",
    ):
        """
        Args:
            values: (C, T) time series array
            context_length: Context window size
            prediction_length: Prediction horizon
            stride: Window stride
            domain: Domain label
        """
        self.values = values
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.stride = stride
        self.domain = domain

        self.total_length = context_length + prediction_length
        self.num_windows = max(1, (values.shape[-1] - self.total_length) // stride + 1)

    def __len__(self) -> int:
        return self.num_windows

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        start = idx * self.stride
        context_end = start + self.context_length
        target_end = context_end + self.prediction_length

        context = self.values[:, start:context_end].copy()
        target = self.values[:, context_end:target_end].copy()

        # Normalize
        mean = context.mean(axis=-1, keepdims=True)
        std = context.std(axis=-1, keepdims=True) + 1e-8
        context = (context - mean) / std
        target = (target - mean) / std

        return {
            "context": torch.tensor(context, dtype=torch.float32),
            "target": torch.tensor(target, dtype=torch.float32),
            "num_channels": context.shape[0],
            "domain": self.domain,
            "stats": {"mean": mean.squeeze(), "std": std.squeeze()},
        }


class MultiDomainDataset(Dataset):
    """
    Dataset that combines multiple domains with domain labels.

    Useful for multi-domain pretraining.
    """

    def __init__(
        self,
        datasets: Dict[str, Dataset],
        domain_weights: Optional[Dict[str, float]] = None,
    ):
        """
        Args:
            datasets: Dict mapping domain name to dataset
            domain_weights: Optional sampling weights per domain
        """
        self.datasets = datasets
        self.domain_names = list(datasets.keys())
        self.domain_to_id = {name: i for i, name in enumerate(self.domain_names)}

        # Build global index
        self.samples = []
        for domain, ds in datasets.items():
            for i in range(len(ds)):
                self.samples.append((domain, i))

        # Compute weights
        if domain_weights:
            self.weights = []
            for domain, _ in self.samples:
                self.weights.append(domain_weights.get(domain, 1.0))
            self.weights = np.array(self.weights)
            self.weights /= self.weights.sum()
        else:
            self.weights = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        domain, local_idx = self.samples[idx]
        item = self.datasets[domain][local_idx]
        item["domain"] = domain
        item["domain_id"] = self.domain_to_id[domain]
        return item

    def get_sampler_weights(self) -> Optional[np.ndarray]:
        """Get weights for WeightedRandomSampler."""
        return self.weights
