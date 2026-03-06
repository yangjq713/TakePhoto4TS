"""
Data Collator for VisionMatters

Handles batching of variable-length time series and images.
Supports both padding and sequence packing strategies.
"""

import torch
from torch.nn.utils.rnn import pad_sequence
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class VisionMattersCollator:
    """
    Collator for VisionMatters batches.

    Handles variable channel counts by:
    1. Grouping samples by channel count (optional)
    2. Padding to max channels in batch
    3. Creating attention masks for valid channels
    """

    pad_to_max_channels: bool = True
    max_channels: Optional[int] = None
    return_tensors: str = "pt"

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Collate batch of samples.

        Args:
            batch: List of dicts with "context", "target", "num_channels", etc.

        Returns:
            Collated batch dict with:
            - context: (B, C_max, T) padded contexts
            - target: (B, C_max, T_pred) padded targets
            - channel_mask: (B, C_max) valid channel mask
            - num_channels: (B,) original channel counts
            - domains: List[str] domain labels
        """
        contexts = [item["context"] for item in batch]
        targets = [item["target"] for item in batch]
        num_channels = [item["num_channels"] for item in batch]
        domains = [item.get("domain", "unknown") for item in batch]

        B = len(batch)

        # Find max channels
        C_max = max(num_channels)
        if self.max_channels:
            C_max = min(C_max, self.max_channels)

        T_ctx = contexts[0].shape[-1]
        T_pred = targets[0].shape[-1]

        # Pad to max channels
        if self.pad_to_max_channels:
            padded_contexts = torch.zeros(B, C_max, T_ctx)
            padded_targets = torch.zeros(B, C_max, T_pred)
            channel_mask = torch.zeros(B, C_max)

            for i, (ctx, tgt, nc) in enumerate(zip(contexts, targets, num_channels)):
                nc = min(nc, C_max)
                padded_contexts[i, :nc, :] = ctx[:nc, :]
                padded_targets[i, :nc, :] = tgt[:nc, :]
                channel_mask[i, :nc] = 1.0
        else:
            # No padding - return list
            padded_contexts = contexts
            padded_targets = targets
            channel_mask = None

        result = {
            "context": padded_contexts,
            "target": padded_targets,
            "channel_mask": channel_mask,
            "num_channels": torch.tensor(num_channels),
            "domains": domains,
        }

        # Stack pre-rendered images if available
        if "image" in batch[0]:
            result["images"] = torch.stack([item["image"] for item in batch])

        if "stats" in batch[0]:
            result["stats"] = [item["stats"] for item in batch]

        return result


class VariableResolutionCollator:
    """
    Collator that handles variable resolution images.

    For use after rendering time series to images.
    Returns list of images (not padded tensor) for ViTAR processing.
    """

    def __init__(self, renderer=None):
        """
        Args:
            renderer: Optional TimeSeriesImageRenderer for on-the-fly rendering
        """
        self.renderer = renderer

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Collate batch with optional rendering.

        If renderer is provided, renders time series to images.
        Otherwise, expects pre-rendered images in batch.
        """
        if self.renderer is not None:
            # Stack contexts for batch rendering
            contexts = torch.stack([item["context"] for item in batch])
            domain_ids = [item.get("domain_id", 0) for item in batch]

            # Render (use first domain_id for simplicity)
            images, H, W = self.renderer(contexts, domain_ids[0])
        else:
            images = [item["image"] for item in batch]
            H = torch.tensor([img.shape[1] for img in images])
            W = torch.tensor([img.shape[2] for img in images])

        targets = torch.stack([item["target"] for item in batch])
        num_channels = torch.tensor([item["num_channels"] for item in batch])

        return {
            "images": images,  # List of (3, H_i, W_i)
            "targets": targets,  # (B, C, T_pred)
            "num_channels": num_channels,
            "resolution_H": H,
            "resolution_W": W,
            "domains": [item.get("domain", "unknown") for item in batch],
        }


class SequencePackingCollator:
    """
    Collator using sequence packing for efficient variable-length processing.

    Packs multiple sequences into a single tensor with attention mask
    to prevent cross-sequence attention.
    """

    def __init__(self, max_total_length: int = 4096):
        """
        Args:
            max_total_length: Maximum total sequence length after packing
        """
        self.max_total_length = max_total_length

    def __call__(
        self,
        visual_features: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]:
        """
        Pack variable-length visual features.

        Args:
            visual_features: List of (N_i, D) feature tensors

        Returns:
            packed: (1, sum(N_i), D) packed features
            attention_mask: (sum(N_i), sum(N_i)) block diagonal mask
            sample_indices: List of (start, end) for each sample
        """
        # Concatenate features
        packed = torch.cat(visual_features, dim=0)  # (sum(N_i), D)

        # Build sample indices
        sample_indices = []
        current_pos = 0
        for feat in visual_features:
            n = feat.shape[0]
            sample_indices.append((current_pos, current_pos + n))
            current_pos += n

        # Build block diagonal attention mask
        total_len = packed.shape[0]
        attention_mask = torch.zeros(total_len, total_len, device=packed.device)

        for start, end in sample_indices:
            attention_mask[start:end, start:end] = 1.0

        return packed.unsqueeze(0), attention_mask, sample_indices
