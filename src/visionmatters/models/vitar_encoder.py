"""
ViTAR Encoder Wrapper

Wraps pretrained ViTAR (Vision Transformer with Any Resolution) model.
Leverages Fuzzy Position Encoding for handling variable resolution inputs.
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional, Union
import logging

from ..config import VisionMattersConfig

logger = logging.getLogger(__name__)


class ViTAREncoder(nn.Module):
    """
    ViTAR Encoder for variable resolution image encoding.

    Key features:
    - Supports any input resolution (aligned to patch size)
    - Uses Fuzzy Position Encoding for resolution-agnostic processing
    - Can process variable-resolution batches
    """

    def __init__(self, config: VisionMattersConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.vitar_hidden_size
        self.patch_size = config.vitar_patch_size

        # Try to load pretrained ViTAR, fallback to standard ViT
        self.vitar = self._load_encoder(config)

        # Optional projection if dimensions don't match
        if hasattr(self.vitar, 'config'):
            vitar_dim = getattr(self.vitar.config, 'hidden_size', config.vitar_hidden_size)
        else:
            vitar_dim = config.vitar_hidden_size

        if vitar_dim != config.vitar_hidden_size:
            self.proj = nn.Linear(vitar_dim, config.vitar_hidden_size)
        else:
            self.proj = nn.Identity()

        # Freeze if specified
        if config.vitar_freeze:
            self._freeze_encoder()

    def _load_encoder(self, config: VisionMattersConfig) -> nn.Module:
        """Load pretrained encoder or create default."""
        try:
            # Try loading ViTAR from HuggingFace
            from transformers import AutoModel
            logger.info(f"Loading ViTAR from {config.vitar_model_name}")
            return AutoModel.from_pretrained(config.vitar_model_name)
        except Exception as e:
            logger.warning(f"Could not load ViTAR: {e}. Using default ViT.")
            return self._create_default_vit(config)

    def _create_default_vit(self, config: VisionMattersConfig) -> nn.Module:
        """Create a default ViT encoder."""
        try:
            from transformers import ViTModel, ViTConfig
            vit_config = ViTConfig(
                hidden_size=config.vitar_hidden_size,
                num_hidden_layers=12,
                num_attention_heads=16,
                intermediate_size=config.vitar_hidden_size * 4,
                patch_size=config.vitar_patch_size,
                image_size=224,  # Will be overridden by interpolation
            )
            return ViTModel(vit_config)
        except ImportError:
            logger.warning("transformers not available, using custom ViT")
            return SimpleViT(config)

    def _freeze_encoder(self):
        """Freeze encoder parameters."""
        for param in self.vitar.parameters():
            param.requires_grad = False
        logger.info("ViTAR encoder frozen")

    def forward(
        self,
        images: Union[torch.Tensor, List[torch.Tensor]],
        return_all_tokens: bool = False,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        Encode images to visual features.

        Args:
            images: Either (B, 3, H, W) tensor or List of (3, H_i, W_i) tensors
            return_all_tokens: If True, return all patch tokens; else return [CLS]

        Returns:
            If input is tensor: (B, N, D) or (B, D) features
            If input is list: List of (N_i, D) features
        """
        if isinstance(images, list):
            return self._forward_list(images, return_all_tokens)
        else:
            return self._forward_batch(images, return_all_tokens)

    def _forward_batch(
        self,
        images: torch.Tensor,
        return_all_tokens: bool,
    ) -> torch.Tensor:
        """Process batched images of same resolution."""
        # Standard forward pass
        outputs = self.vitar(pixel_values=images)

        if hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state
        else:
            features = outputs

        features = self.proj(features)

        if return_all_tokens:
            return features  # (B, N, D)
        else:
            return features[:, 0, :]  # (B, D) - CLS token

    def _forward_list(
        self,
        images: List[torch.Tensor],
        return_all_tokens: bool,
    ) -> List[torch.Tensor]:
        """Process list of variable-resolution images."""
        features_list = []

        for img in images:
            # Add batch dimension
            img_batch = img.unsqueeze(0)  # (1, 3, H, W)

            # Forward pass
            outputs = self.vitar(pixel_values=img_batch)

            if hasattr(outputs, 'last_hidden_state'):
                feat = outputs.last_hidden_state.squeeze(0)  # (N, D)
            else:
                feat = outputs.squeeze(0)

            feat = self.proj(feat)

            if return_all_tokens:
                features_list.append(feat)  # (N, D)
            else:
                features_list.append(feat[0:1, :])  # (1, D) - CLS token

        return features_list

    def forward_packed(
        self,
        images: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]:
        """
        Process images with sequence packing.

        Packs all image features into a single sequence with attention mask.

        Returns:
            packed_features: (1, sum(N_i), D)
            attention_mask: (sum(N_i), sum(N_i)) block diagonal
            sample_indices: List of (start, end) positions
        """
        features_list = self._forward_list(images, return_all_tokens=True)

        # Pack features
        packed = torch.cat(features_list, dim=0)  # (sum(N_i), D)

        # Build indices and mask
        sample_indices = []
        current_pos = 0
        for feat in features_list:
            n = feat.shape[0]
            sample_indices.append((current_pos, current_pos + n))
            current_pos += n

        # Block diagonal attention mask
        total_len = packed.shape[0]
        attention_mask = torch.zeros(
            total_len, total_len,
            device=packed.device, dtype=packed.dtype
        )
        for start, end in sample_indices:
            attention_mask[start:end, start:end] = 1.0

        return packed.unsqueeze(0), attention_mask, sample_indices


class SimpleViT(nn.Module):
    """
    Simple ViT implementation as fallback.

    Supports variable resolution through position embedding interpolation.
    """

    def __init__(self, config: VisionMattersConfig):
        super().__init__()
        self.patch_size = config.vitar_patch_size
        self.hidden_size = config.vitar_hidden_size

        # Patch embedding
        self.patch_embed = nn.Conv2d(
            3, config.vitar_hidden_size,
            kernel_size=config.vitar_patch_size,
            stride=config.vitar_patch_size,
        )

        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, config.vitar_hidden_size))

        # Position embedding (will be interpolated for different resolutions)
        self.pos_embed = nn.Parameter(torch.randn(1, 257, config.vitar_hidden_size))

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config.vitar_hidden_size, num_heads=16)
            for _ in range(12)
        ])

        self.norm = nn.LayerNorm(config.vitar_hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: (B, 3, H, W)

        Returns:
            (B, N+1, D) features including CLS token
        """
        B, C, H, W = pixel_values.shape

        # Patch embedding
        x = self.patch_embed(pixel_values)  # (B, D, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)    # (B, N, D)

        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, N+1, D)

        # Interpolate position embedding
        pos_embed = self._interpolate_pos_embed(x.shape[1], H, W)
        x = x + pos_embed

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        return x

    def _interpolate_pos_embed(
        self,
        num_tokens: int,
        H: int,
        W: int,
    ) -> torch.Tensor:
        """Interpolate position embeddings for different resolutions."""
        # Original grid size (assuming 224x224 with patch_size=14 -> 16x16)
        orig_size = int((self.pos_embed.shape[1] - 1) ** 0.5)

        # New grid size
        new_h = H // self.patch_size
        new_w = W // self.patch_size

        # Separate CLS and patch embeddings
        cls_embed = self.pos_embed[:, :1, :]
        patch_embed = self.pos_embed[:, 1:, :]

        # Reshape and interpolate
        patch_embed = patch_embed.reshape(1, orig_size, orig_size, -1)
        patch_embed = patch_embed.permute(0, 3, 1, 2)  # (1, D, H, W)

        patch_embed = nn.functional.interpolate(
            patch_embed,
            size=(new_h, new_w),
            mode='bicubic',
            align_corners=False,
        )

        patch_embed = patch_embed.permute(0, 2, 3, 1).reshape(1, -1, self.hidden_size)

        return torch.cat([cls_embed, patch_embed], dim=1)


class TransformerBlock(nn.Module):
    """Standard transformer block."""

    def __init__(self, hidden_size: int, num_heads: int = 16):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(
            hidden_size, num_heads,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out

        # MLP
        x = x + self.mlp(self.norm2(x))

        return x
