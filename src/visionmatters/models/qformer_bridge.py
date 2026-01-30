"""
Q-Former Bridge Module

Bridges visual features from ViTAR to VLM input space.
Uses learnable query tokens with cross-attention to visual features.
"""

import torch
import torch.nn as nn
from typing import Optional

from ..config import VisionMattersConfig


class QFormerLayer(nn.Module):
    """Single Q-Former layer with self-attention and cross-attention."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        cross_attention_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Self-attention
        self.self_attn = nn.MultiheadAttention(
            hidden_size, num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.self_attn_norm = nn.LayerNorm(hidden_size)

        # Cross-attention to visual features
        self.cross_attn = nn.MultiheadAttention(
            hidden_size, num_heads,
            dropout=dropout,
            batch_first=True,
            kdim=cross_attention_dim,
            vdim=cross_attention_dim,
        )
        self.cross_attn_norm = nn.LayerNorm(hidden_size)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, Q, D) query tokens
            encoder_hidden_states: (B, N, D_enc) visual features
            encoder_attention_mask: Optional (B, N) mask

        Returns:
            (B, Q, D) updated query tokens
        """
        # Self-attention
        residual = hidden_states
        hidden_states = self.self_attn_norm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states, hidden_states, hidden_states
        )
        hidden_states = residual + hidden_states

        # Cross-attention
        residual = hidden_states
        hidden_states = self.cross_attn_norm(hidden_states)

        # Convert mask format if needed
        if encoder_attention_mask is not None:
            # (B, N) -> (B, 1, N) for broadcasting
            key_padding_mask = (1 - encoder_attention_mask).bool()
        else:
            key_padding_mask = None

        hidden_states, _ = self.cross_attn(
            hidden_states,
            encoder_hidden_states,
            encoder_hidden_states,
            key_padding_mask=key_padding_mask,
        )
        hidden_states = residual + hidden_states

        # FFN
        residual = hidden_states
        hidden_states = self.ffn_norm(hidden_states)
        hidden_states = self.ffn(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class QFormerBridge(nn.Module):
    """
    Q-Former module for bridging visual and language modalities.

    Uses learnable query tokens that attend to visual features
    and produce fixed-length representations for the VLM.
    """

    def __init__(self, config: VisionMattersConfig):
        super().__init__()
        self.config = config
        self.num_query_tokens = config.qformer_num_query_tokens

        # Learnable query tokens
        self.query_tokens = nn.Parameter(
            torch.randn(1, config.qformer_num_query_tokens, config.qformer_hidden_size)
        )
        nn.init.normal_(self.query_tokens, std=0.02)

        # Q-Former layers
        self.layers = nn.ModuleList([
            QFormerLayer(
                hidden_size=config.qformer_hidden_size,
                num_heads=config.qformer_num_heads,
                cross_attention_dim=config.vitar_hidden_size,
                dropout=config.qformer_dropout,
            )
            for _ in range(config.qformer_num_layers)
        ])

        # Projection to VLM dimension
        self.proj = nn.Linear(config.qformer_hidden_size, config.vlm_hidden_size)
        self.norm = nn.LayerNorm(config.vlm_hidden_size)

    def forward(
        self,
        visual_features: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Bridge visual features to VLM input space.

        Args:
            visual_features: (B, N, D_vis) from ViTAR
            attention_mask: Optional (B, N) mask for visual features

        Returns:
            (B, Q, D_vlm) query outputs for VLM
        """
        B = visual_features.shape[0]

        # Expand query tokens for batch
        queries = self.query_tokens.expand(B, -1, -1)  # (B, Q, D)

        # Process through Q-Former layers
        for layer in self.layers:
            queries = layer(
                hidden_states=queries,
                encoder_hidden_states=visual_features,
                encoder_attention_mask=attention_mask,
            )

        # Project to VLM dimension
        output = self.proj(queries)  # (B, Q, D_vlm)
        output = self.norm(output)

        return output

    def forward_packed(
        self,
        visual_features: torch.Tensor,
        attention_mask: torch.Tensor,
        sample_indices: list,
    ) -> torch.Tensor:
        """
        Process packed visual features.

        Args:
            visual_features: (1, sum(N_i), D) packed features
            attention_mask: (sum(N_i), sum(N_i)) block diagonal mask
            sample_indices: List of (start, end) for each sample

        Returns:
            (B, Q, D_vlm) query outputs
        """
        B = len(sample_indices)
        device = visual_features.device

        # Process each sample separately (unpack)
        outputs = []
        for start, end in sample_indices:
            feat = visual_features[:, start:end, :]  # (1, N_i, D)
            out = self.forward(feat)  # (1, Q, D_vlm)
            outputs.append(out)

        return torch.cat(outputs, dim=0)  # (B, Q, D_vlm)
