"""
VisionMatters Model (v2 — Lightweight Baseline)

Pipeline:
  Pre-rendered images (B, 3, 224, 224)
    -> Frozen ViT -> (B, N, D)
    -> [Optional: Q-Former] -> (B, Q, D)
    -> Regression Head -> (B, C, T_pred)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import logging

from ..config import VisionMattersConfig
from .vitar_encoder import ViTAREncoder
from .qformer_bridge import QFormerBridge
from .regression_head import RegressionHead

logger = logging.getLogger(__name__)


class VisionMattersForPrediction(nn.Module):

    def __init__(self, config: VisionMattersConfig):
        super().__init__()
        self.config = config

        # Visual encoder (frozen by default)
        self.vitar = ViTAREncoder(config)

        # Optional lightweight Q-Former
        self.qformer = QFormerBridge(config) if config.use_qformer else None

        # Optional VLM backbone
        self.vlm = None
        if config.vlm_model_name:
            self._init_vlm(config)

        # Regression head
        self.head = RegressionHead(config)

    def _init_vlm(self, config: VisionMattersConfig):
        try:
            from transformers import AutoModel
            logger.info(f"Loading VLM: {config.vlm_model_name}")
            self.vlm = AutoModel.from_pretrained(
                config.vlm_model_name, trust_remote_code=True,
            )
            if config.lora_enabled:
                self._apply_lora(config)
        except Exception as e:
            logger.warning(f"Could not load VLM: {e}. Skipping.")
            self.vlm = None

    def _apply_lora(self, config: VisionMattersConfig):
        try:
            from peft import LoraConfig, get_peft_model
            lora_config = LoraConfig(
                r=config.lora_r, lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=config.lora_target_modules, bias="none",
            )
            self.vlm = get_peft_model(self.vlm, lora_config)
        except ImportError:
            logger.warning("peft not installed, skipping LoRA")

    def forward(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        num_channels: Optional[int] = None,
        channel_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            images: (B, 3, H, W) pre-rendered time series images
            labels: (B, C, T_pred) targets
            num_channels: C for output projection
            channel_mask: (B, C) valid channel mask
        """
        # 1. Visual encoding — (B, N, D)
        features = self.vitar(images, return_all_tokens=True)

        # 2. Optional Q-Former — (B, Q, D)
        if self.qformer is not None:
            features = self.qformer(features)

        # 3. Optional VLM
        if self.vlm is not None:
            features = self.vlm(inputs_embeds=features).last_hidden_state

        # 4. Regression head
        if num_channels is None:
            num_channels = labels.shape[1] if labels is not None else 1
        pooling = getattr(self.config, 'head_pooling', 'mean')
        predictions = self.head(features, num_channels=num_channels, pooling=pooling)

        output = {"predictions": predictions}

        if labels is not None:
            if channel_mask is not None:
                mask = channel_mask.unsqueeze(-1)
                loss = F.mse_loss(predictions * mask, labels * mask)
            else:
                loss = F.mse_loss(predictions, labels)
            output["loss"] = loss

        return output

    def predict(self, images: torch.Tensor, num_channels: int = 1) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return self.forward(images, num_channels=num_channels)["predictions"]

    def get_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
