"""
VisionMatters Main Model

End-to-end differentiable time series prediction model that:
1. Renders time series to images (learnable resolution)
2. Encodes images with ViTAR
3. Bridges to VLM with Q-Former
4. Generates predictions with regression head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
import logging

from ..config import VisionMattersConfig
from ..data.ts_to_image import TimeSeriesImageRenderer
from .vitar_encoder import ViTAREncoder
from .qformer_bridge import QFormerBridge
from .regression_head import RegressionHead

logger = logging.getLogger(__name__)


class VisionMattersForPrediction(nn.Module):
    """
    VisionMatters model for time series prediction.

    Architecture:
    Time Series (B, C, T)
        -> Resolution Predictor -> (H, W)
        -> Differentiable Renderer -> Images (B, 3, H, W)
        -> ViTAR Encoder -> Visual Features (B, N, D_vis)
        -> Q-Former Bridge -> VLM Input (B, Q, D_vlm)
        -> VLM Backbone (optional) -> Hidden States
        -> Regression Head -> Predictions (B, C, T_pred)
    """

    def __init__(self, config: VisionMattersConfig):
        super().__init__()
        self.config = config

        # Time series to image renderer (includes resolution predictor)
        self.renderer = TimeSeriesImageRenderer(config)

        # Visual encoder
        self.vitar = ViTAREncoder(config)

        # Modal bridge
        self.qformer = QFormerBridge(config)

        # VLM backbone (optional - can be loaded separately)
        self.vlm = None
        if config.vlm_model_name:
            self._init_vlm(config)

        # Regression head
        self.head = RegressionHead(config)

        # Loss weights
        self.resolution_reg_weight = 0.01

    def _init_vlm(self, config: VisionMattersConfig):
        """Initialize VLM backbone with optional LoRA."""
        try:
            from transformers import AutoModel

            logger.info(f"Loading VLM: {config.vlm_model_name}")
            self.vlm = AutoModel.from_pretrained(
                config.vlm_model_name,
                trust_remote_code=True,
            )

            # Apply LoRA if enabled
            if config.lora_enabled:
                self._apply_lora(config)

        except Exception as e:
            logger.warning(f"Could not load VLM: {e}. Using Q-Former output directly.")
            self.vlm = None

    def _apply_lora(self, config: VisionMattersConfig):
        """Apply LoRA adapters to VLM."""
        try:
            from peft import LoraConfig, get_peft_model

            lora_config = LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=config.lora_target_modules,
                bias="none",
            )
            self.vlm = get_peft_model(self.vlm, lora_config)
            logger.info("LoRA adapters applied to VLM")

        except ImportError:
            logger.warning("peft not installed, skipping LoRA")

    def forward(
        self,
        time_series: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        domain_id: int = 0,
        return_images: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            time_series: (B, C, T) input time series
            labels: Optional (B, C, T_pred) target values
            domain_id: Domain identifier for resolution prediction
            return_images: Whether to return rendered images

        Returns:
            Dict with:
            - predictions: (B, C, T_pred) predicted values
            - loss: Optional total loss
            - resolution_H: (B,) predicted heights
            - resolution_W: (B,) predicted widths
            - images: Optional list of rendered images
        """
        B, C, T = time_series.shape

        # 1. Render time series to images
        images, H, W = self.renderer(time_series, domain_id)

        # 2. Encode images with ViTAR
        visual_features = self.vitar(images, return_all_tokens=True)

        # 3. Bridge to VLM space with Q-Former
        if isinstance(visual_features, list):
            # Variable resolution - process each separately
            qformer_outputs = []
            for feat in visual_features:
                out = self.qformer(feat.unsqueeze(0))
                qformer_outputs.append(out)
            vlm_input = torch.cat(qformer_outputs, dim=0)  # (B, Q, D_vlm)
        else:
            vlm_input = self.qformer(visual_features)  # (B, Q, D_vlm)

        # 4. Process through VLM (if available)
        if self.vlm is not None:
            vlm_output = self.vlm(inputs_embeds=vlm_input).last_hidden_state
        else:
            vlm_output = vlm_input

        # 5. Generate predictions
        predictions = self.head(vlm_output, num_channels=C)

        # Build output dict
        output = {
            "predictions": predictions,
            "resolution_H": H,
            "resolution_W": W,
        }

        if return_images:
            output["images"] = images

        # Compute loss if labels provided
        if labels is not None:
            pred_loss = F.mse_loss(predictions, labels)
            res_loss = self._resolution_regularization(H, W, C, T)
            total_loss = pred_loss + self.resolution_reg_weight * res_loss

            output["loss"] = total_loss
            output["pred_loss"] = pred_loss
            output["resolution_loss"] = res_loss

        return output

    def _resolution_regularization(
        self,
        H: torch.Tensor,
        W: torch.Tensor,
        C: int,
        T: int,
    ) -> torch.Tensor:
        """
        Regularize predicted resolution.

        Encourages reasonable pixel-per-channel and pixel-per-timestep ratios.
        """
        # Target ratios
        target_h_per_channel = 16.0  # pixels per channel
        target_w_per_timestep = 1.0  # pixels per timestep

        # Actual ratios
        h_per_channel = H.float() / C
        w_per_timestep = W.float() / T

        # Penalize deviation from targets
        h_penalty = (h_per_channel - target_h_per_channel).abs().mean()
        w_penalty = (w_per_timestep - target_w_per_timestep).abs().mean()

        # Also penalize very large resolutions (computational cost)
        size_penalty = (H * W / (224 * 224) - 1).clamp(min=0).mean()

        return h_penalty + w_penalty + 0.1 * size_penalty

    def predict(
        self,
        time_series: torch.Tensor,
        domain_id: int = 0,
    ) -> torch.Tensor:
        """
        Inference-only prediction.

        Args:
            time_series: (B, C, T) input

        Returns:
            (B, C, T_pred) predictions
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(time_series, domain_id=domain_id)
        return output["predictions"]

    def get_trainable_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())


class VisionMattersForClassification(VisionMattersForPrediction):
    """
    VisionMatters variant for time series classification.
    """

    def __init__(self, config: VisionMattersConfig, num_classes: int):
        super().__init__(config)
        self.num_classes = num_classes

        # Replace regression head with classification head
        self.classifier = nn.Sequential(
            nn.Linear(config.vlm_hidden_size, config.head_hidden_dim),
            nn.LayerNorm(config.head_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.head_dropout),
            nn.Linear(config.head_hidden_dim, num_classes),
        )

    def forward(
        self,
        time_series: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        domain_id: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for classification.

        Args:
            time_series: (B, C, T) input
            labels: Optional (B,) class labels

        Returns:
            Dict with logits, loss, etc.
        """
        B, C, T = time_series.shape

        # Render and encode
        images, H, W = self.renderer(time_series, domain_id)
        visual_features = self.vitar(images, return_all_tokens=True)

        # Q-Former
        if isinstance(visual_features, list):
            qformer_outputs = []
            for feat in visual_features:
                out = self.qformer(feat.unsqueeze(0))
                qformer_outputs.append(out)
            vlm_input = torch.cat(qformer_outputs, dim=0)
        else:
            vlm_input = self.qformer(visual_features)

        # VLM
        if self.vlm is not None:
            vlm_output = self.vlm(inputs_embeds=vlm_input).last_hidden_state
        else:
            vlm_output = vlm_input

        # Classification
        pooled = vlm_output[:, 0, :]  # Use first token
        logits = self.classifier(pooled)

        output = {
            "logits": logits,
            "resolution_H": H,
            "resolution_W": W,
        }

        if labels is not None:
            loss = F.cross_entropy(logits, labels)
            output["loss"] = loss

        return output
