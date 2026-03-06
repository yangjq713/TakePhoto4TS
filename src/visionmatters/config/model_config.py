"""
VisionMatters Model Configuration (v2 — Lightweight Baseline)
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class VisionMattersConfig:

    # ViT Encoder
    vitar_model_name: str = "google/vit-base-patch16-224"
    vitar_hidden_size: int = 768
    vitar_patch_size: int = 16
    vitar_freeze: bool = True

    # Image (fixed resolution, static rendering)
    image_size: int = 224
    renderer_line_width: int = 2
    renderer_layout: str = "stacked"

    # Q-Former Bridge (optional, lightweight)
    use_qformer: bool = False
    qformer_hidden_size: int = 768
    qformer_num_layers: int = 2
    qformer_num_heads: int = 12
    qformer_num_query_tokens: int = 32
    qformer_dropout: float = 0.1

    # VLM Backbone (optional, disabled by default)
    vlm_model_name: Optional[str] = None
    vlm_hidden_size: int = 768

    # LoRA Adapter
    lora_enabled: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )

    # Regression Head
    prediction_length: int = 96
    head_hidden_dim: int = 768
    head_dropout: float = 0.1
    head_num_layers: int = 2
    head_pooling: str = "mean"

    # Legacy compat fields (unused in v2, kept for from_dict)
    use_learnable_resolution: bool = False
    resolution_feature_dim: int = 64
    resolution_hidden_dim: int = 128
    min_resolution: int = 48
    max_resolution: int = 448
    renderer_sigma: float = 1.5
    renderer_num_colors: int = 64
    default_pixel_ratio: float = 1.0
    channel_height_pixels: int = 16
    image_channels: int = 3

    def __post_init__(self):
        assert self.image_size % self.vitar_patch_size == 0
        if self.use_qformer:
            assert self.qformer_hidden_size % self.qformer_num_heads == 0
        # Align vlm_hidden_size when VLM is disabled
        if self.vlm_model_name is None:
            self.vlm_hidden_size = (
                self.qformer_hidden_size if self.use_qformer
                else self.vitar_hidden_size
            )

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

    @classmethod
    def from_dict(cls, config_dict: dict) -> "VisionMattersConfig":
        return cls(**{
            k: v for k, v in config_dict.items()
            if k in cls.__dataclass_fields__
        })

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "VisionMattersConfig":
        import yaml
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict.get('model', config_dict))
