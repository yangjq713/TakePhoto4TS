"""
VisionMatters Model Configuration

Defines all model architecture hyperparameters including:
- ViTAR Encoder settings
- Resolution Predictor settings
- Q-Former Bridge settings
- VLM Backbone settings
- LoRA adapter settings
- Regression Head settings
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class VisionMattersConfig:
    """Configuration for VisionMatters model architecture."""

    # ==================== ViTAR Encoder ====================
    # Uses pretrained ViTAR model with Fuzzy Position Encoding
    vitar_model_name: str = "ViTAR-Large"
    vitar_hidden_size: int = 1024
    vitar_patch_size: int = 14
    vitar_freeze: bool = False

    # ==================== Resolution Predictor ====================
    # Learnable module to predict optimal image resolution
    use_learnable_resolution: bool = True
    resolution_feature_dim: int = 64
    resolution_hidden_dim: int = 128
    min_resolution: int = 56  # Minimum H or W (4 patches)
    max_resolution: int = 448  # Maximum H or W (32 patches)

    # ==================== Q-Former Bridge ====================
    # Modal bridge between visual features and VLM
    qformer_hidden_size: int = 768
    qformer_num_layers: int = 6
    qformer_num_heads: int = 12
    qformer_num_query_tokens: int = 32
    qformer_dropout: float = 0.1

    # ==================== VLM Backbone ====================
    # Qwen-VL as the language model backbone
    vlm_model_name: str = "Qwen/Qwen2-VL-2B-Instruct"
    vlm_hidden_size: int = 1536

    # ==================== LoRA Adapter ====================
    # Low-Rank Adaptation for efficient fine-tuning
    lora_enabled: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )

    # ==================== Regression Head ====================
    # Output head for time series prediction
    prediction_length: int = 96
    head_hidden_dim: int = 1536
    head_dropout: float = 0.1
    head_num_layers: int = 2

    # ==================== Time Series to Image ====================
    # Fallback settings when not using learnable resolution
    default_pixel_ratio: float = 1.0
    channel_height_pixels: int = 16
    image_channels: int = 3

    # ==================== Differentiable Renderer ====================
    # Soft rasterization parameters
    renderer_sigma: float = 1.5
    renderer_num_colors: int = 64

    def __post_init__(self):
        """Validate configuration after initialization."""
        assert self.min_resolution % self.vitar_patch_size == 0, \
            f"min_resolution must be divisible by patch_size"
        assert self.max_resolution % self.vitar_patch_size == 0, \
            f"max_resolution must be divisible by patch_size"
        assert self.qformer_hidden_size % self.qformer_num_heads == 0, \
            f"qformer_hidden_size must be divisible by num_heads"

    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            k: v for k, v in self.__dict__.items()
            if not k.startswith('_')
        }

    @classmethod
    def from_dict(cls, config_dict: dict) -> "VisionMattersConfig":
        """Create config from dictionary."""
        return cls(**{
            k: v for k, v in config_dict.items()
            if k in cls.__dataclass_fields__
        })

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "VisionMattersConfig":
        """Load config from YAML file."""
        import yaml
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict.get('model', config_dict))
