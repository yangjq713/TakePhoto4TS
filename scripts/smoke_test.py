#!/usr/bin/env python
"""Smoke test: renderer + model forward + backward on GPU."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np
from visionmatters.config import VisionMattersConfig
from visionmatters.models import VisionMattersForPrediction
from visionmatters.data.static_renderer import render_ts_to_image

def main():
    # 1. Config
    config = VisionMattersConfig()
    print(f"Config: image_size={config.image_size}, prediction_length={config.prediction_length}")

    # 2. Static renderer
    num_channels = 7
    context_len = 512
    ts = np.random.randn(num_channels, context_len)
    img = render_ts_to_image(ts, height=224, width=224, layout="stacked")
    assert img.shape == (3, 224, 224), f"Wrong shape: {img.shape}"
    assert 0 <= img.min() and img.max() <= 1, "Values out of range"
    print(f"Renderer OK: ts={ts.shape} -> img={img.shape}")

    # 3. Model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    model = VisionMattersForPrediction(config).to(device)
    total = model.get_total_params()
    trainable = model.get_trainable_params()
    print(f"Params: {total:,} total, {trainable:,} trainable")

    # 4. Forward pass — labels shape: (B, C, T_pred)
    B = 4
    images = torch.randn(B, 3, 224, 224, device=device)
    labels = torch.randn(B, num_channels, config.prediction_length, device=device)

    output = model(images=images, labels=labels, num_channels=num_channels)
    preds = output["predictions"]
    loss = output["loss"]
    print(f"Predictions: {preds.shape}")  # expect (4, 7, 96)
    print(f"Loss: {loss.item():.4f}")

    assert preds.shape == (B, num_channels, config.prediction_length), \
        f"Unexpected prediction shape: {preds.shape}"

    # 5. Backward pass
    loss.backward()
    grad_names = [n for n, p in model.named_parameters() if p.grad is not None]
    vit_has_grad = any("vitar" in n for n in grad_names)
    head_has_grad = any("head" in n for n in grad_names)
    print(f"Params with gradients: {len(grad_names)}")
    print(f"ViT frozen (no grad): {not vit_has_grad}")
    print(f"Head trainable (has grad): {head_has_grad}")

    assert not vit_has_grad, "ViT should be frozen!"
    assert head_has_grad, "Head should be trainable!"

    print("\n=== SMOKE TEST PASSED ===")


if __name__ == "__main__":
    main()
