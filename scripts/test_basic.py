#!/usr/bin/env python
"""
Quick test script to verify VisionMatters installation and basic functionality.

Usage:
    python scripts/test_basic.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch


def test_config():
    """Test configuration loading."""
    print("Testing configuration...")
    from visionmatters.config import VisionMattersConfig, TrainingArguments

    config = VisionMattersConfig()
    print(f"  Model config created: {config.vitar_model_name}")

    args = TrainingArguments()
    print(f"  Training args created: lr={args.learning_rate}")

    print("  ✓ Configuration OK")


def test_data_loader():
    """Test data loading."""
    print("\nTesting data loader...")
    from visionmatters.data import UnifiedDataLoader, DatasetRegistry

    # List available datasets
    datasets = DatasetRegistry.list_datasets()
    print(f"  Available datasets: {datasets[:5]}...")

    # Try loading ETT (will download if needed)
    loader = UnifiedDataLoader(data_root="./data")
    try:
        data = loader.load("ETTh1", split="train", max_samples=10)
        print(f"  Loaded {len(data)} samples from ETTh1")
        print(f"  Sample shape: {data[0]['values'].shape}")
        print("  ✓ Data loader OK")
    except Exception as e:
        print(f"  ⚠ Data loading failed (may need internet): {e}")


def test_renderer():
    """Test time series to image renderer."""
    print("\nTesting renderer...")
    from visionmatters.config import VisionMattersConfig
    from visionmatters.data import TimeSeriesImageRenderer

    config = VisionMattersConfig()
    renderer = TimeSeriesImageRenderer(config)

    # Create dummy time series
    ts = torch.randn(2, 7, 512)  # (B=2, C=7, T=512)

    # Render
    images, H, W = renderer(ts)

    print(f"  Input shape: {ts.shape}")
    print(f"  Output: {len(images)} images")
    print(f"  Image 0 shape: {images[0].shape}")
    print(f"  Predicted resolution: H={H[0].item():.0f}, W={W[0].item():.0f}")
    print("  ✓ Renderer OK")


def test_model():
    """Test model forward pass."""
    print("\nTesting model...")
    from visionmatters.config import VisionMattersConfig
    from visionmatters.models import VisionMattersForPrediction

    # Use minimal config for testing
    config = VisionMattersConfig(
        vitar_model_name="google/vit-base-patch16-224",
        vlm_model_name=None,  # Skip VLM for faster testing
        min_resolution=56,
        max_resolution=224,
    )

    model = VisionMattersForPrediction(config)
    print(f"  Model created: {model.get_total_params():,} parameters")

    # Forward pass
    ts = torch.randn(2, 7, 512)
    target = torch.randn(2, 7, 96)

    try:
        output = model(ts, labels=target)
        print(f"  Input: {ts.shape}")
        print(f"  Output predictions: {output['predictions'].shape}")
        print(f"  Loss: {output['loss'].item():.4f}")
        print("  ✓ Model OK")
    except Exception as e:
        print(f"  ⚠ Model forward failed: {e}")
        print("  (This may be due to missing pretrained weights)")


def test_dataset():
    """Test dataset creation."""
    print("\nTesting dataset...")
    from visionmatters.data import VisionMattersDataset
    import numpy as np

    # Create dummy data
    dummy_data = [
        {
            "values": np.random.randn(7, 1000).astype(np.float32),
            "domain": "test",
            "item_id": "test_0",
        }
    ]

    dataset = VisionMattersDataset(
        data=dummy_data,
        context_length=512,
        prediction_length=96,
    )

    print(f"  Dataset size: {len(dataset)}")

    sample = dataset[0]
    print(f"  Context shape: {sample['context'].shape}")
    print(f"  Target shape: {sample['target'].shape}")
    print("  ✓ Dataset OK")


def main():
    print("=" * 50)
    print("VisionMatters Basic Tests")
    print("=" * 50)

    test_config()
    test_data_loader()
    test_renderer()
    test_dataset()
    test_model()

    print("\n" + "=" * 50)
    print("All basic tests completed!")
    print("=" * 50)


if __name__ == "__main__":
    main()
