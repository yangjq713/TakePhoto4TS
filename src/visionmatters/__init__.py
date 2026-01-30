"""
VisionMatters: Adaptive Channel Number Time Series Prediction via Vision

Core idea: Use VLM's "photography" method to convert time series with
arbitrary Channel/Context Length into images for adaptive channel
time series prediction and analysis.
"""

__version__ = "0.1.0"

from .config import VisionMattersConfig, TrainingArguments
from .models import VisionMattersForPrediction

__all__ = [
    "VisionMattersConfig",
    "TrainingArguments",
    "VisionMattersForPrediction",
]
