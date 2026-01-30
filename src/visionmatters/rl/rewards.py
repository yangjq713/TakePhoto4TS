"""
Extended Reward Functions for GRPO

Provides comprehensive reward signals for time series prediction:
- Accuracy rewards (MSE, MAE, MAPE)
- Domain constraint rewards (non-negative, range)
- Temporal pattern rewards (trend, seasonality, smoothness)
- Multi-channel relationship rewards (correlation)
- Uncertainty calibration rewards
"""

import torch
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from dataclasses import dataclass, field


class ExtendedRewardFunctions:
    """
    Collection of reward functions for GRPO training.

    All functions return (B,) tensor of rewards per sample.
    Higher reward = better prediction.
    """

    # ==================== Accuracy Rewards ====================

    @staticmethod
    def r_mse(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Negative MSE reward (higher is better)."""
        mse = F.mse_loss(predictions, targets, reduction='none')
        return -mse.mean(dim=(-1, -2))  # (B,)

    @staticmethod
    def r_mae(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Negative MAE reward."""
        mae = F.l1_loss(predictions, targets, reduction='none')
        return -mae.mean(dim=(-1, -2))

    @staticmethod
    def r_mape(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """Negative MAPE reward."""
        mape = (predictions - targets).abs() / (targets.abs() + eps)
        return -mape.mean(dim=(-1, -2))

    @staticmethod
    def r_smape(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """Negative SMAPE reward."""
        smape = 2 * (predictions - targets).abs() / (predictions.abs() + targets.abs() + eps)
        return -smape.mean(dim=(-1, -2))

    # ==================== Domain Constraint Rewards ====================

    @staticmethod
    def r_domain(
        predictions: torch.Tensor,
        constraints: Dict,
    ) -> torch.Tensor:
        """
        Domain constraint reward.

        Constraints dict can contain:
        - non_negative: bool
        - min_value: float
        - max_value: float
        - integer: bool
        """
        B = predictions.shape[0]
        device = predictions.device
        reward = torch.zeros(B, device=device)

        # Non-negative constraint
        if constraints.get("non_negative", False):
            negative_penalty = torch.clamp(-predictions, min=0).sum(dim=(-1, -2))
            reward = reward - negative_penalty

        # Min value constraint
        if "min_value" in constraints:
            below_min = torch.clamp(constraints["min_value"] - predictions, min=0)
            reward = reward - below_min.sum(dim=(-1, -2))

        # Max value constraint
        if "max_value" in constraints:
            above_max = torch.clamp(predictions - constraints["max_value"], min=0)
            reward = reward - above_max.sum(dim=(-1, -2))

        # Integer constraint
        if constraints.get("integer", False):
            int_penalty = (predictions - predictions.round()).abs().sum(dim=(-1, -2))
            reward = reward - 0.1 * int_penalty

        return reward

    # ==================== Temporal Pattern Rewards ====================

    @staticmethod
    def r_trend(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Trend consistency reward.

        Rewards correct trend direction and magnitude.
        """
        # Compute trends (end - start)
        pred_trend = predictions[:, :, -1] - predictions[:, :, 0]
        target_trend = targets[:, :, -1] - targets[:, :, 0]

        # Direction match (sign agreement)
        direction_match = (torch.sign(pred_trend) == torch.sign(target_trend)).float()
        direction_score = direction_match.mean(dim=-1)  # (B,)

        # Magnitude similarity
        magnitude_diff = (pred_trend - target_trend).abs().mean(dim=-1)
        magnitude_score = -magnitude_diff

        return 0.6 * direction_score + 0.4 * magnitude_score

    @staticmethod
    def r_seasonality(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        period: int = 24,
    ) -> torch.Tensor:
        """
        Seasonality preservation reward.

        Measures if predictions maintain periodic patterns.
        """
        T = predictions.shape[-1]
        if T < period:
            return torch.zeros(predictions.shape[0], device=predictions.device)

        # Extract first period
        pred_pattern = predictions[:, :, :period]
        target_pattern = targets[:, :, :period]

        # Cosine similarity of patterns
        pred_flat = pred_pattern.flatten(1)
        target_flat = target_pattern.flatten(1)

        pred_norm = F.normalize(pred_flat, dim=-1)
        target_norm = F.normalize(target_flat, dim=-1)

        similarity = (pred_norm * target_norm).sum(dim=-1)

        return similarity

    @staticmethod
    def r_smoothness(
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Smoothness consistency reward.

        Penalizes unrealistic volatility differences.
        """
        # First-order differences
        pred_diff = predictions[:, :, 1:] - predictions[:, :, :-1]
        target_diff = targets[:, :, 1:] - targets[:, :, :-1]

        # Variance of differences
        pred_var = pred_diff.var(dim=-1).mean(dim=-1)
        target_var = target_diff.var(dim=-1).mean(dim=-1)

        # Penalize variance ratio deviation from 1
        var_ratio = pred_var / (target_var + 1e-8)
        smoothness_penalty = -(var_ratio - 1).abs()

        return smoothness_penalty

    @staticmethod
    def r_autocorrelation(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        lag: int = 1,
    ) -> torch.Tensor:
        """
        Autocorrelation consistency reward.

        Ensures predictions maintain temporal dependencies.
        """
        def compute_autocorr(x: torch.Tensor, lag: int) -> torch.Tensor:
            x_mean = x.mean(dim=-1, keepdim=True)
            x_centered = x - x_mean
            autocorr = (x_centered[:, :, lag:] * x_centered[:, :, :-lag]).mean(dim=-1)
            var = x_centered.var(dim=-1) + 1e-8
            return autocorr / var

        pred_autocorr = compute_autocorr(predictions, lag)
        target_autocorr = compute_autocorr(targets, lag)

        autocorr_diff = (pred_autocorr - target_autocorr).abs().mean(dim=-1)

        return -autocorr_diff

    # ==================== Multi-Channel Rewards ====================

    @staticmethod
    def r_correlation(
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Channel correlation preservation reward.

        Ensures inter-channel relationships are maintained.
        """
        B, C, T = predictions.shape
        if C < 2:
            return torch.zeros(B, device=predictions.device)

        rewards = []
        for b in range(B):
            # Compute correlation matrices
            pred_corr = torch.corrcoef(predictions[b])
            target_corr = torch.corrcoef(targets[b])

            # Frobenius norm of difference
            corr_diff = torch.norm(pred_corr - target_corr, p='fro')
            rewards.append(-corr_diff / C)

        return torch.stack(rewards)

    @staticmethod
    def r_cross_channel(
        predictions: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """
        Cross-channel consistency reward.

        Ensures relative channel ordering is preserved.
        """
        # Mean values per channel
        ctx_means = context.mean(dim=-1)  # (B, C)
        pred_means = predictions.mean(dim=-1)  # (B, C)

        # Rank consistency
        ctx_ranks = ctx_means.argsort(dim=-1)
        pred_ranks = pred_means.argsort(dim=-1)

        rank_match = (ctx_ranks == pred_ranks).float().mean(dim=-1)

        return rank_match

    # ==================== Window Consistency Rewards ====================

    @staticmethod
    def r_window(
        predictions: torch.Tensor,
        context: torch.Tensor,
        window_size: int = 24,
    ) -> torch.Tensor:
        """
        Window-level consistency reward.

        Ensures predictions are consistent with historical windows.
        """
        T = predictions.shape[-1]
        if T < window_size:
            return torch.zeros(predictions.shape[0], device=predictions.device)

        # Window means from context
        ctx_windows = context.unfold(-1, window_size, window_size)
        ctx_means = ctx_windows.mean(dim=-1).mean(dim=-1)  # (B,)

        # Window means from predictions
        pred_windows = predictions.unfold(-1, window_size, window_size)
        pred_means = pred_windows.mean(dim=-1).mean(dim=-1)  # (B,)

        consistency = -(pred_means - ctx_means).abs()

        return consistency

    # ==================== Uncertainty Rewards ====================

    @staticmethod
    def r_calibration(
        predictions: torch.Tensor,
        pred_std: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Uncertainty calibration reward.

        Rewards well-calibrated confidence intervals.
        """
        errors = (predictions - targets).abs()

        # 68% should be within 1 std
        within_1std = (errors <= pred_std).float().mean(dim=(-1, -2))
        cal_1std = -(within_1std - 0.68).abs()

        # 95% should be within 2 std
        within_2std = (errors <= 2 * pred_std).float().mean(dim=(-1, -2))
        cal_2std = -(within_2std - 0.95).abs()

        return 0.5 * cal_1std + 0.5 * cal_2std


@dataclass
class RewardConfig:
    """Configuration for reward weights."""

    # Default weights
    weights: Dict[str, float] = field(default_factory=lambda: {
        "r_mse": 1.0,
        "r_mae": 0.3,
        "r_domain": 0.4,
        "r_trend": 0.3,
        "r_seasonality": 0.2,
        "r_smoothness": 0.15,
        "r_autocorrelation": 0.1,
        "r_correlation": 0.2,
        "r_cross_channel": 0.1,
        "r_window": 0.15,
    })

    # Domain-specific weight adjustments
    domain_adjustments: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        "energy": {
            "r_seasonality": 0.4,
            "r_domain": 0.5,
        },
        "traffic": {
            "r_trend": 0.4,
            "r_seasonality": 0.35,
        },
        "medical": {
            "r_smoothness": 0.05,
            "r_correlation": 0.4,
            "r_autocorrelation": 0.3,
        },
        "finance": {
            "r_trend": 0.5,
            "r_smoothness": 0.05,
        },
        "weather": {
            "r_seasonality": 0.4,
            "r_correlation": 0.3,
        },
        "retail": {
            "r_domain": 0.5,
            "r_seasonality": 0.3,
            "r_trend": 0.3,
        },
    })

    # Domain constraints
    domain_constraints: Dict[str, Dict] = field(default_factory=lambda: {
        "energy": {"non_negative": True},
        "traffic": {"non_negative": True, "integer": True},
        "retail": {"non_negative": True},
        "weather": {"min_value": -50, "max_value": 60},
    })

    def get_weights(self, domain: Optional[str] = None) -> Dict[str, float]:
        """Get reward weights for a domain."""
        weights = self.weights.copy()
        if domain and domain in self.domain_adjustments:
            weights.update(self.domain_adjustments[domain])
        return weights

    def get_constraints(self, domain: Optional[str] = None) -> Dict:
        """Get domain constraints."""
        if domain and domain in self.domain_constraints:
            return self.domain_constraints[domain]
        return {}
