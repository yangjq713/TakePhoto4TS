"""
GRPO (Group Relative Policy Optimization) Trainer

Implements reinforcement learning for time series prediction
using relative rewards within sample groups.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import logging

from ..models import VisionMattersForPrediction
from .rewards import ExtendedRewardFunctions, RewardConfig

logger = logging.getLogger(__name__)


class GRPOTrainer:
    """
    Group Relative Policy Optimization trainer.

    Key features:
    - Generates multiple prediction samples per input
    - Computes comprehensive rewards
    - Uses relative (group-normalized) advantages
    - KL divergence regularization against reference model
    """

    def __init__(
        self,
        model: VisionMattersForPrediction,
        ref_model: Optional[VisionMattersForPrediction] = None,
        reward_config: Optional[RewardConfig] = None,
        domain: Optional[str] = None,
        num_samples: int = 4,
        temperature: float = 1.0,
        kl_coef: float = 0.1,
        learning_rate: float = 1e-5,
        device: str = "cuda",
    ):
        """
        Args:
            model: Model to train
            ref_model: Reference model for KL regularization (frozen)
            reward_config: Reward function configuration
            domain: Domain for domain-specific rewards
            num_samples: Number of samples per input for GRPO
            temperature: Sampling temperature
            kl_coef: KL divergence coefficient
            learning_rate: Learning rate for policy updates
            device: Device to use
        """
        self.model = model
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

        # Reference model (frozen copy)
        if ref_model is not None:
            self.ref_model = ref_model.to(self.device)
        else:
            self.ref_model = self._create_ref_model()

        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

        # Reward configuration
        self.reward_config = reward_config or RewardConfig()
        self.domain = domain
        self.reward_weights = self.reward_config.get_weights(domain)
        self.domain_constraints = self.reward_config.get_constraints(domain)

        # GRPO parameters
        self.num_samples = num_samples
        self.temperature = temperature
        self.kl_coef = kl_coef

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
        )

    def _create_ref_model(self) -> VisionMattersForPrediction:
        """Create a frozen copy of the model as reference."""
        import copy
        ref_model = copy.deepcopy(self.model)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False
        return ref_model

    def compute_rewards(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        context: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute all reward components.

        Args:
            predictions: (B, C, T_pred) predictions
            targets: (B, C, T_pred) ground truth
            context: (B, C, T_ctx) historical context

        Returns:
            total_reward: (B,) weighted sum of rewards
            reward_components: Dict of individual rewards
        """
        rewards = {}

        # Accuracy rewards
        rewards["r_mse"] = ExtendedRewardFunctions.r_mse(predictions, targets)
        rewards["r_mae"] = ExtendedRewardFunctions.r_mae(predictions, targets)

        # Domain constraints
        if self.domain_constraints:
            rewards["r_domain"] = ExtendedRewardFunctions.r_domain(
                predictions, self.domain_constraints
            )
        else:
            rewards["r_domain"] = torch.zeros_like(rewards["r_mse"])

        # Temporal patterns
        rewards["r_trend"] = ExtendedRewardFunctions.r_trend(
            predictions, targets, context
        )
        rewards["r_seasonality"] = ExtendedRewardFunctions.r_seasonality(
            predictions, targets, period=24
        )
        rewards["r_smoothness"] = ExtendedRewardFunctions.r_smoothness(
            predictions, targets
        )
        rewards["r_autocorrelation"] = ExtendedRewardFunctions.r_autocorrelation(
            predictions, targets, lag=1
        )

        # Multi-channel
        rewards["r_correlation"] = ExtendedRewardFunctions.r_correlation(
            predictions, targets
        )
        rewards["r_cross_channel"] = ExtendedRewardFunctions.r_cross_channel(
            predictions, context
        )

        # Window consistency
        rewards["r_window"] = ExtendedRewardFunctions.r_window(
            predictions, context, window_size=24
        )

        # Compute weighted total
        total_reward = torch.zeros_like(rewards["r_mse"])
        for name, reward in rewards.items():
            weight = self.reward_weights.get(name, 0.0)
            total_reward = total_reward + weight * reward

        return total_reward, rewards

    def generate_samples(
        self,
        context: torch.Tensor,
        domain_id: int = 0,
    ) -> torch.Tensor:
        """
        Generate multiple prediction samples.

        Uses dropout and noise for diversity.

        Args:
            context: (B, C, T) input context

        Returns:
            samples: (B, num_samples, C, T_pred) predictions
        """
        B = context.shape[0]
        samples = []

        self.model.train()  # Enable dropout

        for _ in range(self.num_samples):
            # Add small noise to input for diversity
            noise = torch.randn_like(context) * 0.01 * self.temperature
            noisy_context = context + noise

            # Generate prediction
            with torch.no_grad():
                output = self.model(noisy_context, domain_id=domain_id)
            samples.append(output["predictions"])

        return torch.stack(samples, dim=1)  # (B, num_samples, C, T_pred)

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Single GRPO training step.

        1. Generate multiple samples
        2. Compute rewards for each sample
        3. Compute relative advantages (group normalization)
        4. Update policy using advantages
        5. Add KL regularization

        Args:
            batch: Dict with "context", "target", etc.

        Returns:
            Dict of training metrics
        """
        context = batch["context"].to(self.device)
        targets = batch["target"].to(self.device)
        domain_id = batch.get("domain_id", 0)

        B, C, T = context.shape

        # 1. Generate samples
        samples = self.generate_samples(context, domain_id)  # (B, num_samples, C, T_pred)

        # 2. Compute rewards for each sample
        all_rewards = []
        reward_details = {k: [] for k in self.reward_weights.keys()}

        for i in range(self.num_samples):
            total_reward, components = self.compute_rewards(
                samples[:, i], targets, context
            )
            all_rewards.append(total_reward)

            for k, v in components.items():
                if k in reward_details:
                    reward_details[k].append(v)

        rewards = torch.stack(all_rewards, dim=1)  # (B, num_samples)

        # 3. Compute relative advantages (group normalization)
        rewards_mean = rewards.mean(dim=1, keepdim=True)
        rewards_std = rewards.std(dim=1, keepdim=True) + 1e-8
        advantages = (rewards - rewards_mean) / rewards_std  # (B, num_samples)

        # 4. Policy gradient loss
        # Select best sample as target
        best_idx = rewards.argmax(dim=1)  # (B,)
        best_samples = samples[torch.arange(B), best_idx]  # (B, C, T_pred)

        # Forward pass with gradients
        self.model.train()
        output = self.model(context, domain_id=domain_id)
        predictions = output["predictions"]

        # MSE loss towards best sample (weighted by advantage)
        best_advantages = advantages[torch.arange(B), best_idx]  # (B,)
        pg_loss = F.mse_loss(predictions, best_samples.detach(), reduction='none')
        pg_loss = (pg_loss.mean(dim=(-1, -2)) * best_advantages.detach().abs()).mean()

        # 5. KL regularization
        with torch.no_grad():
            ref_output = self.ref_model(context, domain_id=domain_id)
            ref_predictions = ref_output["predictions"]

        kl_loss = F.mse_loss(predictions, ref_predictions)

        # Total loss
        total_loss = pg_loss + self.kl_coef * kl_loss

        # Backward and update
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        # Metrics
        metrics = {
            "loss": total_loss.item(),
            "pg_loss": pg_loss.item(),
            "kl_loss": kl_loss.item(),
            "mean_reward": rewards.mean().item(),
            "reward_std": rewards.std().item(),
            "best_reward": rewards.max(dim=1)[0].mean().item(),
        }

        # Add individual reward components
        for k, v_list in reward_details.items():
            if v_list:
                metrics[f"reward/{k}"] = torch.stack(v_list).mean().item()

        return metrics

    def train(
        self,
        dataloader,
        num_epochs: int = 1,
        log_every: int = 100,
    ) -> Dict[str, float]:
        """
        Full training loop.

        Args:
            dataloader: Training data loader
            num_epochs: Number of epochs
            log_every: Logging frequency

        Returns:
            Final metrics
        """
        logger.info("Starting GRPO training...")
        logger.info(f"  Num samples: {self.num_samples}")
        logger.info(f"  KL coefficient: {self.kl_coef}")
        logger.info(f"  Domain: {self.domain}")

        global_step = 0
        total_metrics = {}

        for epoch in range(num_epochs):
            epoch_metrics = {}

            for batch in dataloader:
                metrics = self.train_step(batch)
                global_step += 1

                # Accumulate metrics
                for k, v in metrics.items():
                    if k not in epoch_metrics:
                        epoch_metrics[k] = []
                    epoch_metrics[k].append(v)

                # Log
                if global_step % log_every == 0:
                    avg_metrics = {k: sum(v) / len(v) for k, v in epoch_metrics.items()}
                    logger.info(
                        f"Step {global_step} | "
                        f"Loss: {avg_metrics['loss']:.4f} | "
                        f"Reward: {avg_metrics['mean_reward']:.4f}"
                    )

            # Epoch summary
            avg_metrics = {k: sum(v) / len(v) for k, v in epoch_metrics.items()}
            logger.info(f"Epoch {epoch} complete: {avg_metrics}")
            total_metrics = avg_metrics

        return total_metrics

    def update_reference_model(self):
        """Update reference model to current model state."""
        self.ref_model.load_state_dict(self.model.state_dict())
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False
        logger.info("Reference model updated")
