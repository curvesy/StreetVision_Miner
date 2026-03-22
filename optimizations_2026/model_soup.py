"""Model Soup utilities for 2026 training stack.

Weight averaging of multiple fine-tuned checkpoints to improve accuracy
without increasing inference cost.

Paper: Wortsman et al., "Model Soups: Averaging Weights of Multiple Fine-Tuned
Models Improves Accuracy Without Increasing Inference Time" (ICML 2022)

2026 Developments:
- MonoSoup (2025): Single checkpoint editing with layer-wise coefficients.[web:54][web:133]
- Greedy/Uniform/Pruned soups: Selection strategies for optimal mixing.[web:58][web:136][web:138]
- EMA Model Soups: Combining checkpoint averaging with EMA smoothing.[web:137]
- Souper-Model: LLM performance with simple arithmetic averaging.[web:134]

Design goals for Natix_miner:
- Generic utility for classifier weight averaging (DINOv3/SigLIP2/CRADIOv4).
- Support uniform and greedy soup strategies.
- BatchNorm recalibration helper (required for stable averaging).
- Compatible with existing 2026 optimizers (EMA, SWA, Lookahead).
- Trainer-agnostic: no assumptions about model class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple, Union

import torch
from torch import nn


@dataclass
class ModelSoupConfig:
    """Configuration for model soup averaging.

    Attributes:
        strategy: Averaging strategy - 'uniform' or 'greedy'.
        greedy_val_fn: Optional validation function for greedy strategy.
                      Takes (model) -> float score. Higher is better.
        batch_size: Batch size for BN recalibration.
        recalibrate_bn: Whether to recalibrate BatchNorm after averaging.
    """

    strategy: str = "uniform"  # 'uniform' or 'greedy'
    batch_size: int = 32
    recalibrate_bn: bool = True

    def __post_init__(self):
        assert self.strategy in {"uniform", "greedy"}, f"Invalid strategy: {self.strategy}"


class ModelSoup:
    """Model soup helper for weight averaging of multiple checkpoints.

    Usage (Uniform Soup):

        soup = ModelSoup(ModelSoupConfig(strategy='uniform'))

        # Load checkpoints
        checkpoints = [
            torch.load('checkpoint1.pth', map_location='cpu'),
            torch.load('checkpoint2.pth', map_location='cpu'),
        ]

        # Create average
        soup.average_weights(model, checkpoints)

        # Optional: recalibrate BatchNorm
        soup.recalibrate_bn(model, train_loader)

    Usage (Greedy Soup):

        def validate(model):
            # Return validation metric (higher is better)
            return evaluate(model, val_loader)

        cfg = ModelSoupConfig(strategy='greedy')
        soup = ModelSoup(cfg)

        # Checkpoints sorted by individual validation performance
        sorted_checkpoints = sorted(checkpoints, key=..., reverse=True)

        soup.greedy_soup(model, sorted_checkpoints, validate)

    Notes:
        - All checkpoints must be from the same architecture.
        - For models with BatchNorm, recalibration is highly recommended.
        - Compatible with torch.compile: average before compile.
    """

    def __init__(self, cfg: Optional[ModelSoupConfig] = None):
        self.cfg = cfg or ModelSoupConfig()
        self._backup_state: Optional[Dict[str, torch.Tensor]] = None

    def average_weights(
        self,
        model: nn.Module,
        checkpoints: List[Dict[str, Any]],
    ) -> None:
        """Average model weights from multiple checkpoints (uniform soup).

        Args:
            model: Model to update with averaged weights.
            checkpoints: List of state_dicts (one per checkpoint).
        """
        if not checkpoints:
            raise ValueError("No checkpoints provided for averaging")

        # Get current model state
        model_state = model.state_dict()

        # Only average float tensors — integer tensors (position IDs, buffers)
        # cannot be divided and should keep the model's original values.
        float_keys = {k for k, v in model_state.items() if v.is_floating_point()}

        avg_state = {k: torch.zeros_like(v) for k, v in model_state.items()
                     if k in float_keys}

        # Sum all checkpoint weights (float keys only)
        for ckpt in checkpoints:
            state = ckpt.get("state_dict", ckpt.get("model", ckpt))
            for k in avg_state.keys():
                if k in state:
                    avg_state[k] += state[k].to(avg_state[k].device)

        # Divide by number of checkpoints
        n = len(checkpoints)
        for k in avg_state.keys():
            avg_state[k] /= n

        # Merge: averaged floats + original non-float values
        merged = {**model_state, **avg_state}

        # Load averaged weights into model
        model.load_state_dict(merged, strict=False)

    def greedy_soup(
        self,
        model: nn.Module,
        checkpoints: List[Dict[str, Any]],
        val_fn,
    ) -> List[Dict[str, Any]]:
        """Greedy soup: iteratively add checkpoints that improve validation score.

        Algorithm:
        1. Sort checkpoints by individual validation performance.
        2. Start with best checkpoint.
        3. For each subsequent checkpoint:
           - Tentatively add it to the soup.
           - If validation improves, keep it; else discard.

        Args:
            model: Model to update with greedy soup.
            checkpoints: List of state_dicts (will be sorted by val_fn).
            val_fn: Validation function: model -> float (higher is better).

        Returns:
            List of checkpoints that were included in the final soup.
        """
        if not checkpoints:
            raise ValueError("No checkpoints provided for greedy soup")

        # Sort checkpoints by individual performance
        def _eval_ckpt(ckpt):
            state = ckpt.get("state_dict", ckpt.get("model", ckpt))
            model.load_state_dict(state, strict=False)
            return val_fn(model)

        sorted_ckpts = sorted(checkpoints, key=_eval_ckpt, reverse=True)

        # Start with the best checkpoint
        best_ckpt = sorted_ckpts[0]
        state = best_ckpt.get("state_dict", best_ckpt.get("model", best_ckpt))
        model.load_state_dict(state, strict=False)

        best_score = val_fn(model)
        included = [best_ckpt]

        # Iteratively try adding other checkpoints
        for ckpt in sorted_ckpts[1:]:
            # Save current state
            current_state = {
                k: v.clone() for k, v in model.state_dict().items()
            }

            # Try adding this checkpoint
            trial_ckpts = included + [ckpt]
            self.average_weights(model, trial_ckpts)

            # Evaluate
            score = val_fn(model)

            if score > best_score:
                # Improvement! Keep this checkpoint
                best_score = score
                included.append(ckpt)
            else:
                # No improvement, revert
                model.load_state_dict(current_state, strict=False)

        return included

    @torch.no_grad()
    def recalibrate_bn(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        num_batches: int = 20,
    ) -> None:
        """Recalibrate BatchNorm statistics after weight averaging.

        This is crucial for model soup performance. Averaged weights can have
        incorrect running_mean/variance, so we pass training data through to
        update them.

        Args:
            model: Model with averaged weights.
            train_loader: DataLoader for recalibration.
            num_batches: Number of batches to use for recalibration.
        """
        if not self.cfg.recalibrate_bn:
            return

        model_was_training = model.training
        model.train()  # BN updates only in train mode

        # Reset running stats
        for m in model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.reset_running_stats()
                m.momentum = 0.1  # Standard momentum for updates

        # Forward pass to update statistics
        device = next(model.parameters()).device
        for i, batch in enumerate(train_loader):
            if i >= num_batches:
                break

            if isinstance(batch, (list, tuple)):
                x = batch[0]
            elif isinstance(batch, dict):
                x = batch.get("image", batch.get("x"))
            else:
                x = batch

            x = x.to(device)
            _ = model(x)

        if not model_was_training:
            model.eval()

    # -------------------------------------------------------------------------
    # Backup/restore for safe evaluation
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def backup_weights(self, model: nn.Module) -> None:
        """Backup current model weights before applying soup."""
        self._backup_state = {
            k: v.clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def restore_weights(self, model: nn.Module) -> None:
        """Restore original weights from backup."""
        if self._backup_state is not None:
            model.load_state_dict(self._backup_state, strict=False)
            self._backup_state = None

    # -------------------------------------------------------------------------
    # Convenience methods
    # -------------------------------------------------------------------------
    @staticmethod
    def load_checkpoint(path: Union[str, Path], map_location: str = "cpu") -> Dict[str, Any]:
        """Load a checkpoint file."""
        return torch.load(path, map_location=map_location)

    @staticmethod
    def save_checkpoint(
        model: nn.Module,
        path: Union[str, Path],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save a checkpoint with optional metadata."""
        ckpt = {
            "state_dict": model.state_dict(),
            "metadata": metadata or {},
        }
        torch.save(ckpt, path)


# -------------------------------------------------------------------------
# Advanced: Layer-wise averaging (MonoSoup-inspired)
# -------------------------------------------------------------------------
class LayerWiseSoup:
    """Layer-wise weighted averaging (MonoSoup-style, simplified).

    Instead of uniform averaging across all layers, this allows different
    mixing coefficients per layer. This can be more robust for heterogeneous
    fine-tuning runs.

    Reference: MonoSoup (2025) - uses effective rank to partition updates.[web:54][web:133]
    This simplified version uses manual layer-wise weights.
    """

    def __init__(self):
        self.layer_weights: Optional[Dict[str, float]] = None

    def set_layer_weights(self, weights: Dict[str, float]) -> None:
        """Set layer-wise mixing coefficients.

        Args:
            weights: Dict mapping layer name patterns to mixing coefficients.
                    e.g., {"backbone.": 0.7, "classifier": 0.3}
        """
        self.layer_weights = weights

    def average_with_layer_weights(
        self,
        model: nn.Module,
        checkpoints: List[Dict[str, Any]],
    ) -> None:
        """Average with layer-wise weights.

        If layer_weights is None, falls back to uniform averaging within each layer.
        """
        if not checkpoints:
            raise ValueError("No checkpoints provided")

        model_state = model.state_dict()
        avg_state = {k: torch.zeros_like(v) for k, v in model_state.items()}

        for ckpt in checkpoints:
            state = ckpt.get("state_dict", ckpt.get("model", ckpt))
            for k in avg_state.keys():
                if k in state:
                    # Determine weight for this layer
                    w = 1.0 / len(checkpoints)  # Default uniform
                    if self.layer_weights:
                        for pattern, pw in self.layer_weights.items():
                            if pattern in k:
                                w = pw / len(checkpoints)
                                break
                    avg_state[k] += w * state[k].to(avg_state[k].device)

        model.load_state_dict(avg_state, strict=False)
