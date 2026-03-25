"""
Loss functions for roadwork classification.

Provides:
    - FocalLoss: Down-weights easy examples, focuses on hard negatives
    - AsymmetricLossSingleLabel (ASL): Different gamma for pos/neg
    - Standard CrossEntropy
    - Weighted CrossEntropy for class imbalance
    
All losses support:
    - Hard labels (int64 [B])
    - Soft labels (float32 [B, num_classes]) from CutMix/MixUp
    - Label smoothing
    - Reduction control for gradient accumulation
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from ..config.base import TrainConfig


class FocalLoss(nn.Module):
    """Focal Loss for imbalanced classification.
    
    Down-weights easy examples and focuses on hard negatives.
    Automatically detects hard vs soft labels.
    
    Args:
        alpha: Weighting factor for rare class
        gamma: Focusing parameter (higher = more focus on hard examples)
        label_smoothing: Label smoothing epsilon
        
    Reference:
        Lin et al. "Focal Loss for Dense Object Detection" ICCV 2017
    """
    
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
    
    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Compute focal loss.
        
        Args:
            logits: Model outputs [B, num_classes]
            labels: Hard labels [B] or soft labels [B, num_classes]
            reduction: "mean", "sum", or "none"
            
        Returns:
            Focal loss scalar
        """
        # Detect soft labels (from CutMix/MixUp)
        if labels.dtype == torch.float32 and labels.dim() > 1:
            return self._soft_focal(logits, labels, reduction)
        
        # Hard labels
        return self._hard_focal(logits, labels, reduction)
    
    def _hard_focal(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        reduction: str,
    ) -> torch.Tensor:
        """Focal loss for hard labels."""
        # Apply label smoothing if configured
        if self.label_smoothing > 0:
            num_classes = logits.size(-1)
            smooth = torch.full_like(logits, self.label_smoothing / num_classes)
            smooth.scatter_(
                1,
                labels.unsqueeze(1),
                1.0 - self.label_smoothing + self.label_smoothing / num_classes
            )
            return self._soft_focal(logits, smooth, reduction)
        
        # Standard cross-entropy
        ce = F.cross_entropy(logits, labels, reduction="none")
        
        # Focal weighting: (1 - pt)^gamma
        pt = torch.exp(-ce)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        
        loss = focal_weight * ce
        
        if reduction == "sum":
            return loss.sum()
        elif reduction == "mean":
            return loss.mean()
        else:  # none
            return loss
    
    def _soft_focal(
        self,
        logits: torch.Tensor,
        soft_labels: torch.Tensor,
        reduction: str,
    ) -> torch.Tensor:
        """Focal loss for soft labels (CutMix/MixUp)."""
        # Manual cross-entropy with soft labels
        log_probs = F.log_softmax(logits, dim=-1)
        ce = -(soft_labels * log_probs).sum(dim=-1)
        
        # Focal weighting
        probs = torch.exp(-ce)
        focal_weight = self.alpha * (1 - probs) ** self.gamma
        
        loss = focal_weight * ce
        
        if reduction == "sum":
            return loss.sum()
        elif reduction == "mean":
            return loss.mean()
        else:  # none
            return loss


# AsymmetricLossSingleLabel is imported from timm.loss
# Do NOT use a custom implementation - timm's version uses the correct
# softmax-based formulation for single-label classification.
#
# For multi-label classification (sigmoid), use AsymmetricLossMultiLabel.
# For single-label classification (softmax), use AsymmetricLossSingleLabel.


class _WeightedCE(nn.Module):
    """CrossEntropyLoss with weights that auto-move to the correct device."""

    def __init__(self, weights: torch.Tensor, label_smoothing: float = 0.0):
        super().__init__()
        self.register_buffer("weights", weights)
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits, labels,
            weight=self.weights,
            label_smoothing=self.label_smoothing,
        )


def build_loss(config: TrainConfig) -> nn.Module:
    """Build loss function from config.
    
    Args:
        config: Training configuration
        
    Returns:
        Loss module
    """
    if config.loss_type == "focal":
        return FocalLoss(
            alpha=config.focal_alpha,
            gamma=config.focal_gamma,
            label_smoothing=config.label_smoothing,
        )
    
    elif config.loss_type == "asl":
        # Use timm's battle-tested implementation
        # AsymmetricLossSingleLabel uses softmax (correct for single-label)
        # AsymmetricLossMultiLabel uses sigmoid (for multi-label only)
        from timm.loss import AsymmetricLossSingleLabel
        return AsymmetricLossSingleLabel(
            gamma_pos=getattr(config, 'asl_gamma_pos', 1.0),
            gamma_neg=getattr(config, 'asl_gamma_neg', 4.0),
            eps=0.1,
        )
    
    elif config.loss_type == "ce":
        return nn.CrossEntropyLoss(
            label_smoothing=config.label_smoothing
        )
    
    elif config.loss_type == "weighted_ce":
        # Dynamic weights based on dataset composition
        # With ZOD negatives: ~61/39 split. Without: ~80/20.
        pos_ratio = 0.61 if getattr(config, 'use_zod', False) else 0.80
        neg_ratio = 1.0 - pos_ratio
        weights = torch.tensor([1.0 / pos_ratio, 1.0 / neg_ratio])
        weights = weights / weights.sum()
        return _WeightedCE(weights, config.label_smoothing)
    
    else:
        raise ValueError(f"Unknown loss_type: {config.loss_type}")


def make_compute_loss_func(loss_fn: nn.Module):
    """Create compute_loss_func for HF Trainer.
    
    This is the canonical transformers v5 pattern for correct
    gradient accumulation handling.
    
    Args:
        loss_fn: Loss function module
        
    Returns:
        compute_loss_func callable
    """
    def compute_loss_func(
        outputs,
        labels: torch.Tensor,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor:
        """Compute loss with proper gradient accumulation.
        
        Args:
            outputs: Model outputs with logits
            labels: Target labels
            num_items_in_batch: For gradient accumulation
            
        Returns:
            Loss tensor
        """
        logits = outputs.logits
        
        # Use sum reduction when num_items_in_batch is provided (grad accum)
        if num_items_in_batch is not None:
            # Check if loss_fn.forward accepts a 'reduction' parameter
            try:
                sig = inspect.signature(loss_fn.forward)
                has_reduction = 'reduction' in sig.parameters
            except (ValueError, TypeError):
                has_reduction = False

            if has_reduction:
                loss = loss_fn(logits, labels, reduction="sum")
            else:
                # Fallback: compute and sum
                loss = loss_fn(logits, labels)
                if loss.dim() > 0:
                    loss = loss.sum()
            
            # Cast to same device as loss to avoid CPU/CUDA mismatch
            n = torch.as_tensor(num_items_in_batch, dtype=loss.dtype, device=loss.device)
            loss = loss / n
        else:
            # Mean reduction for eval or no grad accum
            loss = loss_fn(logits, labels)
        
        return loss
    
    return compute_loss_func
