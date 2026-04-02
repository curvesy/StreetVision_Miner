"""
Loss functions for roadwork classification.

Provides:
    - PolyLoss: 2026 standard for ViT binary — handles both hard & soft labels natively
    - FocalLoss: Down-weights easy examples, focuses on hard negatives
    - AsymmetricLossSingleLabel (ASL): Different gamma for pos/neg (hard labels only)
    - Standard CrossEntropy
    - Weighted CrossEntropy for class imbalance

All losses support gradient accumulation via make_compute_loss_func().
CutMix/MixUp soft labels are routed through soft CE automatically for
losses that don't handle them natively (ASL, weighted_ce).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from ..config.base import TrainConfig


class PolyLoss(nn.Module):
    """PolyLoss (ICLR 2022, Google Brain) — 2026 standard for ViT fine-tuning.

    Adds a polynomial correction term to CE that focuses on hard examples,
    similar to focal loss but smoother and more stable across class balances.
    Natively handles both hard int [B] and soft float [B, C] labels — no
    CutMix routing needed.

    Reference:
        Leng et al. "PolyLoss: A Polynomial Expansion Perspective of
        Classification Loss Functions" ICLR 2022
        EffiViT (Feb 2026): PolyLoss > ASL on ViT binary classification.
    """

    def __init__(self, epsilon: float = 2.0, label_smoothing: float = 0.01):
        super().__init__()
        self.epsilon = epsilon
        self.ls = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        reduction: str = "mean",
    ) -> torch.Tensor:
        logits = logits.float()

        if labels.dtype == torch.float32 and labels.dim() == 2:
            # Soft labels from CutMix/MixUp [B, C]
            log_p = F.log_softmax(logits, dim=-1)
            ce = -(labels * log_p).sum(dim=-1)
            pt = (labels * log_p.exp()).sum(dim=-1)
        else:
            # Hard integer labels [B]
            ce = F.cross_entropy(
                logits,
                labels.long(),
                label_smoothing=self.ls,
                reduction="none",
            )
            pt = torch.exp(-ce)

        loss = ce + self.epsilon * (1.0 - pt)

        if reduction == "sum":
            return loss.sum()
        elif reduction == "mean":
            return loss.mean()
        return loss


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
            smooth.scatter_(1, labels.unsqueeze(1), 1.0 - self.label_smoothing + self.label_smoothing / num_classes)
            return self._soft_focal(logits, smooth, reduction)

        # Standard cross-entropy
        ce = F.cross_entropy(logits, labels, reduction="none")

        # Focal weighting: per-class alpha (RetinaNet convention)
        # alpha_t = alpha for positive class, (1 - alpha) for negative class
        pt = torch.exp(-ce)
        alpha_t = torch.where(labels == 1, self.alpha, 1.0 - self.alpha)
        focal_weight = alpha_t * (1 - pt) ** self.gamma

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

        # Per-class alpha weighted by soft label mixture
        # soft_labels[:, 1] = positive class weight in the mix
        alpha_t = self.alpha * soft_labels[:, 1] + (1.0 - self.alpha) * soft_labels[:, 0]
        probs = torch.exp(-ce)
        focal_weight = alpha_t * (1 - probs) ** self.gamma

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

    def forward(self, logits: torch.Tensor, labels: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        return F.cross_entropy(
            logits,
            labels,
            weight=self.weights,
            label_smoothing=self.label_smoothing,
            reduction=reduction,
        )


def build_loss(config: TrainConfig) -> nn.Module:
    """Build loss function from config.

    Args:
        config: Training configuration

    Returns:
        Loss module
    """
    if config.loss_type == "poly":
        return PolyLoss(
            epsilon=getattr(config, "poly_epsilon", 2.0),
            label_smoothing=config.label_smoothing,
        )

    elif config.loss_type == "focal":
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
            gamma_pos=getattr(config, "asl_gamma_pos", 0.0),
            gamma_neg=getattr(config, "asl_gamma_neg", 2.0),
            eps=getattr(config, "label_smoothing", 0.05),
        )

    elif config.loss_type == "ce":
        return nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)

    elif config.loss_type == "weighted_ce":
        # Dynamic weights based on dataset composition
        # With ZOD negatives: ~61/39 split. Without: ~80/20.
        pos_ratio = 0.61 if getattr(config, "use_zod", False) else 0.80
        neg_ratio = 1.0 - pos_ratio
        weights = torch.tensor([1.0 / pos_ratio, 1.0 / neg_ratio])
        weights = weights / weights.sum()
        return _WeightedCE(weights, config.label_smoothing)

    else:
        raise ValueError(f"Unknown loss_type: {config.loss_type}")


def _soft_cross_entropy(logits: torch.Tensor, soft_labels: torch.Tensor) -> torch.Tensor:
    """SoftTargetCrossEntropy — same formula as timm's implementation.

    Used to handle CutMix/MixUp soft labels for losses that only accept
    hard labels (ASL, weighted_ce).
    """
    return -(soft_labels * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)


def make_compute_loss_func(loss_fn: nn.Module):
    """Create compute_loss_func for HF Trainer v5.

    Handles both hard labels [B] int and soft labels [B, C] float from
    CutMix/MixUp. PolyLoss and FocalLoss handle soft labels natively;
    ASL and weighted_ce get routed through soft CE automatically.

    Uses per-sample sum / num_items_in_batch for correct gradient
    accumulation (HF Trainer v5 spec).
    """
    # PolyLoss and FocalLoss handle soft labels natively in forward()
    handles_soft = isinstance(loss_fn, (PolyLoss, FocalLoss))

    def compute_loss_func(
        outputs,
        labels: torch.Tensor,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor:
        logits = outputs.logits
        is_soft = labels.dtype == torch.float32 and labels.dim() == 2

        if is_soft and not handles_soft:
            # ASL / weighted_ce can't handle soft labels — use soft CE
            per_sample = _soft_cross_entropy(logits, labels)
            loss = per_sample.sum() if num_items_in_batch is not None else per_sample.mean()
        elif num_items_in_batch is not None:
            try:
                loss = loss_fn(logits, labels, reduction="sum")
            except TypeError:
                loss = loss_fn(logits, labels)
                if loss.dim() > 0:
                    loss = loss.sum()
        else:
            loss = loss_fn(logits, labels)

        if num_items_in_batch is not None:
            n = torch.as_tensor(num_items_in_batch, dtype=loss.dtype, device=loss.device)
            loss = loss / n

        return loss

    return compute_loss_func
