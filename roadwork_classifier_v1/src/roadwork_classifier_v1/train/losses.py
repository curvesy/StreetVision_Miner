"""Loss functions for C-RADIO roadwork classification."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FocalLoss(nn.Module):
    """Binary/multiclass focal loss with hard-label and soft-label support."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, labels: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        if labels.dtype.is_floating_point and labels.ndim == 2:
            return self._soft(logits, labels, reduction)
        return self._hard(logits, labels.long(), reduction)

    def _hard(self, logits: torch.Tensor, labels: torch.Tensor, reduction: str) -> torch.Tensor:
        if self.label_smoothing > 0:
            num_classes = logits.shape[-1]
            soft = torch.full_like(logits, self.label_smoothing / num_classes)
            soft.scatter_(1, labels.unsqueeze(1), 1.0 - self.label_smoothing + self.label_smoothing / num_classes)
            return self._soft(logits, soft, reduction)

        ce = F.cross_entropy(logits.float(), labels, reduction="none")
        pt = torch.exp(-ce)
        alpha_t = torch.where(labels == 1, self.alpha, 1.0 - self.alpha)
        loss = alpha_t * (1.0 - pt).pow(self.gamma) * ce
        return _reduce(loss, reduction)

    def _soft(self, logits: torch.Tensor, labels: torch.Tensor, reduction: str) -> torch.Tensor:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        ce = -(labels * log_probs).sum(dim=-1)
        pt = torch.exp(-ce)
        if labels.shape[-1] == 2:
            alpha_t = self.alpha * labels[:, 1] + (1.0 - self.alpha) * labels[:, 0]
        else:
            alpha_t = torch.ones_like(ce)
        loss = alpha_t * (1.0 - pt).pow(self.gamma) * ce
        return _reduce(loss, reduction)


class PolyLoss(nn.Module):
    """PolyLoss branch used for controlled experiments."""

    def __init__(self, epsilon: float = 2.0, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, labels: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        logits = logits.float()
        if labels.dtype.is_floating_point and labels.ndim == 2:
            log_probs = F.log_softmax(logits, dim=-1)
            ce = -(labels * log_probs).sum(dim=-1)
            pt = (labels * log_probs.exp()).sum(dim=-1)
        else:
            ce = F.cross_entropy(logits, labels.long(), label_smoothing=self.label_smoothing, reduction="none")
            pt = torch.exp(-ce)
        return _reduce(ce + self.epsilon * (1.0 - pt), reduction)


class AsymmetricSingleLabelLoss(nn.Module):
    """ASL-style hard-negative branch for single-label classification."""

    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip

    def forward(self, logits: torch.Tensor, labels: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        labels = labels.long()
        pt = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        gamma = torch.where(labels == 1, torch.full_like(pt, self.gamma_pos), torch.full_like(pt, self.gamma_neg))
        if self.clip > 0:
            pt = torch.clamp(pt + self.clip, max=1.0)
        loss = -((1.0 - pt).pow(gamma) * torch.log(pt.clamp_min(1e-8)))
        return _reduce(loss, reduction)


def build_loss(name: str = "focal", **kwargs: object) -> nn.Module:
    if name == "focal":
        return FocalLoss(
            alpha=float(kwargs.get("alpha", 0.25)),
            gamma=float(kwargs.get("gamma", 2.0)),
            label_smoothing=float(kwargs.get("label_smoothing", 0.0)),
        )
    if name == "poly":
        return PolyLoss(
            epsilon=float(kwargs.get("epsilon", 2.0)),
            label_smoothing=float(kwargs.get("label_smoothing", 0.0)),
        )
    if name == "asl":
        return AsymmetricSingleLabelLoss(
            gamma_neg=float(kwargs.get("gamma_neg", 4.0)),
            gamma_pos=float(kwargs.get("gamma_pos", 0.0)),
            clip=float(kwargs.get("clip", 0.05)),
        )
    if name == "ce":
        return nn.CrossEntropyLoss()
    raise ValueError(f"Unknown loss: {name}")


def _reduce(loss: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"Unknown reduction: {reduction}")

