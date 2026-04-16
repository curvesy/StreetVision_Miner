"""Selective TTA runtime and validation helpers."""

from __future__ import annotations

from collections.abc import Callable

import torch


def mean_logit_tta(model, views: list[torch.Tensor]) -> torch.Tensor:
    logits = [model(pixel_values=view).logits.float() for view in views]
    return torch.stack(logits).mean(dim=0)


def should_run_tta(prob_pos: torch.Tensor, confidence_skip: float = 0.95) -> torch.Tensor:
    confidence = torch.maximum(prob_pos, 1.0 - prob_pos)
    return confidence < confidence_skip


def validate_tta_view(
    base_score: float,
    view_score_fn: Callable[[], float],
    min_delta: float = 0.0,
) -> bool:
    """Return true only if a TTA view does not harm validation objective."""
    return view_score_fn() >= base_score + min_delta

