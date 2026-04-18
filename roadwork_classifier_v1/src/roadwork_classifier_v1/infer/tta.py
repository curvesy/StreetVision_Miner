"""Selective TTA runtime and validation helpers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from roadwork_classifier_v1.data.samples import image_to_numpy
from roadwork_classifier_v1.data.transforms import build_eval_transform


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


def build_tta_views(image, config) -> list[torch.Tensor]:
    arr = image_to_numpy(image)
    views: list[torch.Tensor] = []
    for view in config.tta.views:
        transformed = arr if view.transform == "identity" else np.ascontiguousarray(arr[:, ::-1, :])
        tensor = build_eval_transform(view.resolution, view.resolution)(image=transformed)["image"]
        views.append(tensor)
    return views


def aggregate_selective_tta(model, image, config, *, allowed_view_names: set[str] | None = None) -> torch.Tensor:
    selected_views = [
        view for view in config.tta.views if allowed_view_names is None or view.name in allowed_view_names
    ]
    if not selected_views:
        selected_views = [config.tta.views[0]]
    arr = image_to_numpy(image)
    views: list[torch.Tensor] = []
    for view in selected_views:
        transformed = arr if view.transform == "identity" else np.ascontiguousarray(arr[:, ::-1, :])
        tensor = build_eval_transform(view.resolution, view.resolution)(image=transformed)["image"]
        views.append(tensor)
    if not views:
        raise ValueError("TTA requires at least one configured view")
    base = model(pixel_values=views[0].unsqueeze(0)).logits.float()
    base_prob = torch.softmax(base, dim=-1)[:, 1]
    if not config.tta.enabled or not bool(should_run_tta(base_prob, config.tta.confidence_skip).item()):
        return base

    logits = [base]
    base_pred = int((base_prob >= 0.5).item())
    for view in views[1:]:
        current = model(pixel_values=view.unsqueeze(0)).logits.float()
        current_prob = torch.softmax(current, dim=-1)[:, 1]
        current_pred = int((current_prob >= 0.5).item())
        if config.tta.aggregate == "stable_mean_logits" and current_pred != base_pred:
            continue
        logits.append(current)
    return torch.stack(logits).mean(dim=0)
