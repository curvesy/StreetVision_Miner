"""Selective TTA runtime and validation helpers."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext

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
    device = _model_device(model)
    batch = torch.stack(views).to(device, non_blocking=True)

    with torch.inference_mode():
        autocast_ctx = _autocast_context(device)
        with autocast_ctx:
            logits_batch = model(pixel_values=batch).logits.float()

    base = logits_batch[:1]
    base_prob = torch.softmax(base, dim=-1)[:, 1]
    if not config.tta.enabled or not bool(should_run_tta(base_prob, config.tta.confidence_skip).item()):
        return base

    if logits_batch.shape[0] == 1:
        return base

    if config.tta.aggregate != "stable_mean_logits":
        return logits_batch.mean(dim=0, keepdim=True)

    probs = torch.softmax(logits_batch, dim=-1)[:, 1]
    preds = (probs >= 0.5).to(torch.int64)
    keep = preds == preds[0]
    return logits_batch[keep].mean(dim=0, keepdim=True)


def _model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _autocast_context(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
