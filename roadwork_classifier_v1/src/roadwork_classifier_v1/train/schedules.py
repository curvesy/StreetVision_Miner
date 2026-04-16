"""Training schedules."""

from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def build_wsd_scheduler(
    optimizer: Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.05,
    stable_ratio: float = 0.80,
    cooldown_ratio: float = 0.15,
    cooldown_shape: str = "cosine",
    min_lr_ratio: float = 0.01,
) -> LambdaLR:
    if total_steps <= 0:
        raise ValueError("total_steps must be > 0")
    warmup_steps = round(total_steps * warmup_ratio)
    stable_steps = round(total_steps * stable_ratio)
    cooldown_steps = max(total_steps - warmup_steps - stable_steps, 1)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(step / warmup_steps, 1e-8)
        if step < warmup_steps + stable_steps:
            return 1.0
        progress = min((step - warmup_steps - stable_steps) / cooldown_steps, 1.0)
        return max(min_lr_ratio, _cooldown(progress, cooldown_shape))

    return LambdaLR(optimizer, lr_lambda)


def _cooldown(progress: float, shape: str) -> float:
    if shape == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    if shape == "linear":
        return 1.0 - progress
    if shape == "sqrt":
        return 1.0 - math.sqrt(progress)
    if shape == "exponential":
        return math.exp(-5.0 * progress)
    raise ValueError(f"Unknown WSD cooldown shape: {shape}")

