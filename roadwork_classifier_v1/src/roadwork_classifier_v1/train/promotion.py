"""Candidate promotion policy."""

from __future__ import annotations

import shutil
from pathlib import Path


def score_payload(metrics: dict[str, float]) -> tuple[float, float]:
    return (
        float(metrics.get("natix_reward", float("-inf"))),
        float(metrics.get("mcc", float("-inf"))),
    )


def choose_winner(raw_metrics: dict[str, float], ema_metrics: dict[str, float] | None = None) -> str:
    if ema_metrics is None:
        return "raw"
    return "ema" if score_payload(ema_metrics) >= score_payload(raw_metrics) else "raw"


def promote_directory(source: Path, destination: Path) -> Path:
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
    return destination
