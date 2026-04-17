"""Run-level telemetry and summaries."""

from __future__ import annotations

from pathlib import Path

from roadwork_classifier_v1.runtime.memory import append_memory_snapshot
from roadwork_classifier_v1.runtime.registry import append_registry_row


def record_memory(path: Path, stage: str, label: str) -> None:
    append_memory_snapshot(path, stage, label)


def append_run_registry(
    path: Path,
    *,
    run_name: str,
    feature_mode: str,
    peft_method: str,
    metrics: dict[str, float],
    threshold: float | str,
) -> None:
    append_registry_row(
        path,
        {
            "run_name": run_name,
            "feature_mode": feature_mode,
            "peft_method": peft_method,
            "best_mcc": metrics.get("mcc", ""),
            "best_natix_reward": metrics.get("natix_reward", ""),
            "threshold": threshold,
            "status": "complete",
        },
    )
