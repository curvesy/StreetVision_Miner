"""Memory telemetry."""

from __future__ import annotations

import json
import resource
from pathlib import Path

import torch


def memory_snapshot() -> dict[str, float | bool]:
    snap: dict[str, float | bool] = {"cuda_available": torch.cuda.is_available()}
    snap["rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        snap["cuda_allocated_mb"] = torch.cuda.memory_allocated() / 1024**2
        snap["cuda_reserved_mb"] = torch.cuda.memory_reserved() / 1024**2
        snap["cuda_max_allocated_mb"] = torch.cuda.max_memory_allocated() / 1024**2
        snap["cuda_max_reserved_mb"] = torch.cuda.max_memory_reserved() / 1024**2
        snap["cuda_total_mb"] = props.total_memory / 1024**2
        snap["cuda_driver_free_mb"] = free_bytes / 1024**2
        snap["cuda_driver_total_mb"] = total_bytes / 1024**2
    return snap


def append_memory_snapshot(path: Path, stage: str, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"stage": stage, "label": label, **memory_snapshot()}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
