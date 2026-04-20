"""Runtime disk and VRAM safety guards."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch


def _gb(value: float) -> float:
    return value / (1024**3)


def disk_snapshot(path: Path) -> dict[str, float | str]:
    usage = shutil.disk_usage(path)
    return {
        "path": str(path),
        "total_gb": round(_gb(usage.total), 2),
        "used_gb": round(_gb(usage.used), 2),
        "free_gb": round(_gb(usage.free), 2),
    }


def assert_min_free_disk(path: Path, required_free_gb: float) -> dict[str, float | str]:
    snapshot = disk_snapshot(path)
    if float(snapshot["free_gb"]) < required_free_gb:
        raise RuntimeError(
            f"Disk preflight failed for {path}: free={snapshot['free_gb']}GB, "
            f"required>={required_free_gb:.1f}GB. Free space before training or change run.output_root."
        )
    return snapshot


def cuda_snapshot() -> dict[str, float | bool | str]:
    snapshot: dict[str, float | bool | str] = {"cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        return snapshot
    props = torch.cuda.get_device_properties(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    snapshot.update(
        {
            "device_name": props.name,
            "total_vram_gb": round(_gb(total_bytes), 2),
            "free_vram_gb": round(_gb(free_bytes), 2),
            "allocated_vram_gb": round(_gb(torch.cuda.memory_allocated()), 2),
            "reserved_vram_gb": round(_gb(torch.cuda.memory_reserved()), 2),
            "peak_allocated_vram_gb": round(_gb(torch.cuda.max_memory_allocated()), 2),
            "peak_reserved_vram_gb": round(_gb(torch.cuda.max_memory_reserved()), 2),
        }
    )
    return snapshot


def reset_cuda_allocator_state() -> None:
    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def assert_stage_start_vram(required_free_gb: float, stage: str) -> dict[str, float | bool | str]:
    snapshot = cuda_snapshot()
    if not bool(snapshot["cuda_available"]):
        return snapshot
    free_gb = float(snapshot["free_vram_gb"])
    if free_gb < required_free_gb:
        raise RuntimeError(
            f"{stage} preflight failed: free VRAM={free_gb:.2f}GB, "
            f"required>={required_free_gb:.1f}GB. Lower batch size, increase grad_accum, "
            f"or use a larger GPU."
        )
    return snapshot
