"""Stage 1 PEFT training helpers."""

from __future__ import annotations

from pathlib import Path


def stage1_dir(run_dir: Path) -> Path:
    return run_dir / "stage1"


def latest_valid_stage1_checkpoint(run_dir: Path) -> Path | None:
    checkpoints = sorted(stage1_dir(run_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True)
    for checkpoint in checkpoints:
        if (checkpoint / "trainer_state.json").exists() and (checkpoint / "optimizer.pt").exists():
            return checkpoint
    return None
