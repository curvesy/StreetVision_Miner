"""Linear-probe warmup stage."""

from __future__ import annotations

from pathlib import Path

import torch


def save_head_state(model, run_dir: Path) -> Path:
    path = run_dir / "lp" / "head_state.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"head": model.head.state_dict()}, path)
    return path


def load_head_state(model, path: Path) -> None:
    state = torch.load(path, weights_only=True, map_location="cpu")
    model.head.load_state_dict(state["head"])


def lp_passed(metrics: dict, min_mcc: float = 0.10, max_loss: float = 5.0) -> bool:
    return float(metrics.get("eval_mcc", metrics.get("mcc", -1.0))) >= min_mcc and float(
        metrics.get("eval_loss", metrics.get("loss", 0.0))
    ) <= max_loss
