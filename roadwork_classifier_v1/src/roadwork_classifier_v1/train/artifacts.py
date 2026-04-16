"""Stage artifact path and save helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from roadwork_classifier_v1.models.peft.checkpoint import save_peft_artifact
from roadwork_classifier_v1.train.ema import EMA


def stage_dir(run_dir: Path, stage: str) -> Path:
    return run_dir / stage


def candidate_dir(run_dir: Path, stage: str, kind: str = "raw") -> Path:
    return stage_dir(run_dir, stage) / f"candidate_{kind}"


def promoted_dir(run_dir: Path, stage: str) -> Path:
    return run_dir / f"{stage}_best"


def save_peft_candidate(model, path: Path) -> Path:
    save_peft_artifact(model, path)
    return path


def save_ema_peft_candidate(model, ema: EMA, path: Path) -> Path:
    stored = ema.store(model)
    ema.copy_to(model)
    save_peft_artifact(model, path / "peft_adapter")
    torch.save(ema.state_dict(), path / "shadow.pt")
    ema.restore(model, stored)
    return path


def save_full_model_candidate(model, path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "full_model.pt")
    return path


def save_ema_full_model_candidate(model, ema: EMA, path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    stored = ema.store(model)
    ema.copy_to(model)
    torch.save(model.state_dict(), path / "full_model.pt")
    torch.save(ema.state_dict(), path / "shadow.pt")
    ema.restore(model, stored)
    return path


def write_artifact_metadata(path: Path, payload: dict[str, Any]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    meta = path / "artifact.json"
    meta.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return meta
