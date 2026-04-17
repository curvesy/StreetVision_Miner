"""Small training callbacks and audits."""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from transformers import TrainerCallback

from roadwork_classifier_v1.train.ema import EMA
from roadwork_classifier_v1.train.artifacts import write_artifact_metadata


def lora_grad_audit(model: nn.Module) -> dict[str, object]:
    missing = []
    present = 0
    for name, param in model.named_parameters():
        if "lora_" in name or "lora_magnitude_vector" in name:
            if param.grad is None:
                missing.append(name)
            else:
                present += 1
    return {"present": present, "missing": missing, "ok": not missing and present > 0}


def rank_collapse_report(model: nn.Module) -> dict[str, float]:
    """Report top-1 singular energy for LoRA B@A matrices where possible."""
    report: dict[str, float] = {}
    modules = dict(model.named_modules())
    for name, module in modules.items():
        lora_a = getattr(module, "lora_A", None)
        lora_b = getattr(module, "lora_B", None)
        if not isinstance(lora_a, torch.nn.ModuleDict) or len(lora_a) == 0:
            continue
        if not isinstance(lora_b, torch.nn.ModuleDict) or len(lora_b) == 0:
            continue
        try:
            a = next(iter(lora_a.values())).weight.detach().float()
            b = next(iter(lora_b.values())).weight.detach().float()
            s = torch.linalg.svdvals(b @ a)
            report[name] = float((s[0] / s.sum()).item()) if s.numel() and s.sum() > 0 else 0.0
        except Exception:
            continue
    return report


class EMACallback(TrainerCallback):
    """Hugging Face Trainer callback that updates EMA after optimizer steps."""

    def __init__(self, ema: EMA) -> None:
        self.ema = ema

    def on_optimizer_step(self, args, state, control, model=None, **kwargs):
        del args, state, control, kwargs
        if model is None:
            warnings.warn("EMACallback received model=None in on_optimizer_step; EMA update skipped.")
            return
        self.ema.update(model)


class EMAArtifactSnapshotCallback(TrainerCallback):
    """Persist EMA snapshots as bounded artifact candidates during later training."""

    def __init__(
        self,
        *,
        ema: EMA,
        snapshots_dir: Path,
        save_candidate: Callable,
        stage_name: str,
        max_keep: int = 8,
        start_ratio: float = 0.5,
        every_save: int = 1,
    ) -> None:
        self.ema = ema
        self.snapshots_dir = snapshots_dir
        self.save_candidate = save_candidate
        self.stage_name = stage_name
        self.max_keep = max_keep
        self.start_ratio = start_ratio
        self.every_save = every_save
        self._save_events = 0

    def on_save(self, args, state, control, model=None, **kwargs):
        del args, control, kwargs
        self._save_events += 1
        if model is None:
            warnings.warn("EMAArtifactSnapshotCallback received model=None in on_save; snapshot skipped.")
            return
        if self._save_events % self.every_save != 0:
            return
        if self.ema.num_updates <= self.ema.update_after_step:
            return
        max_steps = max(int(getattr(state, "max_steps", 0)), 1)
        if float(state.global_step) / float(max_steps) < self.start_ratio:
            return

        snapshot_dir = self.snapshots_dir / f"ema_step_{int(state.global_step):08d}"
        self.save_candidate(model, self.ema, snapshot_dir)
        write_artifact_metadata(
            snapshot_dir,
            {
                "stage": self.stage_name,
                "kind": "ema_snapshot",
                "global_step": int(state.global_step),
                "epoch": float(state.epoch or 0.0),
                "ema_updates": int(self.ema.num_updates),
            },
        )
        self._prune_old_snapshots()

    def _prune_old_snapshots(self) -> None:
        if not self.snapshots_dir.exists():
            return
        snapshots = sorted(self.snapshots_dir.glob("ema_step_*"))
        while len(snapshots) > self.max_keep:
            victim = snapshots.pop(0)
            shutil.rmtree(victim, ignore_errors=True)
