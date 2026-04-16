"""PEFT checkpoint save/load validation."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


PEFT_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


def is_valid_peft_checkpoint(path: Path, min_weight_bytes: int = 1024) -> bool:
    if not (path / "adapter_config.json").exists():
        return False
    weights = [path / name for name in PEFT_WEIGHT_FILES if (path / name).exists()]
    if not weights:
        return False
    return any(weight.stat().st_size > min_weight_bytes for weight in weights)


def save_peft_artifact(model: nn.Module, path: Path) -> None:
    """Save PEFT backbone and trainable head state."""
    path.mkdir(parents=True, exist_ok=True)
    adapter_path = path / "backbone_adapter"
    model.backbone.save_pretrained(adapter_path)
    torch.save(_head_state(model), path / "classification_head.pt")


def load_peft_artifact(model: nn.Module, path: Path, merge: bool = False) -> nn.Module:
    from peft import PeftModel

    adapter_path = path / "backbone_adapter"
    if not is_valid_peft_checkpoint(adapter_path):
        raise FileNotFoundError(f"Invalid PEFT checkpoint: {adapter_path}")
    model.backbone = PeftModel.from_pretrained(model.backbone, adapter_path)
    head_path = path / "classification_head.pt"
    if head_path.exists():
        _load_head_state(model, torch.load(head_path, weights_only=True))
    if merge:
        model.backbone = model.backbone.merge_and_unload()
    return model


def _head_state(model: nn.Module) -> dict[str, object]:
    if not hasattr(model, "head"):
        raise AttributeError("Expected model.head for v1 checkpointing")
    return {"head": model.head.state_dict()}


def _load_head_state(model: nn.Module, state: dict[str, object]) -> None:
    if "head" in state:
        model.head.load_state_dict(state["head"])

