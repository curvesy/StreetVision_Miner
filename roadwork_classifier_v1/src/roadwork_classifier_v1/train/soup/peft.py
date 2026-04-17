"""PEFT soup helpers."""

from __future__ import annotations

from pathlib import Path
import shutil

import torch
from safetensors.torch import load_file, save_file

from roadwork_classifier_v1.models.peft.checkpoint import is_valid_peft_checkpoint


def uniform_state_dict_soup(state_dicts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if len(state_dicts) < 2:
        raise ValueError("Need at least two state dicts for soup")
    keys = state_dicts[0].keys()
    return {key: torch.stack([sd[key].float() for sd in state_dicts]).mean(dim=0) for key in keys}


def load_torch_state(path: Path) -> dict[str, torch.Tensor]:
    state = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(state, dict):
        raise TypeError(f"Expected dict state at {path}")
    return state


def uniform_pt_soup(checkpoints: list[Path], output_path: Path) -> Path:
    soup = uniform_state_dict_soup([load_torch_state(path) for path in checkpoints])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(soup, output_path)
    return output_path


def uniform_peft_adapter_soup(adapter_dirs: list[Path], output_dir: Path) -> Path:
    """Average PEFT adapter weights and write a valid adapter directory.

    Inputs must be directories containing `adapter_config.json` plus either
    `adapter_model.safetensors` or `adapter_model.bin`. Safetensors output is
    always preferred because it is the modern PEFT default.
    """
    if len(adapter_dirs) < 2:
        raise ValueError("Need at least two adapter directories for PEFT soup")
    for adapter_dir in adapter_dirs:
        if not is_valid_peft_checkpoint(adapter_dir):
            raise FileNotFoundError(f"Invalid PEFT adapter checkpoint: {adapter_dir}")

    states = [_load_adapter_state(adapter_dir) for adapter_dir in adapter_dirs]
    soup = uniform_state_dict_soup(states)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(adapter_dirs[0] / "adapter_config.json", output_dir / "adapter_config.json")
    save_file(soup, output_dir / "adapter_model.safetensors")
    return output_dir


def uniform_artifact_soup(artifact_dirs: list[Path], output_dir: Path) -> Path:
    """Average complete v1 PEFT artifacts and preserve the classification head."""
    adapter_dirs = [path / "backbone_adapter" for path in artifact_dirs]
    uniform_peft_adapter_soup(adapter_dirs, output_dir / "backbone_adapter")
    head_states = [load_torch_state(path / "classification_head.pt")["head"] for path in artifact_dirs]
    torch.save({"head": uniform_state_dict_soup(head_states)}, output_dir / "classification_head.pt")
    return output_dir


def load_peft_artifact_state(path: Path) -> dict[str, dict[str, torch.Tensor]]:
    adapter_dir = path / "backbone_adapter"
    if not is_valid_peft_checkpoint(adapter_dir):
        raise FileNotFoundError(f"Invalid PEFT adapter checkpoint: {adapter_dir}")
    head_path = path / "classification_head.pt"
    if not head_path.exists():
        raise FileNotFoundError(f"Missing classification head state: {head_path}")
    return {
        "adapter": _load_adapter_state(adapter_dir),
        "head": load_torch_state(head_path)["head"],
    }


def save_peft_artifact_state(state: dict[str, dict[str, torch.Tensor]], template_artifact: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    template_adapter = template_artifact / "backbone_adapter"
    if not is_valid_peft_checkpoint(template_adapter):
        raise FileNotFoundError(f"Invalid PEFT template adapter: {template_adapter}")
    (output_dir / "backbone_adapter").mkdir(exist_ok=True)
    shutil.copy2(template_adapter / "adapter_config.json", output_dir / "backbone_adapter" / "adapter_config.json")
    save_file(state["adapter"], output_dir / "backbone_adapter" / "adapter_model.safetensors")
    torch.save({"head": state["head"]}, output_dir / "classification_head.pt")
    return output_dir


def average_peft_artifact_states(states: list[dict[str, dict[str, torch.Tensor]]]) -> dict[str, dict[str, torch.Tensor]]:
    if len(states) < 2:
        raise ValueError("Need at least two PEFT artifact states for averaging")
    return {
        "adapter": uniform_state_dict_soup([state["adapter"] for state in states]),
        "head": uniform_state_dict_soup([state["head"] for state in states]),
    }


def _load_adapter_state(adapter_dir: Path) -> dict[str, torch.Tensor]:
    safetensors_path = adapter_dir / "adapter_model.safetensors"
    if safetensors_path.exists():
        return load_file(safetensors_path, device="cpu")
    return torch.load(adapter_dir / "adapter_model.bin", weights_only=True, map_location="cpu")
