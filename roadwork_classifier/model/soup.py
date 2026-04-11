"""
Model soup for averaging multiple checkpoints.

Model soup averages weights from multiple trained checkpoints.
Often improves accuracy without additional training.

Supports:
    - Uniform soup (full model): simple average of full state dicts
    - Greedy soup (full model): iteratively add only if validation improves
    - Uniform soup (PEFT): handles adapter weights and classifier head separately
    - Greedy soup (PEFT): PEFT-aware greedy averaging
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import torch

if TYPE_CHECKING:
    from .dinov3 import DINOv3Classifier


# Prefixes for adapter weight identification
ADAPTER_PREFIXES = ("lora_A", "lora_B", "lora_magnitude_vector", "delora_")


def load_adapter_weights(checkpoint_dir: str | Path) -> dict[str, torch.Tensor]:
    """Load adapter weights, auto-detecting safetensors vs bin format.
    
    Args:
        checkpoint_dir: Directory with backbone_adapter subfolder
        
    Returns:
        Dictionary of adapter weights
    """
    checkpoint_dir = Path(checkpoint_dir)
    adapter_dir = checkpoint_dir / "backbone_adapter"
    
    # Try safetensors first (PEFT 0.9+ default)
    st_path = adapter_dir / "adapter_model.safetensors"
    bin_path = adapter_dir / "adapter_model.bin"
    
    if st_path.exists():
        import safetensors.torch
        return safetensors.torch.load_file(str(st_path), device="cpu")
    elif bin_path.exists():
        return torch.load(str(bin_path), map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter weights found in {adapter_dir}")


def load_full_checkpoint(checkpoint_dir: str | Path) -> dict[str, torch.Tensor]:
    """Load full model checkpoint, auto-detecting format.

    Searches for (in order): model.safetensors, pytorch_model.bin, full_model.pt.
    The last format is used by _save_full_model() in train/run.py for Stage 2
    checkpoints and soup snapshots.

    Args:
        checkpoint_dir: Directory containing model weights

    Returns:
        Full model state dict
    """
    checkpoint_dir = Path(checkpoint_dir)

    # Try formats in order of preference
    for fname in ["model.safetensors", "pytorch_model.bin", "full_model.pt"]:
        path = checkpoint_dir / fname
        if path.exists():
            if fname.endswith(".safetensors"):
                import safetensors.torch
                return safetensors.torch.load_file(str(path), device="cpu")
            else:
                return torch.load(path, map_location="cpu", weights_only=True)

    raise FileNotFoundError(
        f"No model weights found in {checkpoint_dir}. "
        f"Looked for model.safetensors, pytorch_model.bin, full_model.pt"
    )


def uniform_soup_full(
    model: DINOv3Classifier,
    checkpoint_dirs: list[str | Path],
) -> None:
    """Full-model uniform soup: average ALL weights across checkpoints.

    For non-PEFT (full fine-tuning) runs where the entire model state is saved.

    Args:
        model: Model to load averaged weights into
        checkpoint_dirs: List of checkpoint directories
    """
    if len(checkpoint_dirs) < 2:
        raise ValueError(f"Need at least 2 checkpoints for soup, got {len(checkpoint_dirs)}")

    # Load and accumulate
    first_sd = load_full_checkpoint(checkpoint_dirs[0])
    soup = {k: v.clone().float() for k, v in first_sd.items()}

    for ckpt_dir in checkpoint_dirs[1:]:
        sd = load_full_checkpoint(ckpt_dir)
        for k in soup:
            if k in sd:
                soup[k] += sd[k].float()

    # Average
    n = len(checkpoint_dirs)
    for k in soup:
        soup[k] /= n

    # Load into model
    model.load_state_dict(soup, strict=False)
    print(f"Uniform full-model soup: averaged {n} checkpoints")


def greedy_soup_full(
    model: DINOv3Classifier,
    checkpoint_dirs: list[str | Path],
    val_fn,
) -> list[str | Path]:
    """Full-model greedy soup: iteratively add checkpoints if val improves.

    Args:
        model: Model to load averaged weights into
        checkpoint_dirs: List of checkpoint directories
        val_fn: Function(model) -> float (higher is better)

    Returns:
        List of checkpoint dirs included in final soup
    """
    if not checkpoint_dirs:
        return []

    best_val = -float("inf")
    included = []
    soup_weights: dict[str, torch.Tensor] | None = None

    print(f"Starting greedy full-model soup with {len(checkpoint_dirs)} checkpoints...")

    for ckpt_dir in checkpoint_dirs:
        sd = load_full_checkpoint(ckpt_dir)
        weights = {k: v.clone().float() for k, v in sd.items()}

        if soup_weights is None:
            soup_weights = weights
            model.load_state_dict(weights, strict=False)
            best_val = val_fn(model)
            included.append(ckpt_dir)
            print(f"  Initial: {Path(ckpt_dir).name} -> {best_val:.4f}")
        else:
            trial = {
                k: (soup_weights[k] * len(included) + weights[k]) / (len(included) + 1)
                for k in soup_weights
            }
            model.load_state_dict(trial, strict=False)
            score = val_fn(model)

            if score > best_val:
                best_val = score
                soup_weights = trial
                included.append(ckpt_dir)
                print(f"  Added: {Path(ckpt_dir).name} -> {score:.4f} (improved)")
            else:
                model.load_state_dict(soup_weights, strict=False)
                print(f"  Skipped: {Path(ckpt_dir).name} -> {score:.4f} (worse)")

    print(f"Greedy full-model soup: included {len(included)}/{len(checkpoint_dirs)}")
    return included


def uniform_soup_peft(
    model: DINOv3Classifier,
    checkpoint_dirs: list[str | Path],
) -> None:
    """PEFT-aware uniform soup: average adapter weights AND classifier head.
    
    Unlike uniform_soup which requires full model checkpoints, this works
    with the PEFT format: backbone_adapter/ + classifier_head.pt
    
    Args:
        model: Base model (without loaded weights)
        checkpoint_dirs: List of checkpoint directories with adapter + head
    """
    if len(checkpoint_dirs) < 2:
        raise ValueError(f"Need at least 2 checkpoints for soup, got {len(checkpoint_dirs)}")
    
    # Load first checkpoint to initialize
    first_adapter = load_adapter_weights(checkpoint_dirs[0])
    adapter_weights = {k: v.clone().float() for k, v in first_adapter.items()
                      if any(pfx in k for pfx in ADAPTER_PREFIXES)}
    
    head_path = Path(checkpoint_dirs[0]) / "classifier_head.pt"
    head_state = torch.load(head_path, weights_only=True)
    head_weights = {
        "classifier": {k: v.clone().float() for k, v in head_state["classifier"].items()}
    }
    for key in ("siglip_proj", "dinov3_proj"):
        if key in head_state:
            head_weights[key] = {k: v.clone().float() for k, v in head_state[key].items()}
    if "branch_gate" in head_state:
        head_weights["branch_gate"] = head_state["branch_gate"].clone().float()
    
    # Sum remaining checkpoints
    for ckpt_dir in checkpoint_dirs[1:]:
        raw_weights = load_adapter_weights(ckpt_dir)
        for k in adapter_weights:
            if k in raw_weights:
                adapter_weights[k] += raw_weights[k].float()
        
        head_path = Path(ckpt_dir) / "classifier_head.pt"
        head_state = torch.load(head_path, weights_only=True)
        for key, value in head_weights.items():
            if key == "branch_gate":
                if "branch_gate" in head_state:
                    head_weights["branch_gate"] += head_state["branch_gate"].float()
                continue
            if key not in head_state:
                continue
            for k in value:
                value[k] += head_state[key][k].float()
    
    # Divide by count
    n = len(checkpoint_dirs)
    for k in adapter_weights:
        adapter_weights[k] /= n
    for key, value in head_weights.items():
        if key == "branch_gate":
            head_weights["branch_gate"] /= n
            continue
        for k in value:
            value[k] /= n
    
    # Load averaged weights
    model.backbone.load_state_dict(
        {**model.backbone.state_dict(), **adapter_weights},
        strict=False
    )
    model.classifier.load_state_dict(head_weights["classifier"])
    if "siglip_proj" in head_weights and hasattr(model, "siglip_proj") and model.siglip_proj is not None:
        model.siglip_proj.load_state_dict(head_weights["siglip_proj"])
    if "dinov3_proj" in head_weights and hasattr(model, "dinov3_proj") and model.dinov3_proj is not None:
        model.dinov3_proj.load_state_dict(head_weights["dinov3_proj"])
    if "branch_gate" in head_weights and hasattr(model, "branch_gate") and model.branch_gate is not None:
        model.branch_gate.data.copy_(head_weights["branch_gate"].to(model.branch_gate.device))
    
    print(f"Uniform PEFT soup: averaged {len(checkpoint_dirs)} checkpoints")


def greedy_soup_peft(
    model: DINOv3Classifier,
    checkpoint_dirs: list[str | Path],
    val_fn: Callable[[DINOv3Classifier], float],
) -> list[str | Path]:
    """PEFT-aware greedy soup: averages adapter weights AND classifier head.
    
    Args:
        model: Base model (without loaded weights)
        checkpoint_dirs: List of checkpoint directories with adapter + head
        val_fn: Function(model) -> float (higher is better)
        
    Returns:
        List of checkpoint dirs included in final soup
    """
    if not checkpoint_dirs:
        return []
    
    best_val = -float("inf")
    included = []
    soup_adapter_weights: dict[str, torch.Tensor] | None = None
    soup_head_weights: dict[str, dict[str, torch.Tensor] | torch.Tensor] | None = None
    
    print(f"Starting greedy PEFT soup with {len(checkpoint_dirs)} checkpoints...")
    
    for ckpt_dir in checkpoint_dirs:
        # Load adapter weights
        raw_weights = load_adapter_weights(ckpt_dir)
        adapter_weights = {
            k: v.clone() for k, v in raw_weights.items()
            if any(pfx in k for pfx in ADAPTER_PREFIXES)
        }
        
        # Load classifier head
        head_path = Path(ckpt_dir) / "classifier_head.pt"
        head_state = torch.load(head_path, weights_only=True)
        head_weights: dict[str, dict[str, torch.Tensor] | torch.Tensor] = {"classifier": head_state["classifier"]}
        for key in ("siglip_proj", "dinov3_proj"):
            if key in head_state:
                head_weights[key] = head_state[key]
        if "branch_gate" in head_state:
            head_weights["branch_gate"] = head_state["branch_gate"]
        
        if soup_adapter_weights is None:
            # First checkpoint
            soup_adapter_weights = adapter_weights
            soup_head_weights = head_weights
            
            # Load into model
            model.backbone.load_state_dict(
                {**model.backbone.state_dict(), **adapter_weights},
                strict=False
            )
            model.classifier.load_state_dict(head_weights["classifier"])
            if "siglip_proj" in head_weights and hasattr(model, "siglip_proj") and model.siglip_proj is not None:
                model.siglip_proj.load_state_dict(head_weights["siglip_proj"])
            if "dinov3_proj" in head_weights and hasattr(model, "dinov3_proj") and model.dinov3_proj is not None:
                model.dinov3_proj.load_state_dict(head_weights["dinov3_proj"])
            if "branch_gate" in head_weights and hasattr(model, "branch_gate") and model.branch_gate is not None:
                model.branch_gate.data.copy_(head_weights["branch_gate"].to(model.branch_gate.device))
            
            best_val = val_fn(model)
            included.append(ckpt_dir)
            print(f"  Initial: {Path(ckpt_dir).name} -> {best_val:.4f}")
        else:
            # Try averaging with this checkpoint
            trial_adapter = {
                k: (soup_adapter_weights[k] * len(included) + adapter_weights[k]) / (len(included) + 1)
                for k in soup_adapter_weights
            }
            trial_head: dict[str, dict[str, torch.Tensor] | torch.Tensor] = {}
            for key, value in soup_head_weights.items():
                if key == "branch_gate":
                    if key in head_weights:
                        trial_head[key] = (value * len(included) + head_weights[key]) / (len(included) + 1)
                    continue
                if key in head_weights:
                    trial_head[key] = {
                        k: (value[k] * len(included) + head_weights[key][k]) / (len(included) + 1)
                        for k in value
                    }
            
            # Load trial weights
            model.backbone.load_state_dict(
                {**model.backbone.state_dict(), **trial_adapter},
                strict=False
            )
            model.classifier.load_state_dict(trial_head["classifier"])
            if "siglip_proj" in trial_head and hasattr(model, "siglip_proj") and model.siglip_proj is not None:
                model.siglip_proj.load_state_dict(trial_head["siglip_proj"])
            if "dinov3_proj" in trial_head and hasattr(model, "dinov3_proj") and model.dinov3_proj is not None:
                model.dinov3_proj.load_state_dict(trial_head["dinov3_proj"])
            if "branch_gate" in trial_head and hasattr(model, "branch_gate") and model.branch_gate is not None:
                model.branch_gate.data.copy_(trial_head["branch_gate"].to(model.branch_gate.device))
            
            score = val_fn(model)
            
            if score > best_val:
                best_val = score
                soup_adapter_weights = trial_adapter
                soup_head_weights = trial_head
                included.append(ckpt_dir)
                print(f"  Added: {Path(ckpt_dir).name} -> {score:.4f} (improved)")
            else:
                # Restore previous soup
                model.backbone.load_state_dict(
                    {**model.backbone.state_dict(), **soup_adapter_weights},
                    strict=False
                )
                model.classifier.load_state_dict(soup_head_weights["classifier"])
                if "siglip_proj" in soup_head_weights and hasattr(model, "siglip_proj") and model.siglip_proj is not None:
                    model.siglip_proj.load_state_dict(soup_head_weights["siglip_proj"])
                if "dinov3_proj" in soup_head_weights and hasattr(model, "dinov3_proj") and model.dinov3_proj is not None:
                    model.dinov3_proj.load_state_dict(soup_head_weights["dinov3_proj"])
                if "branch_gate" in soup_head_weights and hasattr(model, "branch_gate") and model.branch_gate is not None:
                    model.branch_gate.data.copy_(soup_head_weights["branch_gate"].to(model.branch_gate.device))
                print(f"  Skipped: {Path(ckpt_dir).name} -> {score:.4f} (worse)")
    
    print(f"Greedy PEFT soup: included {len(included)}/{len(checkpoint_dirs)}")
    return included
