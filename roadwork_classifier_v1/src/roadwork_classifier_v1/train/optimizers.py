"""Optimizer parameter grouping."""

from __future__ import annotations

from torch import nn


def split_peft_head_param_groups(
    model: nn.Module,
    lr_lora: float,
    lr_head: float,
    weight_decay: float,
) -> list[dict]:
    lora_params = []
    head_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_" in name or "lora_magnitude_vector" in name:
            lora_params.append(param)
        elif name.startswith("head.") or ".head." in name:
            head_params.append(param)
        else:
            other_params.append(param)

    if not lora_params:
        raise RuntimeError("PEFT optimizer grouping found zero LoRA params.")

    groups = [{"params": lora_params, "lr": lr_lora, "weight_decay": weight_decay, "name": "lora"}]
    if head_params:
        groups.append({"params": head_params, "lr": lr_head, "weight_decay": weight_decay, "name": "head"})
    if other_params:
        groups.append({"params": other_params, "lr": lr_lora, "weight_decay": weight_decay, "name": "other"})
    return groups

