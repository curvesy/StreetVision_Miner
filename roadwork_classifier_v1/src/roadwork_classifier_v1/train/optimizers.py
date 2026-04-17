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


def split_stage2_llrd_param_groups(
    model: nn.Module,
    *,
    lr: float,
    llrd_decay: float,
    weight_decay: float,
) -> list[dict]:
    from roadwork_classifier_v1.models.cradio.backbone import encoder_layers

    layers = encoder_layers(model.backbone)
    layer_param_ids: dict[int, int] = {}
    for layer_idx, layer in enumerate(layers):
        for param in layer.parameters():
            layer_param_ids[id(param)] = layer_idx

    grouped: dict[tuple[str, float], list[nn.Parameter]] = {}
    max_layer = max(layer_param_ids.values(), default=-1)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in layer_param_ids:
            layer_idx = layer_param_ids[id(param)]
            depth = max_layer - layer_idx
            group_lr = lr * (llrd_decay**depth)
            key = (f"layer_{layer_idx}", group_lr)
        elif name.startswith("head.") or ".head." in name:
            key = ("head", lr)
        else:
            key = ("other", lr)
        grouped.setdefault(key, []).append(param)

    if not grouped:
        raise RuntimeError("Stage 2 optimizer grouping found zero trainable params.")

    return [
        {"params": params, "lr": group_lr, "weight_decay": weight_decay, "name": name}
        for (name, group_lr), params in sorted(grouped.items(), key=lambda item: item[0][1], reverse=True)
    ]
