"""PEFT target resolution and safety guards."""

from __future__ import annotations

from collections.abc import Iterable

import torch.nn as nn


PREFERRED_TARGET_CANDIDATES = (
    ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"),
    ("attn.qkv", "attn.proj"),
    ("q_proj", "k_proj", "v_proj", "o_proj"),
    ("q_proj", "v_proj"),
    ("query", "value"),
    ("query", "key", "value"),
)

TEXT_MODULE_MARKERS = (".text_model.", "text_model.", ".language_model.", ".token_embedding.", ".word_embeddings.")


def linear_module_names(module: nn.Module) -> list[str]:
    return [name for name, child in module.named_modules() if isinstance(child, nn.Linear)]


def resolve_target_modules(backbone: nn.Module, target_modules: str | Iterable[str]) -> list[str] | str:
    """Resolve LoRA target modules without broad text-side leakage.

    Explicit suffixes are expanded to exact module paths when possible. Text
    module paths are filtered out defensively, and unresolved explicit targets
    fail before training.
    """
    names = linear_module_names(backbone)

    if target_modules == "all-linear":
        return "all-linear"

    if target_modules == "auto":
        for candidate in PREFERRED_TARGET_CANDIDATES:
            if all(any(name.endswith(suffix) for name in names) for suffix in candidate):
                return list(candidate)
        return "all-linear"

    suffixes = list(target_modules)
    resolved = [
        name
        for name in names
        if any(name.endswith(suffix) for suffix in suffixes)
        and not any(marker in f".{name}." for marker in TEXT_MODULE_MARKERS)
    ]
    missing = [suffix for suffix in suffixes if not any(name.endswith(suffix) for name in resolved)]
    if missing:
        raise RuntimeError(f"Could not resolve PEFT target suffixes in vision modules: {missing}")
    return resolved


def trainable_lora_parameter_names(model: nn.Module) -> list[str]:
    return [
        name
        for name, param in model.named_parameters()
        if ("lora_" in name or "lora_magnitude_vector" in name) and param.requires_grad
    ]


def assert_no_text_lora(model: nn.Module) -> None:
    offenders = [
        name
        for name in trainable_lora_parameter_names(model)
        if any(marker in f".{name}." for marker in TEXT_MODULE_MARKERS)
    ]
    if offenders:
        raise RuntimeError(
            "Trainable LoRA parameters attached to text/language modules. "
            f"First offenders: {offenders[:5]}"
        )


def assert_nonzero_lora(model: nn.Module) -> None:
    names = trainable_lora_parameter_names(model)
    if not names:
        raise RuntimeError("No trainable LoRA parameters found.")

