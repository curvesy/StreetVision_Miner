"""C-RADIO output feature extraction helpers."""

from __future__ import annotations

from typing import Any

import torch

from roadwork_classifier_v1.models.cradio.constants import DINOV3_ADAPTOR_KEY_ALIASES, INTERNAL_ADAPTOR_KEYS


def extract_blended_summary(output: Any) -> torch.Tensor:
    """Extract RADIO's blended summary from common output schemas."""
    if torch.is_tensor(output):
        return output
    if isinstance(output, tuple):
        summary = output[0]
        if torch.is_tensor(summary):
            return summary
    if hasattr(output, "summary") and torch.is_tensor(output.summary):
        return output.summary
    raise TypeError(f"Could not extract blended C-RADIO summary from {type(output).__name__}")


def extract_adaptor_summary(output: dict[str, Any], key: str) -> torch.Tensor:
    if key not in output:
        raise KeyError(f"C-RADIO output missing adaptor key '{key}'. Available: {sorted(output)}")
    value = output[key]
    if torch.is_tensor(value):
        return value
    if isinstance(value, tuple):
        summary = value[0]
        if torch.is_tensor(summary):
            return summary
    if hasattr(value, "summary") and torch.is_tensor(value.summary):
        return value.summary
    raise TypeError(f"Could not extract summary from adaptor '{key}' output {type(value).__name__}")


def extract_first_available_adaptor_summary(output: dict[str, Any], keys: tuple[str, ...]) -> torch.Tensor:
    for key in keys:
        if key in output:
            return extract_adaptor_summary(output, key)
    raise KeyError(f"None of adaptor keys {keys} found. Available: {sorted(output)}")


def extract_feature(output: Any, feature_mode: str) -> torch.Tensor:
    """Return the configured global C-RADIO feature tensor."""
    if feature_mode == "blended":
        return extract_blended_summary(output)
    if not isinstance(output, dict):
        return extract_blended_summary(output)
    if feature_mode == "siglip2":
        return extract_adaptor_summary(output, INTERNAL_ADAPTOR_KEYS["siglip2"])
    if feature_mode == "dual":
        siglip = extract_adaptor_summary(output, INTERNAL_ADAPTOR_KEYS["siglip2"])
        dino = extract_first_available_adaptor_summary(output, DINOV3_ADAPTOR_KEY_ALIASES)
        return torch.cat([siglip, dino], dim=-1)
    raise ValueError(f"Unknown C-RADIO feature mode: {feature_mode}")

