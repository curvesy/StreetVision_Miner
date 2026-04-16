"""C-RADIOv4 constants used by config, model loading, and tests."""

from __future__ import annotations

HF_REPO = "nvidia/C-RADIOv4-H"

PUBLIC_FEATURE_MODES = {"dual", "siglip2", "blended"}

INTERNAL_ADAPTOR_KEYS = {
    "siglip2": "siglip2-g",
    "dinov3": "dino_v3_7b",
}

DINOV3_ADAPTOR_KEY_ALIASES = ("dino_v3_7b", "dino_v3")

VISION_LORA_TARGETS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")

INVALID_OLD_FEATURE_MODES = {"dual_blend", "siglip_summary", "dinov3_summary_or_pooled"}


def required_adaptors(feature_mode: str) -> list[str]:
    if feature_mode == "dual":
        return [INTERNAL_ADAPTOR_KEYS["siglip2"], INTERNAL_ADAPTOR_KEYS["dinov3"]]
    if feature_mode == "siglip2":
        return [INTERNAL_ADAPTOR_KEYS["siglip2"]]
    if feature_mode == "blended":
        return []
    raise ValueError(f"Unknown C-RADIO feature mode: {feature_mode}")


def adaptor_name_candidates(feature_mode: str) -> list[list[str]]:
    if feature_mode == "siglip2":
        return [[INTERNAL_ADAPTOR_KEYS["siglip2"]]]
    if feature_mode == "dual":
        return [[INTERNAL_ADAPTOR_KEYS["siglip2"], key] for key in DINOV3_ADAPTOR_KEY_ALIASES]
    if feature_mode == "blended":
        return [[]]
    raise ValueError(f"Unknown C-RADIO feature mode: {feature_mode}")

