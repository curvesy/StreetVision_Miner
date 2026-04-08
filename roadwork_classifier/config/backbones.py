"""
Pre-configured backbone presets for common model architectures.

This module provides ready-to-use TrainConfig instances for popular
backbones (DINOv3, C-RADIOv4). These can be used directly or as
base configurations for experiments via `dataclasses.replace()`.

Example:
    >>> from dataclasses import replace
    >>> from roadwork_classifier.config.backbones import DINOV3_L16
    >>>
    >>> # Create custom config from preset
    >>> my_config = replace(
    ...     DINOV3_L16,
    ...     run_name="my_dinov3_experiment",
    ...     lora_r=16  # Override specific field
    ... )

Available Presets:
    - DINOV3_L16: DINOv3 ViT-Large/16 (recommended default)
    - DINOV3_B16: DINOv3 ViT-Base/16 (for limited VRAM)
    - CRADIOV4_H: C-RADIOv4-H (653M params, baseline comparison)
"""

from dataclasses import replace
from typing import Final

from .base import TrainConfig

# =============================================================================
# DINOv3 CONFIGURATIONS
# =============================================================================

DINOV3_L16: Final[TrainConfig] = TrainConfig(
    model_name="facebook/dinov3-vitl16-pretrain-lvd1689m",
    backbone_type="dinov3",
    image_size=224,  # HF processor crop_size=224; DINOv3 pretrained at 256
    drop_path_rate=0.1,
    target_modules="auto",  # Resolved at runtime; DINOv3 uses q_proj/v_proj
    pooling="cls",
    run_name="dinov3_l16_preset",
)
"""DINOv3 ViT-Large/16 preset - Recommended default.

Characteristics:
    - 304M parameters (backbone only)
    - Hidden size: 1024
    - Patch size: 16x16
    - 4 register tokens
    - Pre-trained on LVD-142M + LVD-1689M
    - Strong zero-shot performance

Best for:
    - Standard accuracy vs speed tradeoff
    - PEFT experiments (LoRA/DoRA/DeLoRA)
    - Production deployment

VRAM Requirements:
    - Training (PEFT): ~12-16GB
    - Training (Full FT): ~24-32GB
    - Inference: ~4-6GB
"""

DINOV3_B16: Final[TrainConfig] = TrainConfig(
    model_name="facebook/dinov3-vitb16-pretrain-lvd1689m",
    backbone_type="dinov3",
    image_size=224,
    drop_path_rate=0.1,
    target_modules="auto",
    pooling="cls",
    run_name="dinov3_b16_preset",
)
"""DINOv3 ViT-Base/16 preset - For limited VRAM.

Characteristics:
    - 86M parameters (backbone only)
    - Hidden size: 768
    - Patch size: 16x16
    - 4 register tokens
    - Faster training, slightly lower accuracy

Best for:
    - Limited GPU memory
    - Rapid experimentation
    - Edge deployment

VRAM Requirements:
    - Training (PEFT): ~6-10GB
    - Training (Full FT): ~12-16GB
    - Inference: ~2-3GB
"""

DINOV3_H16: Final[TrainConfig] = TrainConfig(
    model_name="facebook/dinov3-vith16plus-pretrain-lvd1689m",
    backbone_type="dinov3",
    image_size=224,
    drop_path_rate=0.1,
    target_modules="auto",
    pooling="cls",
    run_name="dinov3_h16_preset",
)
"""DINOv3 ViT-H+/16 preset - Maximum accuracy on single GPU.

Characteristics:
    - 840M parameters (backbone only)
    - Patch size: 16x16
    - Distilled from ViT-7B teacher
    - Strongest single-GPU model in DINOv3 family

Best for:
    - Maximum accuracy on A6000/A100 (48GB)
    - Final production model targeting 99%+

VRAM Requirements:
    - Training (PEFT): ~24-32GB
    - Inference: ~8-12GB
"""


# =============================================================================
# C-RADIOv4 CONFIGURATIONS
# =============================================================================

CRADIOV4_H: Final[TrainConfig] = TrainConfig(
    model_name="nvidia/C-RADIOv4-H",
    backbone_type="cradiov4",
    image_size=512,  # Official default: preprocessor_config.json crop_size=512
    drop_path_rate=0.0,  # C-RADIO uses different regularization
    adapter_method="none",  # C-RADIO baseline uses full FT
    pooling="cls",  # RADIO summary = pre-pooled global token, no extra pooling needed
    run_name="cradiov4_h_preset",
)
"""C-RADIOv4-H preset — Multi-teacher distilled backbone (NVIDIA Jan 2026).

Characteristics:
    - 653M parameters, ViT-H/16, 32 transformer blocks
    - Distilled from DINOv3-7B + SigLIP2-g + SAM3
    - Summary dim: 2560 (2 teachers × 1280), NOT 1280
    - Input: [0,1] range — NO ImageNet normalization (model normalizes internally)
    - LoRA targets: attn.qkv (fused), attn.proj, mlp.fc1, mlp.fc2
    - Resolution: 512px official default (divisible by 16)

Best for:
    - Ensemble with DINOv3 (orthogonal errors)
    - Roadwork detection (SigLIP2 teacher gives text-aligned semantics)

VRAM Requirements:
    - Training (LoRA r=16): ~24-32GB at 512px
    - Training (Full FT): ~40-48GB
    - Inference: ~8-12GB
"""

CRADIOV4_L: Final[TrainConfig] = TrainConfig(
    model_name="nvidia/C-RADIOv4-L",
    backbone_type="cradiov4",
    image_size=512,  # Official default
    drop_path_rate=0.0,
    adapter_method="none",
    pooling="cls",
    run_name="cradiov4_l_preset",
)
"""C-RADIOv4-L preset - Smaller C-RADIO variant.

Characteristics:
    - Smaller than C-RADIOv4-H
    - Faster training/inference
    - Slightly lower accuracy
"""


# =============================================================================
# SigLIP2 CONFIGURATIONS
# =============================================================================

SIGLIP2_SO400M: Final[TrainConfig] = TrainConfig(
    model_name="google/siglip2-so400m-patch14-384",
    backbone_type="siglip2",
    image_size=384,
    drop_path_rate=0.0,
    target_modules="auto",
    pooling="map",  # SigLIP2 has NO CLS token — uses MAP head (pooler_output)
    run_name="_siglip2_base_preset_",
)
"""SigLIP2-SO400M/16 preset - 2026 research-verified primary backbone.

Characteristics:
    - 412M parameters (backbone only)
    - Hidden size: 1152
    - Patch size: 14x14
    - 27 transformer blocks
    - NO CLS token — uses MAP head (pooler_output)
    - Normalization: mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)
    - Pretrained on billions of image-text pairs (sigmoid contrastive)
    - Wins 6-7/7 benchmarks vs DINOv3, CLIP, Perception Encoder

Best for:
    - Roadwork detection (semantic question — text grounding helps)
    - Limited data fine-tuning (DoRA r=4, q+k validated by Adelaide 2026)
    - Production deployment (2x smaller than DINOv3-H)

VRAM Requirements:
    - Training (PEFT DoRA r=4): ~16-24GB at 384px
    - Inference: ~4-8GB
"""


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================


def get_backbone_preset(name: str) -> TrainConfig:
    """Get a backbone preset by name.

    Args:
        name: Preset name (e.g., 'dinov3_l16', 'cradiov4_h')

    Returns:
        TrainConfig preset instance

    Raises:
        ValueError: If preset name not recognized

    Example:
        >>> preset = get_backbone_preset("dinov3_l16")
        >>> print(preset.model_name)
        'facebook/dinov3-vitl16-pretrain-lvd1689m'
    """
    presets = {
        # DINOv3 variants
        "dinov3_l16": DINOV3_L16,
        "dinov3_b16": DINOV3_B16,
        "dinov3_h16": DINOV3_H16,
        "dinov3-l16": DINOV3_L16,  # Alias
        "dinov3-b16": DINOV3_B16,  # Alias
        "dinov3-h16": DINOV3_H16,  # Alias
        # C-RADIOv4 variants
        "cradiov4_h": CRADIOV4_H,
        "cradiov4_l": CRADIOV4_L,
        "cradiov4-h": CRADIOV4_H,  # Alias
        "cradiov4-l": CRADIOV4_L,  # Alias
        "c-radio-h": CRADIOV4_H,  # Alias
        "c-radio-l": CRADIOV4_L,  # Alias
        # SigLIP2 variants
        "siglip2_so400m": SIGLIP2_SO400M,
        "siglip2-so400m": SIGLIP2_SO400M,  # Alias
    }

    name_lower = name.lower().strip()
    if name_lower not in presets:
        available = sorted(set(presets.keys()))
        raise ValueError(f"Unknown backbone preset: '{name}'. Available: {available}")

    # Return a copy so modifications don't affect the original
    return replace(presets[name_lower])


def list_backbone_presets() -> dict[str, str]:
    """List all available backbone presets with descriptions.

    Returns:
        Dictionary mapping preset names to descriptions

    Example:
        >>> presets = list_backbone_presets()
        >>> for name, desc in presets.items():
        ...     print(f"{name}: {desc}")
    """
    return {
        "dinov3_l16": "DINOv3 ViT-Large/16 (304M, recommended)",
        "dinov3_b16": "DINOv3 ViT-Base/16 (86M, limited VRAM)",
        "dinov3_h16": "DINOv3 ViT-H+/16 (840M, max single-GPU accuracy)",
        "cradiov4_h": "C-RADIOv4-H (653M, baseline)",
        "cradiov4_l": "C-RADIOv4-L (smaller variant)",
        "siglip2_so400m": "SigLIP2-SO400M (412M, 384px native, MAP head, no CLS token)",
    }


def get_backbone_info(preset: TrainConfig) -> dict:
    """Get detailed information about a backbone preset.

    Args:
        preset: TrainConfig preset instance

    Returns:
        Dictionary with backbone metadata
    """
    # Parameter counts (approximate)
    param_counts = {
        "facebook/dinov3-vitl16-pretrain-lvd1689m": "304M",
        "facebook/dinov3-vitb16-pretrain-lvd1689m": "86M",
        "facebook/dinov3-vith16plus-pretrain-lvd1689m": "840M",
        "nvidia/C-RADIOv4-H": "653M",
        "nvidia/C-RADIOv4-L": "~300M",
    }

    hidden_sizes = {
        "dinov3": {"l16": 1024, "b16": 768, "h16": 1280},
        "cradiov4": {"h": 1280, "l": 768},
    }

    model_key = preset.model_name.lower()
    backbone = preset.backbone_type.lower()

    # Extract variant (l16, b16, etc.)
    variant = None
    for v in ["h16", "l16", "b16", "h", "l"]:
        if v in model_key:
            variant = v
            break

    hidden_size = None
    if backbone in hidden_sizes and variant in hidden_sizes[backbone]:
        hidden_size = hidden_sizes[backbone][variant]

    return {
        "model_name": preset.model_name,
        "backbone_type": preset.backbone_type,
        "image_size": preset.image_size,
        "params": param_counts.get(preset.model_name, "Unknown"),
        "hidden_size": hidden_size,
        "num_registers": 4 if backbone == "dinov3" else None,
        "adapter_method": preset.adapter_method,
        "drop_path_rate": preset.drop_path_rate,
    }
