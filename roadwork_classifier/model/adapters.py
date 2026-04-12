"""
PEFT adapter factory for LoRA and DoRA.

CRITICAL: PEFT wraps model.backbone ONLY, not the full DINOv3Classifier.
The classifier head lives outside PEFT scope — save/load it separately.

This module provides:
    - Runtime target module resolution (no hardcoded assumptions)
    - LoRA, DoRA support via PEFT 0.18+
    - EVA initialization for data-driven rank redistribution
    - Save/load utilities for adapter + classifier head
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from .dinov3 import DINOv3Classifier
    from ..config.base import TrainConfig


# Runtime target module resolution — eliminates hardcoded assumptions
PREFERRED_TARGET_CANDIDATES = [
    ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"],  # C-RADIOv4 (timm-style fused qkv)
    ["attn.qkv", "attn.proj"],  # C-RADIOv4 attention-only (lighter)
    ["q_proj", "k_proj", "v_proj", "o_proj"],  # DINOv3 full attention (best for classification)
    ["q_proj", "v_proj"],  # DINOv3 minimal
    ["query", "value"],  # DINOv2 / classic ViT
    ["query", "key", "value"],  # Broader classic ViT variant
]


def _find_module_path(root: nn.Module, target: nn.Module) -> str | None:
    """Return the named_modules path for a child module by identity."""
    for name, module in root.named_modules():
        if module is target:
            return name
    return None


def _find_input_grad_stem(backbone: nn.Module) -> tuple[nn.Module | None, str | None]:
    """Find the input/patch embedding module for PEFT checkpointing hooks."""
    # C-RADIOv4 TorchHub path: prefer the actual timm vision patch embed.
    # Generic HF helpers like get_input_embeddings() can point at text/token
    # embeddings on multimodal backbones, which is the wrong gradient boundary.
    try:
        from .cradiov4 import _get_vit as _get_cradiov4_vit

        vit = _get_cradiov4_vit(backbone)
        for attr in ("patch_generator", "patch_embed", "embeddings", "conv_proj"):
            stem = getattr(vit, attr, None)
            if isinstance(stem, nn.Module):
                return stem, f"{type(vit).__name__}.{attr}"
    except Exception as exc:
        print(f"[InputGradHook] Warning: C-RADIO vision-stem lookup failed ({exc}); falling back.")

    if callable(getattr(backbone, "get_input_embeddings", None)):
        stem = backbone.get_input_embeddings()
        stem_name = type(stem).__name__.lower() if isinstance(stem, nn.Module) else ""
        if isinstance(stem, nn.Module) and "text" not in stem_name and "token" not in stem_name:
            return stem, "get_input_embeddings()"

    seen: set[int] = set()
    queue: list[nn.Module] = [backbone]
    while queue:
        module = queue.pop(0)
        if id(module) in seen:
            continue
        seen.add(id(module))

        for attr in ("patch_generator", "patch_embed", "embeddings", "conv_proj"):
            stem = getattr(module, attr, None)
            stem_name = f"{type(stem).__name__} {attr}".lower() if isinstance(stem, nn.Module) else ""
            if isinstance(stem, nn.Module) and "text" not in stem_name and "token" not in stem_name:
                return stem, f"{type(module).__name__}.{attr}"

        for attr in ("base_model", "model", "vision_model"):
            child = getattr(module, attr, None)
            if isinstance(child, nn.Module):
                queue.append(child)

    for name, module in backbone.named_modules():
        lowered = name.lower()
        if lowered.endswith(("patch_generator", "patch_embed", "embeddings", "conv_proj")) and "text" not in lowered and "token" not in lowered:
            return module, name

    return None, None


def resolve_target_modules(backbone: nn.Module, target_modules: str | list[str]) -> list[str] | str:
    """Resolve 'auto' target_modules from actual backbone linear layer names.

    This function inspects the backbone to find the actual module names,
    eliminating hardcoded assumptions about layer naming.

    Args:
        backbone: The model backbone
        target_modules: "auto", "all-linear", or explicit list

    Returns:
        Resolved target modules list or "all-linear"
    """
    if isinstance(target_modules, list):
        # C-RADIOv4 explicit suffixes like ["attn.qkv", "attn.proj", ...] should
        # only target the vision transformer blocks, not adaptor text-model MLPs.
        try:
            from .cradiov4 import _get_vit as _get_cradiov4_vit

            vit = _get_cradiov4_vit(backbone)
            vit_path = _find_module_path(backbone, vit)
            if vit_path:
                exact = []
                for name, module in vit.named_modules():
                    del module
                    if not name:
                        continue
                    if any(name.endswith(suffix) for suffix in target_modules):
                        exact.append(f"{vit_path}.{name}")
                if exact:
                    return exact
                raise RuntimeError(
                    f"C-RADIO target resolution found vision transformer at '{vit_path}' "
                    f"but could not resolve explicit targets {target_modules} inside it."
                )
        except Exception:
            if any(suffix.startswith("attn.") or suffix.startswith("mlp.") for suffix in target_modules):
                raise
        return target_modules

    if target_modules == "all-linear":
        return "all-linear"

    # Get all linear layer names
    linear_names = [n for n, m in backbone.named_modules() if isinstance(m, nn.Linear)]

    if target_modules == "auto":
        # Try preferred candidates in order
        for candidate in PREFERRED_TARGET_CANDIDATES:
            if all(any(n.endswith(s) for n in linear_names) for s in candidate):
                return candidate

        # Fallback to all-linear if no match
        return "all-linear"

    raise ValueError(f"Unsupported target_modules: {target_modules}")


def apply_adapter(model: DINOv3Classifier, config: TrainConfig) -> DINOv3Classifier:
    """Apply LoRA/DoRA/DeLoRA to model.backbone only.

    The classifier head lives outside PEFT scope. After applying:
        - model.backbone is wrapped with PEFT adapters
        - model.classifier remains a standard nn.Module

    Args:
        model: DINOv3Classifier instance
        config: Training configuration with adapter settings

    Returns:
        Model with adapters applied to backbone
    """
    from peft import LoraConfig, get_peft_model

    if config.adapter_method == "none":
        return model

    # 1. Resolve target modules from actual backbone
    resolved = resolve_target_modules(model.backbone, config.target_modules)

    # Persist for reproducibility
    out_path = Path(config.output_root) / config.run_name
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_path = out_path / "resolved_target_modules.json"
    with open(resolved_path, "w") as f:
        json.dump(
            {
                "resolved": resolved,
                "all_linear": [n for n, m in model.backbone.named_modules() if isinstance(m, nn.Linear)],
            },
            f,
            indent=2,
        )

    print(f"Resolved target modules: {resolved}")

    # 2. Build adapter config (LoRA or DoRA — DoRA is use_dora=True in LoraConfig)
    extra_kwargs = {}

    # LoRA weight initialization strategy
    init_weights = getattr(config, "init_lora_weights", True)
    if init_weights == "eva":
        # EVA: data-driven SVD on activations (requires forward pass, slow but best)
        from peft import EvaConfig

        extra_kwargs["init_lora_weights"] = "eva"
        extra_kwargs["eva_config"] = EvaConfig(
            rho=2.0,
            whiten=True,  # Beneficial for vision domain
            adjust_scaling_factors=True,  # Normalize gradient scale
            use_label_mask=False,  # REQUIRED for image classification
        )
    elif isinstance(init_weights, str):
        # PiSSA, OLoRA, Gaussian, etc. — pass directly to LoraConfig
        # e.g. "pissa_niter_16": Fast SVD on weights (~60s, no data needed)
        extra_kwargs["init_lora_weights"] = init_weights
    elif init_weights is not True:
        # False or other non-default values
        extra_kwargs["init_lora_weights"] = init_weights

    # Per-layer rank/alpha patterns
    if getattr(config, "rank_pattern", None):
        extra_kwargs["rank_pattern"] = config.rank_pattern
    if getattr(config, "alpha_pattern", None):
        extra_kwargs["alpha_pattern"] = config.alpha_pattern

    # RSLoRA: stabilizes training at higher ranks (alpha/sqrt(r) instead of alpha/r)
    use_rslora = getattr(config, "use_rslora", False)

    # LoRA or DoRA config
    adapter_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=resolved,
        exclude_modules=["text_model"],
        bias="none",
        use_dora=(config.adapter_method == "dora"),
        use_rslora=use_rslora,
        # NO task_type — PeftModelForFeatureExtraction hijacks forward()
        # and injects inputs_embeds, colliding with SiglipVisionModel internals
        **extra_kwargs,
    )

    # 3. Wrap BACKBONE only — classifier head is outside PEFT
    # PiSSA SVD needs float32 + no meta device (low_cpu_mem_usage creates meta tensors).
    # Pattern from LLaMA-Factory / Unsloth / official PEFT docs (2026).
    _pissa_variants = {"pissa", "pissa_niter_4", "pissa_niter_8", "pissa_niter_16", "pissa_niter_32"}
    if init_weights in _pissa_variants:
        _orig_dtype = next(model.backbone.parameters()).dtype
        model.backbone = model.backbone.float()
        model.backbone = get_peft_model(model.backbone, adapter_config, low_cpu_mem_usage=False)
        model.backbone = model.backbone.to(_orig_dtype)
    else:
        # EVA, default, loftq — safe with low_cpu_mem_usage (reduces peak RAM ~30-40%)
        model.backbone = get_peft_model(model.backbone, adapter_config, low_cpu_mem_usage=True)

    text_lora = [
        name
        for name, param in model.backbone.named_parameters()
        if ("lora_" in name or "lora_magnitude_vector" in name) and ".text_model." in name and param.requires_grad
    ]
    if text_lora:
        raise RuntimeError(
            "PEFT target resolution attached trainable LoRA params to SigLIP text adaptor layers, "
            "which are outside the image-only C-RADIO path. Example targets: "
            f"{text_lora[:3]}"
        )

    # 4. enable_input_require_grads AFTER get_peft_model (PEFT docs + issue #1142).
    # HF backbones expose this method. C-RADIOv4 TorchHub is timm-style, so hook
    # the patch/input embedding boundary instead of a deeper LoRA module.
    if callable(getattr(model.backbone, "enable_input_require_grads", None)):
        model.backbone.enable_input_require_grads()
    else:
        stem, stem_path = _find_input_grad_stem(model.backbone)

        if stem is not None:
            hook_fired = False
            model._input_grad_hook_target = stem_path or type(stem).__name__

            def _make_inputs_require_grad(module, inputs, output):
                nonlocal hook_fired
                if torch.is_tensor(output):
                    if not hook_fired:
                        hook_fired = True
                        print(
                            f"[InputGradHook] Fired on {type(module).__name__}; "
                            f"output.requires_grad={output.requires_grad}"
                        )
                    output.requires_grad_(True)
                elif isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
                    if not hook_fired:
                        hook_fired = True
                        print(
                            f"[InputGradHook] Fired on {type(module).__name__}; "
                            f"output[0].requires_grad={output[0].requires_grad}"
                        )
                    output[0].requires_grad_(True)

            stem.register_forward_hook(_make_inputs_require_grad)
            print(f"Registered manual input-grad hook on {stem_path or type(stem).__name__} ({type(stem).__name__}).")
        else:
            print("Warning: no input embedding stem found; gradient checkpointing may fail.")

    # Print trainable parameters
    model.backbone.print_trainable_parameters()

    return model


def save_peft_model(model: DINOv3Classifier, path: str | Path) -> None:
    """Save PEFT adapter + classifier head separately.

    Args:
        model: Model with PEFT adapters
        path: Directory to save to
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    # Save adapter (backbone only)
    adapter_path = path / "backbone_adapter"
    model.backbone.save_pretrained(adapter_path)

    # Save classifier head + attn_pool separately
    head_path = path / "classifier_head.pt"
    state = {"classifier": model.classifier.state_dict()}
    if hasattr(model, "attn_pool"):
        state["attn_pool"] = model.attn_pool.state_dict()
    if hasattr(model, "siglip_proj") and model.siglip_proj is not None:
        state["siglip_proj"] = model.siglip_proj.state_dict()
    if hasattr(model, "dinov3_proj") and model.dinov3_proj is not None:
        state["dinov3_proj"] = model.dinov3_proj.state_dict()
    if hasattr(model, "branch_gate") and model.branch_gate is not None:
        state["branch_gate"] = model.branch_gate.detach().cpu()
    torch.save(state, head_path)

    print(f"Saved PEFT model to {path}")


def load_peft_model(model: DINOv3Classifier, path: str | Path, merge: bool = True) -> DINOv3Classifier:
    """Load PEFT adapter and classifier head.

    Args:
        model: Base model (without adapters)
        path: Directory with saved model
        merge: Whether to merge adapters into base weights (for inference)

    Returns:
        Model with loaded adapters and classifier
    """
    from peft import PeftModel

    path = Path(path)

    # Load adapter
    adapter_path = path / "backbone_adapter"
    model.backbone = PeftModel.from_pretrained(model.backbone, adapter_path)

    # Load classifier head + attn_pool
    head_path = path / "classifier_head.pt"
    head_state = torch.load(head_path, weights_only=True)
    model.classifier.load_state_dict(head_state["classifier"])
    if "attn_pool" in head_state and hasattr(model, "attn_pool"):
        model.attn_pool.load_state_dict(head_state["attn_pool"])
    if "siglip_proj" in head_state and hasattr(model, "siglip_proj") and model.siglip_proj is not None:
        model.siglip_proj.load_state_dict(head_state["siglip_proj"], strict=True)
    if "dinov3_proj" in head_state and hasattr(model, "dinov3_proj") and model.dinov3_proj is not None:
        model.dinov3_proj.load_state_dict(head_state["dinov3_proj"], strict=True)
    if "branch_gate" in head_state and hasattr(model, "branch_gate") and model.branch_gate is not None:
        model.branch_gate.data.copy_(head_state["branch_gate"].to(model.branch_gate.device))

    # Merge adapters for zero-overhead inference
    if merge:
        model.backbone = model.backbone.merge_and_unload()
        print("Merged adapters into base model")

    return model


def initialize_lora_eva_weights(
    model: DINOv3Classifier,
    dataloader: torch.utils.data.DataLoader,
    config: TrainConfig,
) -> None:
    """Initialize LoRA weights using EVA (data-driven SVD).

    Must be called AFTER apply_adapter() but BEFORE training.

    Args:
        model: Model with LoRA adapters applied
        dataloader: Training dataloader for computing activations
        config: Training configuration
    """
    from peft import initialize_lora_eva_weights as init_eva

    # Vision-specific prepare functions (defaults use attention mask filtering)
    def vision_prepare_model_inputs_fn(model_input, peft_config):
        return None  # No mask needed for images

    def vision_prepare_layer_inputs_fn(layer_input, model_input, layer_name):
        x = layer_input[0]  # (B, N, D)
        return x.reshape(-1, x.shape[-1])  # (B*N, D) - 2D required by EVA SVD

    init_eva(
        model.backbone,
        dataloader=dataloader,
        prepare_model_inputs_fn=vision_prepare_model_inputs_fn,
        prepare_layer_inputs_fn=vision_prepare_layer_inputs_fn,
    )

    print("EVA LoRA weights initialized from data-driven SVD")
