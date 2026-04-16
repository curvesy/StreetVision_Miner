"""Apply PEFT adapters to v1 models."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from roadwork_classifier_v1.config.schema import PeftConfig
from roadwork_classifier_v1.models.peft.targeting import assert_no_text_lora, assert_nonzero_lora, resolve_target_modules


def apply_lora_to_backbone(model: nn.Module, config: PeftConfig, output_dir: Path | None = None) -> nn.Module:
    """Wrap `model.backbone` with PEFT LoRA using vision-only targets."""
    from peft import LoraConfig, get_peft_model

    if not hasattr(model, "backbone"):
        raise AttributeError("PEFT application expects model.backbone")

    resolved = resolve_target_modules(model.backbone, config.target_modules)
    adapter_config = LoraConfig(
        r=config.r,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=resolved,
        exclude_modules=config.exclude_modules,
        bias="none",
        use_rslora=config.use_rslora,
        use_dora=config.use_dora or config.method == "dora",
        init_lora_weights=config.init_lora_weights,
        modules_to_save=config.modules_to_save,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "resolved_target_modules.txt").write_text("\n".join(resolved if isinstance(resolved, list) else [resolved]))

    model.backbone = get_peft_model(model.backbone, adapter_config, low_cpu_mem_usage=False)
    _ensure_input_grads(model.backbone)
    assert_nonzero_lora(model.backbone)
    assert_no_text_lora(model.backbone)
    return model


def _ensure_input_grads(backbone: nn.Module) -> None:
    if callable(getattr(backbone, "enable_input_require_grads", None)):
        backbone.enable_input_require_grads()
        return

    stem = _find_input_grad_stem(backbone)
    if stem is None:
        raise RuntimeError("Could not find C-RADIO vision stem for input-grad hook.")

    def _make_inputs_require_grad(_module: nn.Module, _inputs: tuple, output: object) -> None:
        if torch.is_tensor(output) and output.is_floating_point():
            output.requires_grad_(True)
        elif isinstance(output, (tuple, list)):
            for item in output:
                if torch.is_tensor(item) and item.is_floating_point():
                    item.requires_grad_(True)
                    break

    stem.register_forward_hook(_make_inputs_require_grad)


def _find_input_grad_stem(backbone: nn.Module) -> nn.Module | None:
    for name, module in backbone.named_modules():
        lowered = name.lower()
        if any(bad in lowered for bad in ("text", "token", "word", "language")):
            continue
        if lowered.endswith(("patch_generator", "patch_embed", "embeddings", "conv_proj", "stem")):
            return module
    return None

