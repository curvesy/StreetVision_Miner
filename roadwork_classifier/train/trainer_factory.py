"""
HF Trainer factory — loss inside model.forward(), Transformers 5.x native.

2026 best practices:
- Loss in model.forward() returning SequenceClassifierOutput (not compute_loss_func)
- Subclass Trainer.prediction_step to fix nested_concat 1D label crash
- preprocess_logits_for_metrics with detach().cpu() (not argmax) for AUROC/ECE
- BF16 mixed precision
"""

import math
import multiprocessing
from typing import Optional, Callable

import torch
from torch.optim.lr_scheduler import LambdaLR
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback, TrainerCallback

from ..model.losses import build_loss
from ..model.ema import EMACallback
from ..data.collators import CutMixMixUpCollator
from ..model.dinov3 import _get_backbone as _dinov3_get_backbone
from ..model.dinov3 import _get_encoder_layers as _dinov3_get_encoder_layers
from ..model.cradiov4 import _get_backbone as _cradiov4_get_backbone
from ..model.cradiov4 import _get_encoder_layers as _cradiov4_get_encoder_layers
from ..model.cradiov4 import CRADIOv4Classifier


def _get_backbone(model):
    """Dispatch to correct backbone getter based on model type."""
    if isinstance(model, CRADIOv4Classifier):
        return _cradiov4_get_backbone(model)
    return _dinov3_get_backbone(model)


def _get_encoder_layers(backbone):
    """Dispatch to correct encoder layer getter.

    Detects timm-style (C-RADIOv4: .blocks) vs HF-style (DINOv3: .encoder.layers).
    """
    # timm-style: backbone has .blocks directly or backbone.model.blocks
    if hasattr(backbone, "blocks"):
        return list(backbone.blocks)
    if hasattr(backbone, "model") and hasattr(backbone.model, "blocks"):
        return list(backbone.model.blocks)
    # HF-style (DINOv3)
    return _dinov3_get_encoder_layers(backbone)


class _RoadworkTrainer(Trainer):
    """Trainer subclass fixing Transformers 5.3 nested_concat crash on 1D labels.

    Root cause: evaluation_loop() calls all_labels.add(labels) with [B] int64
    tensors. nested_concat then accesses tensor.shape[1] on a 1D tensor →
    IndexError. This override reshapes [B] → [B,1] before the accumulator
    sees it. metrics.py calls .flatten() to undo this.
    """

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        loss, logits, labels = super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
        if labels is not None:
            # CutMix collator may produce soft labels [B, 2] during eval
            # if the callback guard didn't fire. Convert to hard [B] via argmax.
            if labels.ndim == 2 and labels.shape[-1] > 1:
                labels = labels.argmax(dim=-1)
            # Reshape [B] → [B,1] so nested_concat doesn't crash on 1D
            if labels.ndim == 1:
                labels = labels.unsqueeze(-1)
        return loss, logits, labels


class _LoRAGradAuditCallback(TrainerCallback):
    """Audit once that PEFT LoRA parameters receive gradients."""

    def __init__(self) -> None:
        self._done = False

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        if self._done or model is None:
            return

        backbone = getattr(model, "backbone", model)
        missing = []
        present = 0
        for name, param in backbone.named_parameters():
            if "lora_A" not in name and "lora_B" not in name:
                continue
            if param.grad is None:
                missing.append(name)
            else:
                present += 1

        if missing:
            print(f"[LoRA Grad Audit] WARNING: {len(missing)} LoRA tensors have no gradient.")
            print(f"[LoRA Grad Audit] First missing: {missing[:3]}")
        else:
            print(f"[LoRA Grad Audit] OK: all {present} LoRA tensors have gradients.")
        self._done = True


def _build_standard_adamw_param_groups(model, weight_decay: float) -> list[dict]:
    """Standard AdamW groups that avoid decay on bias and normalization terms."""
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            name.endswith(".bias")
            or ".norm" in name.lower()
            or "layernorm" in name.lower()
            or "branch_gate" in name
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def _build_wsd_scheduler(
    optimizer,
    total_steps: int,
    warmup_ratio: float,
    stable_ratio: float,
    decay_ratio: float,
):
    """Warmup-Stable-Decay scheduler implemented with LambdaLR."""
    total_steps = max(1, total_steps)
    warmup_steps = min(total_steps, int(total_steps * warmup_ratio))
    stable_steps = min(total_steps - warmup_steps, int(total_steps * stable_ratio))
    decay_steps = max(1, total_steps - warmup_steps - stable_steps)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if step < warmup_steps + stable_steps:
            return 1.0
        progress = min(1.0, (step - warmup_steps - stable_steps) / float(decay_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


def _optimizer_extra_kwargs(config) -> dict:
    """Prefer fused AdamW on modern CUDA GPUs when BF16 training is enabled."""
    if torch.cuda.is_available() and getattr(config, "bf16", False):
        return {"fused": True}
    return {}


def _build_llrd_param_groups(model, base_lr: float, decay: float, weight_decay: float) -> list[dict]:
    """Layer-wise LR decay: lower layers get geometrically smaller LRs.

    Layer ordering (top = highest LR):
      - Head/classifier: base_lr
      - Layer N-1 (top): base_lr * decay
      - Layer N-2: base_lr * decay^2
      - ...
      - Embeddings/remaining: base_lr * decay^(num_layers+1)
    """
    backbone = _get_backbone(model)
    layers = list(_get_encoder_layers(backbone))
    num_layers = len(layers)

    assigned = set()
    param_groups = []

    # Head params — full LR (no decay)
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            "classifier" in name
            or "head" in name
            or "pooler" in name
            or "siglip_proj" in name
            or "dinov3_proj" in name
            or "branch_gate" in name
        ):
            param_groups.append(
                {
                    "params": [param],
                    "lr": base_lr,
                    "weight_decay": 0.0 if ("bias" in name or "branch_gate" in name) else weight_decay,
                }
            )
            assigned.add(id(param))

    # Encoder layers — decayed LR (top layer = decay^1, bottom = decay^N)
    for layer_idx, layer in enumerate(layers):
        depth_from_top = num_layers - layer_idx  # N for bottom, 1 for top
        lr = base_lr * (decay**depth_from_top)
        layer_params = [p for p in layer.parameters() if p.requires_grad and id(p) not in assigned]
        if layer_params:
            param_groups.append({"params": layer_params, "lr": lr, "weight_decay": weight_decay})
            assigned.update(id(p) for p in layer_params)

    # Remaining (embeddings, layernorm, etc.) — lowest LR
    remaining = [p for p in model.parameters() if p.requires_grad and id(p) not in assigned]
    if remaining:
        lr = base_lr * (decay ** (num_layers + 1))
        param_groups.append({"params": remaining, "lr": lr, "weight_decay": weight_decay})

    # Log LR range
    lrs = [g["lr"] for g in param_groups]
    total_params = sum(p.numel() for g in param_groups for p in g["params"])
    print(f"LLRD: {len(param_groups)} groups, LR range [{min(lrs):.2e}, {max(lrs):.2e}], {total_params:,} params")

    return param_groups


def build_trainer(
    model,
    config,
    train_dataset,
    val_dataset,
    compute_metrics_fn: Optional[Callable] = None,
    stage: str = "peft",
) -> Trainer:
    """Build HF Trainer with loss in model.forward() (Transformers 5.x native).

    Uses _RoadworkTrainer subclass for prediction_step fix, plus callbacks.

    Args:
        model: Model to train
        config: TrainConfig with all hyperparameters
        train_dataset: Training dataset
        val_dataset: Validation dataset
        compute_metrics_fn: Metrics function for evaluation
        stage: Training stage ('smoke', 'lp', 'peft', 'partial')

    Returns:
        Configured HF Trainer
    """
    # Build loss function and inject into model (Transformers 5.x native pattern)
    # Loss lives inside model.forward() so Trainer's prediction_step works
    # correctly for both training AND eval (compute_loss_func breaks eval metrics).
    loss_fn = build_loss(config)

    # Determine training epochs and LR based on stage
    if stage == "smoke":
        num_epochs = config.epochs_smoke
        learning_rate = config.lr_peft
        torch_compile = False  # Disable compile for smoke test
        gradient_checkpointing = False
        stage_weight_decay = config.weight_decay
    elif stage == "lp":
        num_epochs = config.epochs_lp
        learning_rate = config.lr_lp
        torch_compile = False
        gradient_checkpointing = False
        stage_weight_decay = config.lp_weight_decay
    elif stage == "partial":
        num_epochs = config.epochs_partial
        learning_rate = config.lr_partial
        torch_compile = config.torch_compile
        gradient_checkpointing = config.gradient_checkpointing
        stage_weight_decay = config.weight_decay
    else:  # peft
        num_epochs = config.epochs_peft
        learning_rate = config.lr_peft
        torch_compile = config.torch_compile
        gradient_checkpointing = config.gradient_checkpointing
        stage_weight_decay = config.weight_decay

    steps_per_epoch = max(1, math.ceil(len(train_dataset) / (config.batch_size * config.grad_accum)))
    total_steps = max(1, int(num_epochs * steps_per_epoch))
    warmup_steps = 0 if config.lr_scheduler == "wsd" else max(1, int(config.warmup_ratio * total_steps))
    _nw = max(0, min(8, multiprocessing.cpu_count()))

    # Training arguments
    args = TrainingArguments(
        output_dir=f"{config.output_root}/{config.run_name}",
        num_train_epochs=num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size * 2,
        gradient_accumulation_steps=config.grad_accum,
        gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if gradient_checkpointing else None,
        learning_rate=learning_rate,
        # SigLIP2 paper + LLRD: WD is already set per-group in param_groups.
        # Setting it here too would double-apply WD on backbone params.
        weight_decay=(
            0.0
            if getattr(config, "use_llrd", False)
            and (config.adapter_method == "none" or stage == "partial")
            else stage_weight_decay
        ),
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=config.adam_epsilon,
        max_grad_norm=config.grad_clip,
        warmup_steps=warmup_steps,
        lr_scheduler_type=(
            "constant_with_warmup"
            if config.lr_scheduler == "constant" and config.warmup_ratio > 0
            else "constant"
            if config.lr_scheduler == "wsd"
            else config.lr_scheduler
        ),
        # Mixed precision — bf16 preferred on A100/H100; fp16 off by default
        bf16=config.bf16,
        fp16=False,
        # torch.compile
        torch_compile=torch_compile,
        torch_compile_mode=config.compile_mode if torch_compile else "default",
        # Data loading
        dataloader_num_workers=_nw,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=(_nw > 0),
        # Evaluation and checkpointing
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        save_total_limit=config.save_top_k,
        load_best_model_at_end=True,
        metric_for_best_model="eval_mcc",  # MCC captures decision boundary quality for NATIX reward
        greater_is_better=True,
        # Reproducibility
        seed=config.seed,
        data_seed=config.seed,
        # Misc
        remove_unused_columns=False,
        report_to=config.report_to,
        # Disable some defaults for cleaner logs
        disable_tqdm=False,
    )

    # Callbacks
    callbacks = []
    if config.early_stopping > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=config.early_stopping))

    if config.use_ema:
        callbacks.append(EMACallback(decay=config.ema_decay))

    if config.adapter_method in ("lora", "dora", "delora"):
        callbacks.append(_LoRAGradAuditCallback())

    # Data collator for CutMix/MixUp (training only — eval uses hard labels)
    collator = None
    if config.mixing_mode != "none":
        collator = CutMixMixUpCollator(
            mixing_mode=config.mixing_mode,
            alpha=0.2,
            p=0.5,
        )

        # Toggle collator.training=False during eval so labels stay [B] int64
        # and nested_concat doesn't crash on mixed [B,2]/[B] shapes
        class _MixingEvalGuard(TrainerCallback):
            def on_evaluate(self, args, state, control, **kwargs):
                collator.training = False

            def on_predict(self, args, state, control, **kwargs):
                collator.training = False

            def on_train_begin(self, args, state, control, **kwargs):
                collator.training = True

            def on_step_begin(self, args, state, control, **kwargs):
                collator.training = True

        callbacks.append(_MixingEvalGuard())

    # preprocess_logits_for_metrics: detach + cpu to free GPU memory
    # Labels are already fixed in _RoadworkTrainer.prediction_step
    def preprocess_logits_for_metrics(logits, labels):
        if isinstance(logits, tuple):
            logits = logits[0]
        return logits.detach().float().cpu()

    # LLRD optimizer — apply whenever use_llrd=True and backbone is unfrozen
    # (adapter_method="none" means full FT from epoch 1, needs LLRD too)
    optimizers = (None, None)  # default: let Trainer build optimizer + scheduler
    has_unfrozen_backbone = (
        config.adapter_method == "none"  # full FT — backbone always unfrozen
        or stage == "partial"  # Stage 2 — backbone unfrozen after merge
    )
    if getattr(config, "use_llrd", False) and has_unfrozen_backbone:
        # SigLIP2 paper: weight decay hurts finetuning of pretrained weights
        backbone_wd = 0.0 if config.backbone_type == "siglip2" else config.weight_decay
        param_groups = _build_llrd_param_groups(model, learning_rate, config.llrd_decay, backbone_wd)
        optimizer = torch.optim.AdamW(
            param_groups, lr=learning_rate, eps=config.adam_epsilon, **_optimizer_extra_kwargs(config)
        )
        scheduler = (
            _build_wsd_scheduler(
                optimizer,
                total_steps,
                config.wsd_warmup_ratio,
                config.wsd_stable_ratio,
                config.wsd_decay_ratio,
            )
            if config.lr_scheduler == "wsd"
            else None
        )
        optimizers = (optimizer, scheduler)
    elif config.lr_scheduler == "wsd" and stage not in ("lp", "smoke"):
        if stage == "peft" and getattr(config, "lr_head_multiplier", 1.0) != 1.0:
            lora_params = []
            head_params = []
            other_params = []
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if "lora_" in name or "lora_magnitude_vector" in name:
                    lora_params.append(param)
                elif (
                    "classifier" in name
                    or "head" in name
                    or "pooler" in name
                    or "siglip_proj" in name
                    or "dinov3_proj" in name
                    or "branch_gate" in name
                ):
                    head_params.append(param)
                else:
                    other_params.append(param)

            param_groups = []
            if lora_params:
                param_groups.append({"params": lora_params, "lr": learning_rate, "weight_decay": stage_weight_decay})
            if head_params:
                param_groups.append(
                    {
                        "params": head_params,
                        "lr": learning_rate * config.lr_head_multiplier,
                        "weight_decay": 0.0,
                    }
                )
            if other_params:
                param_groups.append({"params": other_params, "lr": learning_rate, "weight_decay": stage_weight_decay})

            if not param_groups:
                raise RuntimeError("WSD Stage 1 could not build any optimizer parameter groups.")
            if config.adapter_method != "none" and not lora_params:
                raise RuntimeError(
                    "Stage 1 PEFT optimizer construction failed: zero LoRA params in optimizer groups. "
                    "Aborting instead of running an invalid PEFT job."
                )

            optimizer = torch.optim.AdamW(
                param_groups, lr=learning_rate, eps=config.adam_epsilon, **_optimizer_extra_kwargs(config)
            )
            scheduler = _build_wsd_scheduler(
                optimizer,
                total_steps,
                config.wsd_warmup_ratio,
                config.wsd_stable_ratio,
                config.wsd_decay_ratio,
            )
            optimizers = (optimizer, scheduler)
            print(
                f"Stage 1 param groups: lora={len(lora_params)}, head={len(head_params)}, "
                f"other={len(other_params)}, head_lr={learning_rate * config.lr_head_multiplier:.2e}"
            )
        else:
            param_groups = _build_standard_adamw_param_groups(model, stage_weight_decay)
            optimizer = torch.optim.AdamW(
                param_groups, lr=learning_rate, eps=config.adam_epsilon, **_optimizer_extra_kwargs(config)
            )
            scheduler = _build_wsd_scheduler(
                optimizer,
                total_steps,
                config.wsd_warmup_ratio,
                config.wsd_stable_ratio,
                config.wsd_decay_ratio,
            )
            optimizers = (optimizer, scheduler)
    elif stage == "peft" and getattr(config, "lr_head_multiplier", 1.0) != 1.0:
        lora_params = []
        head_params = []
        other_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "lora_" in name or "lora_magnitude_vector" in name:
                lora_params.append(param)
            elif (
                "classifier" in name
                or "head" in name
                or "pooler" in name
                or "siglip_proj" in name
                or "dinov3_proj" in name
                or "branch_gate" in name
            ):
                head_params.append(param)
            else:
                other_params.append(param)

        param_groups = []
        if lora_params:
            param_groups.append({"params": lora_params, "lr": learning_rate, "weight_decay": stage_weight_decay})
        if head_params:
            param_groups.append(
                {
                    "params": head_params,
                    "lr": learning_rate * config.lr_head_multiplier,
                    "weight_decay": 0.0,
                }
            )
        if other_params:
            param_groups.append({"params": other_params, "lr": learning_rate, "weight_decay": stage_weight_decay})

        if param_groups:
            if config.adapter_method != "none" and not lora_params:
                raise RuntimeError(
                    "Stage 1 PEFT optimizer construction failed: zero LoRA params in optimizer groups. "
                    "Aborting instead of running an invalid PEFT job."
                )
            optimizer = torch.optim.AdamW(
                param_groups, lr=learning_rate, eps=config.adam_epsilon, **_optimizer_extra_kwargs(config)
            )
            optimizers = (optimizer, None)
            print(
                f"Stage 1 param groups: lora={len(lora_params)}, head={len(head_params)}, "
                f"other={len(other_params)}, head_lr={learning_rate * config.lr_head_multiplier:.2e}"
            )
        elif config.adapter_method != "none":
            raise RuntimeError(
                "Stage 1 PEFT optimizer construction failed: no parameter groups were created. "
                "Aborting instead of running an invalid PEFT job."
            )

    # Inject loss into model so forward() computes it — Trainer-native pattern
    device = next(model.parameters()).device
    loss_fn.to(device)
    model.training_loss_fn = loss_fn

    # Build trainer (no compute_loss_func — loss lives in model.forward())
    trainer = _RoadworkTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics_fn,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=callbacks,
        data_collator=collator,
        optimizers=optimizers,
    )

    return trainer
