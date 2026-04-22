"""HF Trainer factory for v1.

The factory is deliberately stage-aware. Hugging Face Trainer handles
checkpointing and metric loops well, but it does not know our LP/PEFT/partial
unfreeze semantics. Keeping that policy here avoids re-creating a custom
training engine while still preventing invalid optimizer groups.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import torch

from roadwork_classifier_v1.config.schema import ExperimentConfig
from roadwork_classifier_v1.eval.metrics import compute_binary_metrics
from roadwork_classifier_v1.train.optimizers import split_peft_head_param_groups, split_stage2_llrd_param_groups
from roadwork_classifier_v1.train.schedules import build_wsd_scheduler


def build_trainer(model, config: ExperimentConfig, train_dataset, eval_dataset, collator=None, stage: str = "stage1", callbacks=None):
    from transformers import Trainer, TrainingArguments

    output_dir = Path(os.path.expandvars(config.run.output_root)).expanduser() / config.run.name / stage
    stage_settings = _stage_settings(config, stage)
    checkpoint_policy = _checkpoint_policy(stage)
    effective_batch = max(stage_settings["batch_size"] * stage_settings["grad_accum"], 1)
    steps_per_epoch = max((len(train_dataset) + effective_batch - 1) // effective_batch, 1)
    total_steps = max(steps_per_epoch * stage_settings["epochs"], 1)
    optimizer, scheduler = _build_stage_optimizer(model, config, stage, total_steps)
    bf16_mixed, fp16_mixed = _precision_flags()

    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=stage_settings["batch_size"],
        per_device_eval_batch_size=stage_settings["batch_size"],
        gradient_accumulation_steps=stage_settings["grad_accum"],
        num_train_epochs=stage_settings["epochs"],
        bf16=bf16_mixed,
        fp16=fp16_mixed,
        torch_compile=config.model.torch_compile,
        gradient_checkpointing=config.model.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        eval_strategy="epoch",
        eval_accumulation_steps=config.run.safety.eval_accumulation_steps,
        save_strategy=checkpoint_policy["save_strategy"],
        save_total_limit=checkpoint_policy["save_total_limit"],
        load_best_model_at_end=checkpoint_policy["load_best_model_at_end"],
        metric_for_best_model=checkpoint_policy["metric_for_best_model"],
        greater_is_better=checkpoint_policy["greater_is_better"],
        logging_steps=25,
        max_grad_norm=stage_settings["grad_clip"],
        torch_empty_cache_steps=config.run.safety.torch_empty_cache_steps,
        auto_find_batch_size=config.run.safety.auto_find_batch_size,
        report_to=["wandb"] if _wandb_enabled() else [],
    )
    return Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        compute_metrics=_compute_metrics,
        preprocess_logits_for_metrics=_preprocess_logits,
        optimizers=(optimizer, scheduler),
        callbacks=list(callbacks or []),
    )


def _stage_settings(config: ExperimentConfig, stage: str) -> dict[str, int | float]:
    if stage == "lp":
        return {
            "epochs": max(config.train.lp.epochs, 1),
            "batch_size": config.train.stage1.batch_size,
            "grad_accum": config.train.stage1.grad_accum,
            "grad_clip": config.train.stage1.grad_clip,
        }
    if stage == "smoke":
        return {
            "epochs": max(config.train.smoke.epochs, 1),
            "batch_size": config.train.stage1.batch_size,
            "grad_accum": config.train.stage1.grad_accum,
            "grad_clip": config.train.stage1.grad_clip,
        }
    if stage == "stage2":
        return {
            "epochs": max(config.train.stage2.epochs, 1),
            "batch_size": config.train.stage1.batch_size,
            "grad_accum": config.train.stage1.grad_accum,
            "grad_clip": config.train.stage1.grad_clip,
        }
    return {
        "epochs": config.train.stage1.epochs,
        "batch_size": config.train.stage1.batch_size,
        "grad_accum": config.train.stage1.grad_accum,
        "grad_clip": config.train.stage1.grad_clip,
    }


def _checkpoint_policy(stage: str) -> dict[str, object]:
    if stage in {"stage1", "stage2"}:
        return {
            "save_strategy": "epoch",
            "save_total_limit": 2,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_mcc",
            "greater_is_better": True,
        }
    return {
        "save_strategy": "no",
        "save_total_limit": None,
        "load_best_model_at_end": False,
        "metric_for_best_model": None,
        "greater_is_better": None,
    }


def _build_stage_optimizer(model, config: ExperimentConfig, stage: str, total_steps: int):
    bf16_mixed, _fp16_mixed = _precision_flags()
    fused_ok = torch.cuda.is_available() and not bf16_mixed
    if stage in {"stage1", "smoke"}:
        groups = split_peft_head_param_groups(
            model,
            lr_lora=config.train.stage1.lr_lora,
            lr_head=config.train.stage1.lr_lora * config.train.stage1.lr_head_multiplier,
            weight_decay=config.train.stage1.weight_decay,
        )
        optimizer = torch.optim.AdamW(
            groups,
            lr=config.train.stage1.lr_lora,
            betas=(0.9, config.train.wsd.beta2_stable),
            fused=fused_ok,
        )
        if config.train.stage1.scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(total_steps, 1),
                eta_min=config.train.stage1.lr_lora * config.train.wsd.min_lr_ratio,
            )
        else:
            scheduler = build_wsd_scheduler(
                optimizer,
                total_steps=total_steps,
                warmup_ratio=config.train.wsd.warmup_ratio,
                stable_ratio=config.train.wsd.stable_ratio,
                cooldown_ratio=config.train.wsd.cooldown_ratio,
                cooldown_shape=config.train.wsd.cooldown_shape,
                min_lr_ratio=config.train.wsd.min_lr_ratio,
            )
        return optimizer, scheduler

    lr = config.train.lp.lr if stage == "lp" else config.train.stage2.lr
    if stage == "stage2":
        groups = split_stage2_llrd_param_groups(
            model,
            lr=lr,
            llrd_decay=config.train.stage2.llrd_decay,
            weight_decay=config.train.stage1.weight_decay,
        )
        optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=config.train.stage1.weight_decay, fused=fused_ok)
    else:
        params = [param for param in model.parameters() if param.requires_grad]
        if not params:
            raise RuntimeError(f"Stage '{stage}' has zero trainable parameters.")
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=config.train.stage1.weight_decay, fused=fused_ok)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=lr * 0.01)
    return optimizer, scheduler


def _precision_flags() -> tuple[bool, bool]:
    if not torch.cuda.is_available():
        return False, False
    bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    if bf16_supported:
        return True, False
    return False, True


def _wandb_enabled() -> bool:
    return bool(os.getenv("WANDB_API_KEY")) and importlib.util.find_spec("wandb") is not None


def _preprocess_logits(logits, labels):
    del labels
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.detach().float()


def _compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    metrics = compute_binary_metrics(np.asarray(logits), np.asarray(labels))
    return {key: value for key, value in metrics.items() if isinstance(value, float)}
