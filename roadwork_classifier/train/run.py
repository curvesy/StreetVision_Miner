from __future__ import annotations

"""
Main training orchestrator.

Usage:
    python -m roadwork_classifier.train.run train --experiment dinov3_lora_baseline
    python -m roadwork_classifier.train.run eval --run runs/dinov3_lora_baseline
    python -m roadwork_classifier.train.run smoke --experiment dinov3_lora_baseline

Training stages:
1. Smoke test - Sanity check with 1 epoch
2. PEFT training - LoRA/DoRA/DeLoRA adapter training
3. Partial unfreeze - Optional: unfreeze last N blocks
4. Model soup - Uniform or greedy checkpoint averaging
5. Calibration - Fit domain-aware calibrator on val_calib
6. Final evaluation - Test set evaluation with best settings
"""

import argparse
import json
import sys
import dataclasses
import gc
import os
import shutil
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

# Enable TF32 for faster training
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from ..config.experiments import get_experiment
from ..config.base import TrainConfig
from ..data.datasets import load_natix_dataset as load_natix
from ..data.transforms import build_train_transform, build_eval_transform, make_transform_fn, get_transform_summary
from ..data.metadata import tag_domain
from ..model.registry import build_model
from ..model.adapters import apply_adapter, save_peft_model, load_peft_model
from ..model.dinov3 import DINOv3Classifier
from ..model.dinov3 import freeze_backbone as _dinov3_freeze
from ..model.dinov3 import unfreeze_backbone as _dinov3_unfreeze
from ..model.dinov3 import unfreeze_last_n_blocks as _dinov3_unfreeze_n
from ..model.siglip2 import SigLIP2Classifier
from ..model.cradiov4 import CRADIOv4Classifier
from ..model.cradiov4 import freeze_backbone as _cradiov4_freeze
from ..model.cradiov4 import unfreeze_backbone as _cradiov4_unfreeze
from ..model.cradiov4 import unfreeze_last_n_blocks as _cradiov4_unfreeze_n


def freeze_backbone(model):
    """Dispatch freeze to correct backbone implementation."""
    if isinstance(model, CRADIOv4Classifier):
        _cradiov4_freeze(model)
    else:
        _dinov3_freeze(model)


def unfreeze_backbone(model):
    """Dispatch unfreeze to correct backbone implementation."""
    if isinstance(model, CRADIOv4Classifier):
        _cradiov4_unfreeze(model)
    else:
        _dinov3_unfreeze(model)


def unfreeze_last_n_blocks(model, n: int):
    """Dispatch unfreeze_last_n to correct backbone implementation."""
    if isinstance(model, CRADIOv4Classifier):
        _cradiov4_unfreeze_n(model, n)
    else:
        _dinov3_unfreeze_n(model, n)
from ..model.soup import greedy_soup_peft, uniform_soup_peft
from ..model.ema import EMACallback
from .metrics import compute_metrics, _softmax
from .trainer_factory import build_trainer
from .evaluator import Evaluator
from .calibration import DomainAwareCalibrator


def _save_versions(run_dir: Path):
    """Save library versions for reproducibility."""
    import transformers
    import peft
    import datasets

    versions = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "datasets": datasets.__version__,
    }

    with open(run_dir / "versions.json", "w") as f:
        json.dump(versions, f, indent=2)


def _capture_head_state(model) -> dict:
    """Capture head-only state so LP warmup can seed a fresh Stage 1 model."""
    state = {"classifier": model.classifier.state_dict()}
    if hasattr(model, "siglip_proj") and model.siglip_proj is not None:
        state["siglip_proj"] = model.siglip_proj.state_dict()
    if hasattr(model, "dinov3_proj") and model.dinov3_proj is not None:
        state["dinov3_proj"] = model.dinov3_proj.state_dict()
    if hasattr(model, "branch_gate") and model.branch_gate is not None:
        state["branch_gate"] = model.branch_gate.detach().cpu().clone()
    return state


def _load_head_state(model, state: dict) -> None:
    """Load head-only warmup state into a fresh model."""
    if "classifier" in state:
        model.classifier.load_state_dict(state["classifier"], strict=True)
    if "siglip_proj" in state and hasattr(model, "siglip_proj") and model.siglip_proj is not None:
        model.siglip_proj.load_state_dict(state["siglip_proj"], strict=True)
    if "dinov3_proj" in state and hasattr(model, "dinov3_proj") and model.dinov3_proj is not None:
        model.dinov3_proj.load_state_dict(state["dinov3_proj"], strict=True)
    if "branch_gate" in state and hasattr(model, "branch_gate") and model.branch_gate is not None:
        model.branch_gate.data.copy_(state["branch_gate"].to(model.branch_gate.device, dtype=model.branch_gate.dtype))


def _process_rss_mb() -> float | None:
    """Read process RSS in MB from /proc for lightweight telemetry."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def _log_memory_snapshot(run_dir: Path, stage: str, label: str) -> None:
    """Append CPU/GPU memory telemetry to the run directory."""
    payload = {
        "time_unix": time.time(),
        "pid": os.getpid(),
        "stage": stage,
        "label": label,
        "rss_mb": _process_rss_mb(),
        "cuda_allocated_mb": None,
        "cuda_reserved_mb": None,
        "cuda_max_allocated_mb": None,
    }
    if torch.cuda.is_available():
        payload["cuda_allocated_mb"] = round(torch.cuda.memory_allocated() / (1024**2), 2)
        payload["cuda_reserved_mb"] = round(torch.cuda.memory_reserved() / (1024**2), 2)
        payload["cuda_max_allocated_mb"] = round(torch.cuda.max_memory_allocated() / (1024**2), 2)

    with open(run_dir / "memory_telemetry.jsonl", "a") as f:
        f.write(json.dumps(payload) + "\n")

    print(
        f"[Memory][{stage}:{label}] rss={payload['rss_mb']}MB "
        f"cuda_alloc={payload['cuda_allocated_mb']}MB "
        f"cuda_reserved={payload['cuda_reserved_mb']}MB"
    )


def _check_lp_passed(metrics: dict, min_mcc: float = 0.10, max_loss: float = 5.0) -> bool:
    """Loose LP gate that only catches obvious head divergence."""
    mcc = metrics.get("eval_mcc")
    loss = metrics.get("eval_loss")
    if mcc is None or loss is None:
        print("[LP Gate] FAIL: missing eval_mcc or eval_loss in LP metrics.")
        return False
    if mcc < min_mcc:
        print(f"[LP Gate] FAIL: eval_mcc={mcc:.4f} < {min_mcc:.2f}.")
        return False
    if loss > max_loss:
        print(f"[LP Gate] FAIL: eval_loss={loss:.4f} > {max_loss:.2f}.")
        return False
    print(f"[LP Gate] PASS: eval_mcc={mcc:.4f}, eval_loss={loss:.4f}")
    return True


def _check_disk_for_stage2(run_dir: Path, config: TrainConfig) -> None:
    """Fail fast if Stage 2 soup is likely to exhaust disk."""
    if config.soup_strategy == "none":
        return

    backbone_key = config.backbone_type
    model_gb = {
        "dinov3": 3.5,
        "cradiov4": 3.5,
        "siglip2": 1.8,
    }.get(backbone_key, 3.5)
    peak_gb = (config.save_top_k + 1) * model_gb
    needed_gb = peak_gb + 5.0
    free_gb = shutil.disk_usage(run_dir).free / (1024**3)
    print(
        f"[DiskPreflight] backbone={backbone_key}, save_top_k={config.save_top_k}, "
        f"peak_need={needed_gb:.1f}GB, free={free_gb:.1f}GB"
    )
    if free_gb < needed_gb:
        raise RuntimeError(
            f"Disk preflight failed for Stage 2 soup: need ~{needed_gb:.1f}GB, "
            f"only {free_gb:.1f}GB free under {run_dir}."
        )


def _checkpoint_has_any_weights(ckpt_path: Path, expect_peft: bool) -> bool:
    """Accept only checkpoint weight formats appropriate for the stage."""
    if expect_peft:
        if not (ckpt_path / "adapter_config.json").exists():
            return False
        peft_weight_files = ["adapter_model.safetensors", "adapter_model.bin"]
        return any((ckpt_path / fname).exists() and (ckpt_path / fname).stat().st_size > 1024 for fname in peft_weight_files)

    direct_weight_files = ["model.safetensors", "pytorch_model.bin"]
    if any((ckpt_path / fname).exists() and (ckpt_path / fname).stat().st_size > 1024 for fname in direct_weight_files):
        return True
    sharded_patterns = ["model-*-of-*.safetensors", "pytorch_model-*-of-*.bin"]
    for pattern in sharded_patterns:
        matches = [p for p in ckpt_path.glob(pattern) if p.stat().st_size > 1024]
        if matches:
            return True
    return False


def _is_valid_checkpoint(ckpt_path: Path, expect_peft: bool = False) -> bool:
    """Return True only for checkpoints that are plausibly resumable."""
    required_files = ["trainer_state.json", "optimizer.pt"]
    for fname in required_files:
        if not (ckpt_path / fname).exists():
            print(f"[CheckpointValidation] Missing {fname} in {ckpt_path.name} — skip")
            return False
    if not _checkpoint_has_any_weights(ckpt_path, expect_peft=expect_peft):
        print(f"[CheckpointValidation] No valid weight file in {ckpt_path.name} — skip")
        return False
    return True


def _find_latest_checkpoint(run_dir: Path, expect_peft: bool = False) -> str | None:
    """Find the latest valid checkpoint-N directory for resume."""
    ckpts = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]), reverse=True)
    for ckpt in ckpts:
        if _is_valid_checkpoint(ckpt, expect_peft=expect_peft):
            return str(ckpt)
        print(f"[CheckpointValidation] Skipping corrupt/incomplete checkpoint: {ckpt.name}")
    return None


def _check_smoke_passed(metrics: dict, config: TrainConfig, model) -> bool:
    """Verify smoke test results."""
    checks = [
        (metrics.get("eval_loss", 99) < 10, "Loss exploded"),
        ("eval_mcc" in metrics, "MCC metric missing"),
        ("eval_balanced_accuracy" in metrics, "balanced_accuracy missing"),
        (isinstance(model, (DINOv3Classifier, SigLIP2Classifier, CRADIOv4Classifier)), "Model is not a supported classifier"),
        (hasattr(model, "backbone"), "Model missing backbone"),
        (hasattr(model, "classifier"), "Model missing classifier"),
        (any(p.requires_grad for p in model.classifier.parameters()), "Classifier head not trainable"),
        (config.num_labels == 2, "Wrong num_labels"),
        (config.loss_type in ("focal", "asl", "ce", "weighted_ce", "poly"), "Unknown loss_type"),
    ]

    for passed, msg in checks:
        if not passed:
            print(f"SMOKE CHECK FAILED: {msg}")
            return False

    return True


def _assert_peft_trainability(model, run_dir: Path, stage: str) -> None:
    """Fail fast if a PEFT stage has no trainable LoRA tensors."""
    backbone = getattr(model, "backbone", model)
    trainable_lora = []
    frozen_lora = []

    for name, param in backbone.named_parameters():
        if "lora_A" in name or "lora_B" in name or "lora_magnitude_vector" in name:
            if param.requires_grad:
                trainable_lora.append(name)
            else:
                frozen_lora.append(name)

    summary = {
        "stage": stage,
        "trainable_lora_tensors": len(trainable_lora),
        "frozen_lora_tensors": len(frozen_lora),
        "first_trainable": trainable_lora[:5],
        "first_frozen": frozen_lora[:5],
        "hook_target": getattr(model, "_input_grad_hook_target", None),
        "active_backend": getattr(model, "_active_backend", None),
        "active_adaptor_names": getattr(model, "_active_adaptor_names", None),
        "feature_mode": getattr(model, "feature_mode", None),
        "summary_dim": getattr(model, "_summary_dim", None),
        "dual_feature_dims": getattr(model, "_dual_feature_dims", None),
    }
    with open(run_dir / f"peft_preflight_{stage}.json", "w") as f:
        json.dump(summary, f, indent=2)

    if not trainable_lora:
        raise RuntimeError(
            f"PEFT preflight failed for stage '{stage}': no trainable LoRA tensors found. "
            f"Frozen examples: {frozen_lora[:3]}"
        )


def _save_full_model(model, path: Path) -> None:
    """Save full model state (backbone + classifier) after merge."""
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "full_model.pt")
    print(f"Saved full model to {path}")


def _load_full_model(model, path: Path) -> None:
    """Load full model state (backbone + classifier)."""
    state = torch.load(path / "full_model.pt", weights_only=True)
    model.load_state_dict(state)
    print(f"Loaded full model from {path}")


def train(config: TrainConfig, smoke_test_only: bool = False):
    """Run full training pipeline with resume support.

    Automatically resumes from the latest checkpoint if training was
    interrupted. Smoke test is skipped if it already passed (sentinel file).
    """
    run_dir = Path(config.output_root) / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save resolved config
    with open(run_dir / "config_resolved.json", "w") as f:
        json.dump(dataclasses.asdict(config), f, indent=2)

    _save_versions(run_dir)

    print(f"=== Run: {config.run_name} ===")
    print(f"Output directory: {run_dir}")
    _log_memory_snapshot(run_dir, "run", "start")

    # === Load data ===
    print("Loading dataset...")
    ds = load_natix(config)
    ds = ds.map(tag_domain)  # required for per-domain calibration metrics

    splits_info = {
        "train": len(ds["train"]),
        "val_model": len(ds["val_model"]),
        "val_calib": len(ds["val_calib"]),
    }
    if "test" in ds and len(ds["test"]) > 0:
        splits_info["test"] = len(ds["test"])
    print(f"Dataset splits: {splits_info}")

    # === Build model ===
    print("Building model...")
    processor, model = build_model(config)
    _log_memory_snapshot(run_dir, "model_init", "post_build")

    # === Build transforms ===
    size = config.image_size
    train_tf = build_train_transform(processor.image_mean, processor.image_std, size, config)
    eval_tf = build_eval_transform(processor.image_mean, processor.image_std, size, config)

    # Print augmentation summary for verification
    print(f"Train augmentations: {get_transform_summary(train_tf)}")

    # Apply transforms
    ds["train"] = ds["train"].with_transform(make_transform_fn(train_tf, "train"))
    ds["val_model"] = ds["val_model"].with_transform(make_transform_fn(eval_tf, "val"))
    ds["val_calib"] = ds["val_calib"].with_transform(make_transform_fn(eval_tf, "val"))
    if "test" in ds and len(ds["test"]) > 0:
        ds["test"] = ds["test"].with_transform(make_transform_fn(eval_tf, "test"))

    # Strip non-tensor columns to prevent GPU transfer warnings and speed up loading.
    # Keep "domain" in val_calib — needed for DomainAwareCalibrator.
    _text_cols = ["description", "road_type", "travel_alteration", "source"]
    for _split_name in ["train", "val_model"]:
        _drop = [c for c in _text_cols if c in ds[_split_name].column_names]
        if _drop:
            ds[_split_name] = ds[_split_name].remove_columns(_drop)
    # val_calib: strip text but keep "domain" for calibration
    _drop_calib = [c for c in _text_cols if c in ds["val_calib"].column_names]
    if _drop_calib:
        ds["val_calib"] = ds["val_calib"].remove_columns(_drop_calib)
    if "test" in ds and len(ds["test"]) > 0:
        _drop_test = [c for c in _text_cols if c in ds["test"].column_names]
        if _drop_test:
            ds["test"] = ds["test"].remove_columns(_drop_test)

    # === Stage 0: Smoke Test (skip if already passed) ===
    smoke_sentinel = run_dir / "smoke_passed.json"

    if config.epochs_smoke > 0 and not smoke_sentinel.exists():
        print("\n=== Stage 0: Smoke Test ===")

        smoke_model = apply_adapter(model, config) if config.adapter_method != "none" else model
        if config.adapter_method != "none":
            _assert_peft_trainability(smoke_model, run_dir, "smoke")

        smoke_config = dataclasses.replace(
            config,
            epochs_peft=config.epochs_smoke,
            torch_compile=False,
            gradient_checkpointing=False,
            run_name=f"{config.run_name}_smoke",
        )

        trainer = build_trainer(smoke_model, smoke_config, ds["train"], ds["val_model"], compute_metrics, stage="smoke")
        trainer.train()

        smoke_metrics = trainer.evaluate(eval_dataset=ds["val_model"])

        if not _check_smoke_passed(smoke_metrics, config, smoke_model):
            raise RuntimeError("Smoke test failed - aborting")

        # Write sentinel so we never re-run smoke
        with open(smoke_sentinel, "w") as f:
            json.dump({"passed": True, "metrics": smoke_metrics}, f, indent=2)

        print("Smoke test passed!")
        _log_memory_snapshot(run_dir, "smoke", "post_eval")
        # Release smoke-stage allocations before building a fresh Stage 1 model.
        del smoke_metrics
        del trainer
        del smoke_model
        del model
        del processor
        del smoke_config
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if smoke_test_only:
            return

        # Clean up smoke artifacts
        import shutil

        smoke_dir = run_dir.parent / f"{config.run_name}_smoke"
        if smoke_dir.exists():
            shutil.rmtree(smoke_dir)

    elif config.epochs_smoke > 0 and smoke_sentinel.exists():
        print("Smoke test already passed — skipping.")
        if smoke_test_only:
            return

    # === Stage LP: Head-only linear probe warmup (optional) ===
    lp_sentinel = run_dir / "lp_complete.json"
    lp_head_path = run_dir / "lp_head_state.pt"

    if config.epochs_lp > 0 and not lp_sentinel.exists():
        print("\n=== Stage LP: Head-Only Warmup ===")
        _log_memory_snapshot(run_dir, "lp", "pre_build")

        processor, lp_model = build_model(config)
        _log_memory_snapshot(run_dir, "lp", "post_build")
        freeze_backbone(lp_model)

        lp_config = dataclasses.replace(config, run_name=f"{config.run_name}_lp")
        lp_trainer = build_trainer(lp_model, lp_config, ds["train"], ds["val_model"], compute_metrics, stage="lp")
        _log_memory_snapshot(run_dir, "lp", "pre_train")
        lp_trainer.train()
        lp_metrics = lp_trainer.evaluate(eval_dataset=ds["val_model"])
        _log_memory_snapshot(run_dir, "lp", "post_eval")
        if not _check_lp_passed(lp_metrics):
            raise RuntimeError("LP warmup failed sanity gate. Aborting before Stage 1.")

        torch.save(_capture_head_state(lp_model), lp_head_path)
        with open(run_dir / "val_metrics_lp.json", "w") as f:
            json.dump(lp_metrics, f, indent=2)
        with open(lp_sentinel, "w") as f:
            json.dump({"complete": True, "metrics": lp_metrics}, f, indent=2)

        print(
            f"LP stage complete: "
            f"val_bal_acc={lp_metrics.get('eval_balanced_accuracy', 'N/A'):.4f}, "
            f"val_mcc={lp_metrics.get('eval_mcc', 'N/A'):.4f}"
        )

        del lp_metrics
        del lp_trainer
        del lp_model
        del processor
        del lp_config
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _log_memory_snapshot(run_dir, "lp", "post_cleanup")
    elif config.epochs_lp > 0 and lp_sentinel.exists():
        print("LP stage already complete — skipping.")

    # === Stage 1: PEFT Training (with auto-resume) ===
    stage1_sentinel = run_dir / "stage1_complete.json"

    if not stage1_sentinel.exists():
        print("\n=== Stage 1: PEFT Training ===")
        _log_memory_snapshot(run_dir, "stage1", "pre_build")

        processor, model = build_model(config)  # Fresh model
        _log_memory_snapshot(run_dir, "stage1", "post_build")
        if lp_head_path.exists():
            _load_head_state(model, torch.load(lp_head_path, weights_only=True))
            print(f"Loaded LP head warmup from {lp_head_path}")
        if config.adapter_method != "none":
            model = apply_adapter(model, config)
            _assert_peft_trainability(model, run_dir, "stage1")
        # else: full fine-tune — backbone stays unfrozen, all params train

        # EVA LoRA: Data-driven SVD initialization (fast 512-sample subset mode)
        # Uses adapters.py wrapper — the correct, deduplicated implementation.
        # 512 samples is enough for SVD convergence (EVA paper: ~256-512 samples).
        # num_workers=4 + batch_size*4 → ~10-15 min instead of 7.5 hours.
        if config.adapter_method == "lora" and getattr(config, "init_lora_weights", None) == "eva":
            try:
                from ..model.adapters import initialize_lora_eva_weights as run_eva
                import random
                from torch.utils.data import Subset

                print("Initializing EVA LoRA weights (fast 512-sample mode)...")

                eva_n = min(512, len(ds["train"]))
                eva_idx = random.sample(range(len(ds["train"])), eva_n)
                eva_subset = Subset(ds["train"], eva_idx)

                eva_loader = DataLoader(
                    eva_subset,
                    batch_size=config.batch_size * 4,
                    shuffle=False,
                    num_workers=4,
                    pin_memory=True,
                )

                run_eva(model, eva_loader, config)
                _log_memory_snapshot(run_dir, "stage1", "post_eva_init")
                print("EVA initialization complete")

            except Exception as e:
                print(f"EVA initialization failed (continuing with default): {e}")

        trainer = build_trainer(model, config, ds["train"], ds["val_model"], compute_metrics, stage="peft")
        _log_memory_snapshot(run_dir, "stage1", "pre_train")

        resume_ckpt = _find_latest_checkpoint(run_dir, expect_peft=(config.adapter_method != "none"))
        if resume_ckpt:
            print(f"Resuming from {resume_ckpt}")
        else:
            print("Starting training from scratch...")
        trainer.train(resume_from_checkpoint=resume_ckpt)

        if config.adapter_method != "none":
            _log_memory_snapshot(run_dir, "stage1", "pre_save")
            save_peft_model(model, str(run_dir / "stage1_best"))
            print(f"PEFT model saved to {run_dir / 'stage1_best'}")
        else:
            _log_memory_snapshot(run_dir, "stage1", "pre_save")
            _save_full_model(model, run_dir / "stage1_best")
            print(f"Full FT model saved to {run_dir / 'stage1_best'}")
        _log_memory_snapshot(run_dir, "stage1", "post_save")

        val_metrics = trainer.evaluate(eval_dataset=ds["val_model"])
        _log_memory_snapshot(run_dir, "stage1", "post_eval")
        with open(run_dir / "val_metrics_stage1.json", "w") as f:
            json.dump(val_metrics, f, indent=2)

        with open(stage1_sentinel, "w") as f:
            json.dump({"complete": True, "metrics": val_metrics}, f, indent=2)

        print(
            f"Stage 1 complete: "
            f"val_bal_acc={val_metrics.get('eval_balanced_accuracy', 'N/A'):.4f}, "
            f"val_mcc={val_metrics.get('eval_mcc', 'N/A'):.4f}"
        )
    else:
        # Stage 1 done — load fresh model (no apply_adapter to avoid double wrap)
        print("Stage 1 already complete — loading saved model.")
        _log_memory_snapshot(run_dir, "stage1", "reload")
        processor, model = build_model(config)
        need_stage2 = config.epochs_partial > 0 and config.unfreeze_last_n != 0
        if config.adapter_method != "none":
            # Keep PEFT wrapper if Stage 2 needs to train; merge otherwise
            model = load_peft_model(model, str(run_dir / "stage1_best"), merge=not need_stage2)
        else:
            _load_full_model(model, run_dir / "stage1_best")

    # === Stage 2: Partial Unfreeze (optional) ===
    stage2_sentinel = run_dir / "stage2_complete.json"
    stage2_soup_paths = []  # Collected by callback for post-Stage-2 soup

    if config.epochs_partial > 0 and config.unfreeze_last_n != 0 and not stage2_sentinel.exists():
        n_desc = "ALL" if config.unfreeze_last_n < 0 else f"last {config.unfreeze_last_n}"
        print(f"\n=== Stage 2: Unfreeze {n_desc} blocks ===")
        _log_memory_snapshot(run_dir, "stage2", "pre_unfreeze")

        _check_disk_for_stage2(run_dir, config)

        unfreeze_last_n_blocks(model, config.unfreeze_last_n)

        partial_config = dataclasses.replace(
            config,
            epochs_peft=config.epochs_partial,
            run_name=f"{config.run_name}_partial",
            torch_compile=False,  # compile crashes with unfrozen blocks + flash_attention
            mixing_mode="none",  # CutMix/MixUp destabilizes Stage 2 full FT (soft labels prevent sharp boundaries)
            use_heavy_aug=False,  # Lighter aug for Stage 2 — cleaner backbone gradients with only 6 unfrozen blocks
            crop_scale_min=0.75,  # Less aggressive crop during partial unfreeze
            # NOTE: Stage 2 intentionally uses cosine regardless of config.lr_scheduler.
            # WSD is for Stage 1 adapter-only training. Stage 2 activates unfrozen
            # backbone blocks and needs a smoother decay than WSD's sharp cooldown.
            # The *_lpft_wsd experiment name refers to WSD in Stage 1 only.
            lr_scheduler="cosine",
        )

        partial_dir = Path(config.output_root) / f"{config.run_name}_partial"
        partial_dir.mkdir(parents=True, exist_ok=True)

        trainer = build_trainer(model, partial_config, ds["train"], ds["val_model"], compute_metrics, stage="partial")
        _log_memory_snapshot(run_dir, "stage2", "pre_train")

        # Stage 2 soup: save full_model.pt at each eval, keep top-K by MCC
        if config.soup_strategy != "none":
            from transformers import TrainerCallback as _TrainerCallback
            import shutil

            class _Stage2SoupSaver(_TrainerCallback):
                """Save full_model.pt at each eval for post-Stage-2 soup."""
                def __init__(self, _model, soup_dir, keep_top_k=5):
                    self._model = _model
                    self.soup_dir = Path(soup_dir)
                    self.soup_dir.mkdir(parents=True, exist_ok=True)
                    self.keep_top_k = keep_top_k
                    self.checkpoints = []  # list of (mcc, path)

                def on_evaluate(self, args, state, control, metrics=None, **kwargs):
                    mcc = (metrics or {}).get("eval_mcc", 0.0)
                    ep = int(round(state.epoch))
                    if ep % 2 != 0 and ep != int(round(args.num_train_epochs)):
                        return
                    ckpt_path = self.soup_dir / f"epoch_{ep:03d}"
                    _save_full_model(self._model, ckpt_path)
                    self.checkpoints.append((mcc, ckpt_path))
                    # Prune to top-K by MCC
                    self.checkpoints.sort(key=lambda x: x[0], reverse=True)
                    for _, old_path in self.checkpoints[self.keep_top_k:]:
                        shutil.rmtree(old_path, ignore_errors=True)
                    self.checkpoints = self.checkpoints[:self.keep_top_k]

                @property
                def saved_paths(self):
                    return [p for _, p in self.checkpoints]

            soup_saver = _Stage2SoupSaver(model, run_dir / "stage2_soup_ckpts", keep_top_k=config.save_top_k)
            trainer.add_callback(soup_saver)

        resume_ckpt = _find_latest_checkpoint(partial_dir, expect_peft=False)
        if resume_ckpt:
            print(f"Resuming Stage 2 from {resume_ckpt}")
        trainer.train(resume_from_checkpoint=resume_ckpt)

        # Merge adapters after Stage 2 training, then save full state
        # Guard: only merge if backbone is still a PEFT model (adapter_method="none" skips this)
        if hasattr(model.backbone, "merge_and_unload"):
            model.backbone = model.backbone.merge_and_unload()

        # Stage 2 full-model soup (was silently skipped before this fix)
        if config.soup_strategy != "none" and len(soup_saver.saved_paths) >= 2:
            from ..model.soup import uniform_soup_full
            stage2_soup_paths = soup_saver.saved_paths
            print(f"\n=== Stage 2 Model Soup (uniform, {len(stage2_soup_paths)} checkpoints) ===")
            try:
                uniform_soup_full(model, stage2_soup_paths)
                _log_memory_snapshot(run_dir, "soup", "post_stage2_soup")
            except Exception as e:
                print(f"Stage 2 soup failed (continuing without): {e}")

        _save_full_model(model, run_dir / "stage2_partial")
        _log_memory_snapshot(run_dir, "stage2", "post_full_model_save")

        val_metrics = trainer.evaluate(eval_dataset=ds["val_model"])
        _log_memory_snapshot(run_dir, "stage2", "post_eval")
        with open(run_dir / "val_metrics_stage2.json", "w") as f:
            json.dump(val_metrics, f, indent=2)

        with open(stage2_sentinel, "w") as f:
            json.dump({"complete": True, "metrics": val_metrics}, f, indent=2)

        print(f"Stage 2 complete: val_bal_acc={val_metrics.get('eval_balanced_accuracy', 'N/A'):.4f}")

    elif config.epochs_partial > 0 and stage2_sentinel.exists():
        print("Stage 2 already complete — loading saved model.")
        processor, model = build_model(config)
        _load_full_model(model, run_dir / "stage2_partial")

    # === Model Soup (Stage 1 PEFT soup — only when Stage 2 was skipped) ===
    ran_stage2 = config.epochs_partial > 0 and config.unfreeze_last_n != 0
    if config.soup_strategy != "none" and not ran_stage2:
        print(f"\n=== Model Soup ({config.soup_strategy}) ===")

        # Find checkpoints that have our PEFT save format
        ckpt_dirs = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        # Filter to only checkpoints with backbone_adapter/
        ckpt_dirs = [str(p) for p in ckpt_dirs if (p / "backbone_adapter").exists()]

        if len(ckpt_dirs) >= 2:
            try:
                if config.soup_strategy == "greedy":
                    device = next(model.parameters()).device

                    @torch.no_grad()
                    def val_fn(m):
                        m.eval()
                        m.to(device)
                        evaluator = Evaluator(m, processor, config)
                        logits, labels, _ = evaluator.collect_logits(ds["val_model"])
                        probs = _softmax(logits)[:, 1]
                        best_reward = -float("inf")
                        for t in np.arange(0.3, 0.7, 0.01):
                            preds = (probs > t).astype(int)
                            tp = int(((preds == 1) & (labels == 1)).sum())
                            fp = int(((preds == 1) & (labels == 0)).sum())
                            reward = tp - 0.5 * fp
                            if reward > best_reward:
                                best_reward = reward
                        return best_reward

                    included = greedy_soup_peft(model, ckpt_dirs, val_fn)
                    print(f"Greedy soup: {len(included)}/{len(ckpt_dirs)} checkpoints")

                else:  # uniform
                    uniform_soup_peft(model, ckpt_dirs)
                    print(f"Uniform soup: {len(ckpt_dirs)} checkpoints")
                _log_memory_snapshot(run_dir, "soup", "post_soup")

                soup_dir = run_dir / "soup"
                soup_dir.mkdir(exist_ok=True)
                save_peft_model(model, str(soup_dir))

            except Exception as e:
                print(f"Model soup failed (continuing without): {e}")
        else:
            print(f"Not enough PEFT checkpoints for soup ({len(ckpt_dirs)} found)")

    # === Calibration (on val_calib, NOT val_model) ===
    # IMPORTANT: Calibration runs AFTER soup so it fits on the final model's probabilities.
    calibrator = None
    if config.use_calibration:
        cal_method = getattr(config, "calibration_method", "domain_aware")
        print(f"\n=== Fitting Calibrator ({cal_method}) ===")

        if cal_method in ("enhanced", "temperature"):
            from .calibration import EnhancedCalibrator

            calibrator = EnhancedCalibrator(
                use_venn_abers=True,
                use_beta=True,
                use_platt=True,
                use_atscp=True,
                confidence_level=0.95,
            )
        elif cal_method == "domain_aware":
            calibrator = DomainAwareCalibrator(
                confidence_level=0.95,
                use_venn_abers=True,
                use_beta=True,
                use_platt=True,
                use_atscp=True,
            )
        else:
            calibrator = DomainAwareCalibrator(
                confidence_level=0.95,
                use_venn_abers=True,
                use_beta=True,
                use_platt=True,
                use_atscp=True,
            )

        evaluator = Evaluator(model, processor, config, calibrator=calibrator)

        # Collect logits on calibration set
        cal_logits, cal_labels, cal_domains = evaluator.collect_logits(ds["val_calib"])
        cal_probs = _softmax(cal_logits)[:, 1]

        # Fit calibrator (EnhancedCalibrator doesn't take domains)
        if cal_method in ("enhanced", "temperature"):
            calibrator.fit(cal_probs, cal_labels, logits=cal_logits)
        else:
            calibrator.fit(cal_probs, cal_labels, cal_domains, logits=cal_logits)

        # Save calibrator
        import pickle

        with open(run_dir / "calibrator.pkl", "wb") as f:
            pickle.dump(calibrator, f)

        # Run eval matrix to select best calibration policy
        eval_results = evaluator.run_eval_matrix(ds["val_calib"], str(run_dir))

        # Save threshold
        best_threshold = eval_results.get("cal_no_tta", eval_results["raw_no_tta"])["threshold"]

        with open(run_dir / "threshold.json", "w") as f:
            json.dump({"threshold": best_threshold}, f)

        print(f"Calibration complete. Best threshold: {best_threshold:.3f}")

    # === Final Test Evaluation (uses Evaluator._eval_at for consistency) ===
    if "test" in ds and len(ds["test"]) > 0:
        print("\n=== Final Test Evaluation ===")

        test_evaluator = Evaluator(model, processor, config, calibrator=calibrator)
        test_logits, test_labels, test_domains = test_evaluator.collect_logits(ds["test"])
        test_probs = _softmax(test_logits)[:, 1]

        test_metrics = test_evaluator._eval_at(test_probs, test_labels, test_domains, "test")

        with open(run_dir / "test_metrics.json", "w") as f:
            json.dump({k: v for k, v in test_metrics.items() if k != "slices"}, f, indent=2)

        print(
            f"Test: acc={test_metrics['accuracy']:.4f}, "
            f"mcc={test_metrics['mcc']:.4f}, "
            f"natix_acc={test_metrics['natix_accuracy']:.4f}, "
            f"natix_mcc={test_metrics['natix_mcc']:.4f}, "
            f"natix_reward={test_metrics['natix_reward_approx']:.4f}"
        )
    else:
        print("\n=== No test split — skipping final evaluation ===")

    print(f"\n=== All artifacts saved to {run_dir} ===")


def evaluate_run(run_dir: str, split: str = "test"):
    """Evaluate an existing run.

    Args:
        run_dir: Path to run directory
        split: Which split to evaluate ('test', 'val_model', 'val_calib')
    """
    run_dir = Path(run_dir)

    # Load config
    with open(run_dir / "config_resolved.json") as f:
        config_dict = json.load(f)
    config = TrainConfig(**config_dict)

    # Load model
    processor, model = build_model(config)

    # Load best available checkpoint — Stage2 > Soup > Stage1
    stage2_sentinel = run_dir / "stage2_complete.json"
    stage2_path = run_dir / "stage2_partial" / "full_model.pt"
    if stage2_sentinel.exists():
        if not stage2_path.exists():
            raise FileNotFoundError(
                f"Stage 2 sentinel exists but artifact is missing: {stage2_path}. "
                "Do not silently fall back to Stage 1 artifacts."
            )
        print(f"Loading Stage 2 merged model from {stage2_path}")
        _load_full_model(model, run_dir / "stage2_partial")
    elif stage2_path.exists():
        print(f"Loading Stage 2 merged model from {stage2_path}")
        _load_full_model(model, run_dir / "stage2_partial")
    elif (run_dir / "soup").exists():
        print(f"Loading soup model")
        model = load_peft_model(model, str(run_dir / "soup"))
    elif (run_dir / "stage1_best").exists():
        print(f"Loading Stage 1 model")
        if (run_dir / "stage1_best" / "backbone_adapter" / "adapter_config.json").exists():
            model = load_peft_model(model, str(run_dir / "stage1_best"))
        else:
            _load_full_model(model, run_dir / "stage1_best")
    else:
        raise FileNotFoundError(f"No saved model found in {run_dir}")

    # Load data
    ds = load_natix(config)
    ds = ds.map(tag_domain)

    # Apply transforms
    size = config.image_size
    eval_tf = build_eval_transform(processor.image_mean, processor.image_std, size, config)
    ds["val_model"] = ds["val_model"].with_transform(make_transform_fn(eval_tf, "val"))
    ds["val_calib"] = ds["val_calib"].with_transform(make_transform_fn(eval_tf, "val"))
    if "test" in ds and len(ds["test"]) > 0:
        ds["test"] = ds["test"].with_transform(make_transform_fn(eval_tf, "test"))

    # Load calibrator if available
    calibrator = None
    cal_path = run_dir / "calibrator.pkl"
    if cal_path.exists():
        import pickle

        with open(cal_path, "rb") as f:
            calibrator = pickle.load(f)

    # Evaluate
    evaluator = Evaluator(model, processor, config, calibrator=calibrator)

    if split in ds:
        metrics = evaluator.evaluate_split(ds[split], split, str(run_dir))
        print(f"{split} metrics:")
        print(json.dumps(metrics, indent=2))
    else:
        print(f"Unknown split: {split}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Roadwork Classifier Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train an experiment
  python -m roadwork_classifier.train.run train --experiment dinov3_lora_baseline
  
  # Smoke test
  python -m roadwork_classifier.train.run smoke --experiment dinov3_lora_baseline
  
  # Evaluate existing run
  python -m roadwork_classifier.train.run eval --run runs/dinov3_lora_baseline
        """,
    )

    parser.add_argument(
        "action",
        choices=["train", "eval", "smoke"],
        help="Action to perform",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="dinov3_lora_baseline",
        help="Experiment name from config/experiments.py",
    )
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        help="Run directory for eval action",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val_model", "val_calib", "test"],
        help="Split to evaluate",
    )

    args = parser.parse_args()

    if args.action == "train":
        config = get_experiment(args.experiment)
        train(config)

    elif args.action == "smoke":
        config = get_experiment(args.experiment)
        train(config, smoke_test_only=True)

    elif args.action == "eval":
        if args.run is None:
            # Default to runs/{experiment}
            args.run = f"runs/{args.experiment}"
        evaluate_run(args.run, args.split)


if __name__ == "__main__":
    main()
