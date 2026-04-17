"""Checkpoint and proof helpers."""

from __future__ import annotations

import json
from pathlib import Path


def latest_valid_checkpoint(stage_dir: Path) -> Path | None:
    checkpoints = sorted(stage_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True)
    for checkpoint in checkpoints:
        optimizer_exists = (
            (checkpoint / "optimizer.pt").exists()
            or (checkpoint / "optimizer.bin").exists()
            or any(checkpoint.glob("optimizer_*.bin"))
        )
        if (checkpoint / "trainer_state.json").exists() and optimizer_exists:
            return checkpoint
    return None


def write_peft_proof(
    path: Path,
    model,
    stage: str,
    *,
    optimizer=None,
    compile_enabled: bool = False,
    gradient_checkpointing: bool = False,
    target_modules: list[str] | None = None,
) -> Path:
    trainable_lora = []
    frozen_lora = []
    all_trainable = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            all_trainable += int(param.numel())
        if "lora_" in name or "lora_magnitude_vector" in name:
            bucket = trainable_lora if param.requires_grad else frozen_lora
            bucket.append({"name": name, "numel": int(param.numel())})

    optimizer_names: list[str] = []
    if optimizer is not None:
        param_to_name = {id(param): name for name, param in model.named_parameters()}
        for group in optimizer.param_groups:
            for param in group["params"]:
                name = param_to_name.get(id(param))
                if name is not None and ("lora_" in name or "lora_magnitude_vector" in name):
                    optimizer_names.append(name)

    payload = {
        "stage": stage,
        "trainable_lora_tensors": len(trainable_lora),
        "frozen_lora_tensors": len(frozen_lora),
        "trainable_lora_params": sum(item["numel"] for item in trainable_lora),
        "optimizer_lora_tensors": len(optimizer_names),
        "optimizer_lora_names": optimizer_names,
        "all_trainable_params": all_trainable,
        "target_modules": target_modules or [],
        "gradient_checkpointing": gradient_checkpointing,
        "torch_compile": compile_enabled,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    if payload["trainable_lora_tensors"] <= 0:
        raise RuntimeError(f"[PEFT Proof] No trainable LoRA tensors for stage={stage}")
    if optimizer is not None and payload["optimizer_lora_tensors"] <= 0:
        raise RuntimeError(f"[PEFT Proof] No optimizer-covered LoRA tensors for stage={stage}")
    return path
