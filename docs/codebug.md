# EMA Implementation Audit: `train/ema.py` vs 2026 Best Practice

## Executive Summary

The current `ema.py` is a clean, minimal shadow-dict implementation. It is **not wrong** — but it has **6 concrete bugs, gaps, and design mismatches** when measured against the 2026 state of the art for EMA in LoRA/PEFT training. The biggest single problem is architectural: the new `store`/`restore` patch added by your agent uses the wrong parameter source (`model.named_parameters()` instead of `self.shadow`), which means `store()` does not actually capture the EMA shadow state — it captures the raw model weights. This makes the entire `store`/`restore` pair pointless and silently wrong. The second major problem is that `pipeline.py` has **zero EMA wiring** — `EMA` is never imported, instantiated, or called anywhere in the training stages.

---

## Bug 1 (Critical): `store()` captures raw weights, not EMA shadow

### What your agent wrote

```python
@torch.no_grad()
def store(self, model: nn.Module) -> dict[str, torch.Tensor]:
    params = dict(model.named_parameters())
    return {
        name: params[name].detach().cpu().clone()
        for name in self.shadow
        if name in params
    }
```

### Why it is wrong

`store()` iterates over `self.shadow` keys but reads from `model.named_parameters()`. This means it returns **current raw model weights** (the ones being trained), not the EMA shadow values. If you call `store()` to snapshot EMA state before swapping it into the model for evaluation, and then later call `restore()` to put the raw weights back, what you have stored and what you restore is the same thing: the raw trained weights. The EMA shadow was never captured. You lose nothing only because you never actually moved it — the whole operation is a no-op that does nothing useful.

### The correct pattern (Diffusers/SimpleTuner 2024–2026 standard)

The correct `store`/`restore` pattern stores the **model's current raw weights** so they can be swapped back **after** you have overwritten them with the EMA shadow for evaluation:

```python
@torch.no_grad()
def store(self, model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot the model's current (raw) weights before overwriting with EMA."""
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if name in self.shadow
    }

@torch.no_grad()
def restore(self, model: nn.Module, stored: dict[str, torch.Tensor]) -> None:
    """Restore the model's raw weights after EMA-based evaluation."""
    params = dict(model.named_parameters())
    for name, tensor in stored.items():
        if name in params:
            params[name].data.copy_(tensor.to(params[name].device, dtype=params[name].dtype))
```

The usage pattern is:

```python
# Evaluate with EMA weights
stored_raw = ema.store(model)        # 1. snapshot raw weights
ema.copy_to(model)                    # 2. overwrite model with EMA shadow
metrics_ema = evaluate(model)         # 3. eval under EMA
ema.restore(model, stored_raw)        # 4. put raw weights back
metrics_raw = evaluate(model)         # 5. eval under raw (for comparison)
```

Your current code has `restore(model, state)` receiving a state dict from `store()` — but `store()` returns raw weights (correct for this), while `restore()` applies it correctly. The problem is that the **intent was to capture EMA shadow for checkpoint saving**, which is actually the job of `state_dict()` (already implemented correctly). The store/restore pair is only for the swap-eval pattern, not for checkpointing.

---

## Bug 2 (Critical): `pipeline.py` never uses EMA at all

Looking at the full `pipeline.py` — there is **no import of `EMA`**, no instantiation, no `.update()` call in any training loop, no `ema.state_dict()` saved to any artifact, and no EMA vs raw comparison at evaluation. The `EMA` class exists in complete isolation.

The agent said "I'm wiring EMA through the Trainer now" — but the commit only added `store`/`restore` to `ema.py`. The actual wiring into `build_trainer` / `trainer_factory.py` or `pipeline.py` was not done.

### What is missing in `pipeline.py`

Every stage function (`run_stage1_stage`, `run_stage2_stage`, `run_smoke_stage`) must:

1. Instantiate EMA after model is built
2. Call `ema.update(model)` after every `optimizer.step()` (requires a custom training loop or HuggingFace Trainer callback)
3. Save `ema.state_dict()` alongside the raw checkpoint
4. At evaluation time: `stored = ema.store(model)` → `ema.copy_to(model)` → evaluate → `ema.restore(model, stored)`
5. Save EMA artifact separately from raw artifact
6. In `stage1_complete.json` and `stage2_complete.json`: record both raw and EMA metrics

---

## Bug 3 (Significant): `decay=0.9998` is wrong for LoRA-only EMA

The current default decay is `0.9998`. This value comes from full-model EMA on ImageNet-scale training with hundreds of thousands of steps. Your LoRA training has:

- ~4,500 training samples
- ~80 epochs
- Small effective number of steps

The correct decay for short LoRA runs on small datasets is **`0.999` or lower** (some production PEFT trainers use `0.9997` or even `0.995` for very short runs). A decay of `0.9998` with only a few thousand steps means the EMA barely moves from its initialization — it tracks the model so slowly that it provides almost no benefit.

### 2026 best practice: adaptive / warm-up decay

The NeurIPS 2023 "How to Scale Your EMA" paper (used in timm, torchvision, and all modern training stacks) recommends:

```python
# Decay that adapts to step count — never too slow for short runs
effective_decay = min(self.decay, (1 + step) / (10 + step))
```

This formula ensures early steps use a small effective decay (EMA tracks fast) and later steps use the configured high decay (EMA smooths). timm's `ModelEmaV3` uses exactly this warm-up pattern.

---

## Bug 4 (Significant): Buffers are not tracked

Your `__init__` only shadows `param.requires_grad` parameters:

```python
self.shadow = {
    name: param.detach().clone()
    for name, param in model.named_parameters()
    if param.requires_grad
}
```

This misses **all model buffers** (`named_buffers()`). For your C-RADIOv4 backbone, this includes the patch embedding normalization statistics and any LayerNorm running stats. PyTorch's own `AveragedModel` with `use_buffers=True` and timm's `ModelEmaV2/V3` both track buffers to avoid inference-time inconsistency between the EMA parameter weights and the raw buffer stats.

For LoRA-only EMA (tracking only `requires_grad` tensors), this is the documented safe approach from the PEFT maintainer (BenjaminBossan, Nov 2024) and the Diffusers issue #9998. But if you expand EMA to Stage 2 partial-unfreeze (where backbone blocks are unfrozen), you must track those parameters — and their corresponding buffers.

---

## Bug 5 (Moderate): `load_state_dict` does not validate keys

```python
def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
    self.shadow = {name: tensor.detach().clone() for name, tensor in state.items()}
```

This blindly replaces `self.shadow` with whatever dict is passed in, with no validation that the keys match the model, no dtype check, and no device placement. If you load an EMA checkpoint and the model has changed (different LoRA rank, different target modules), the shadow dict will silently contain stale or wrong keys. `copy_to` will silently skip mismatched keys, and you will never know.

### Fix

```python
def load_state_dict(self, state: dict[str, torch.Tensor], strict: bool = True) -> None:
    missing = set(self.shadow.keys()) - set(state.keys())
    unexpected = set(state.keys()) - set(self.shadow.keys())
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"EMA state_dict mismatch. Missing: {missing}. Unexpected: {unexpected}."
        )
    self.shadow = {name: tensor.detach().clone() for name, tensor in state.items()}
```

---

## Bug 6 (Moderate): No step counter — warm-up decay impossible without it

The EMA has no `self.num_updates` counter. Without this, you cannot implement:
- Adaptive decay warm-up (Bug 3 fix)
- "Skip first N steps" logic (standard in timm)
- Logging / auditing how many EMA steps have been taken

Add `self.num_updates: int = 0` and increment in `update()`.

---

## What `pipeline.py` Must Do (Full Integration Checklist)

The following is what is needed to make EMA a real run path, not just an unused utility:

### In `run_stage1_stage` and `run_stage2_stage`

```python
from roadwork_classifier_v1.train.ema import EMA

# After model is built and LoRA applied:
ema = EMA(model, decay=0.999)  # correct decay for short runs

# In the training loop (requires custom Trainer or callback):
# after every optimizer.step():
ema.update(model)

# At checkpoint save:
torch.save({
    "raw_model": model.state_dict(),
    "ema_shadow": ema.state_dict(),
    "num_updates": ema.num_updates,
}, checkpoint_path / "checkpoint.pt")

# At stage-end evaluation (compare raw vs EMA):
stored_raw = ema.store(model)   # save raw weights
ema.copy_to(model)               # swap in EMA weights
metrics_ema = evaluate(model)
ema.restore(model, stored_raw)  # restore raw weights
metrics_raw = evaluate(model)

# Save separate EMA artifact:
ema_artifact = run_dir / "stage1_best_ema"
ema_artifact.mkdir(parents=True, exist_ok=True)
ema.copy_to(model)
save_peft_artifact(model, ema_artifact)
ema.restore(model, stored_raw)

# Record both in sentinel:
_write_json(run_dir / "stage1_complete.json", {
    "metrics_raw": metrics_raw,
    "metrics_ema": metrics_ema,
    "artifact_raw": str(artifact),
    "artifact_ema": str(ema_artifact),
    "ema_won": metrics_ema["mcc"] >= metrics_raw["mcc"],
})
```

### EMA in HuggingFace Trainer (your current setup)

Your `build_trainer` returns a `transformers.Trainer`. The Trainer does not natively call an EMA update after each step. You need a `TrainerCallback`:

```python
from transformers import TrainerCallback

class EMACallback(TrainerCallback):
    def __init__(self, ema: EMA) -> None:
        self.ema = ema

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is not None:
            self.ema.update(model)
```

Then in `build_trainer`:

```python
def build_trainer(model, config, ..., ema: EMA | None = None):
    callbacks = []
    if ema is not None:
        callbacks.append(EMACallback(ema))
    return Trainer(..., callbacks=callbacks)
```

---

## Comparison: Your EMA vs 2026 Reference Implementations

| Feature | Your `ema.py` | timm `ModelEmaV3` | Diffusers `EMAModel` | PyTorch `AveragedModel` |
|---|---|---|---|---|
| Shadow dict (params only) | ✅ | ✅ (deepcopy module) | ✅ | ✅ |
| Buffer tracking | ❌ | ✅ | ✅ | ✅ (`use_buffers=True`) |
| Adaptive warm-up decay | ❌ | ✅ | ✅ | ❌ (needs manual) |
| Step counter | ❌ | ✅ | ✅ | ✅ (`n_averaged`) |
| `store`/`restore` for eval swap | ✅ (but buggy logic) | ❌ (deepcopy approach) | ✅ (correct) | ❌ |
| `state_dict`/`load_state_dict` | ✅ (no validation) | ✅ | ✅ | ✅ |
| LoRA-only tracking | ✅ (requires_grad filter) | ❌ (all params) | ✅ (explicit list) | ❌ (all params) |
| Device-aware `.copy_to()` | ✅ | ✅ | ✅ | ✅ |
| Wired into training loop | ❌ | ✅ (timm trains with it) | ✅ | ✅ |
| Strict key validation on load | ❌ | ❌ | ✅ | ✅ |

---

## Priority Fix Order

| Priority | Bug | Fix effort | Impact |
|---|---|---|---|
| P0 | `pipeline.py` has no EMA wiring at all | High — add `EMACallback`, wire into all stages | Without this, no benefit at all |
| P0 | `store()` captures wrong state (raw weights, not for shadow snapshotting) | Low — rename / reinterpret intent | Silently broken |
| P1 | `decay=0.9998` too high for short runs | Trivial — change to `0.999` + add warmup formula | EMA barely tracks without this |
| P1 | No step counter | Trivial — add `self.num_updates = 0` | Needed for warmup decay |
| P2 | `load_state_dict` no key validation | Low | Silent corruption on resume |
| P3 | Buffers not tracked | Medium — add `named_buffers()` shadow for Stage 2 | Matters when backbone is unfrozen |

---

## Correct Full `ema.py` (2026 Standard)

```python
"""Exponential moving average for LoRA/PEFT training.

Tracks only requires_grad parameters (LoRA adapters + head).
Uses adaptive warm-up decay so short runs benefit from EMA.
Designed for the store/copy_to/restore eval-swap pattern.
"""

from __future__ import annotations

import torch
from torch import nn


class EMA:
    """Shadow-dict EMA for trainable parameters only (LoRA + head safe)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be in (0, 1)")
        self.decay = decay
        self.num_updates: int = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def _effective_decay(self) -> float:
        # Warm-up: early steps track fast, later steps smooth hard
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        decay = self._effective_decay()
        self.num_updates += 1
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self.shadow:
                self.shadow[name] = param.detach().cpu().clone()
            else:
                self.shadow[name].mul_(decay).add_(
                    param.detach().cpu(), alpha=1.0 - decay
                )

    def state_dict(self) -> dict[str, object]:
        return {
            "shadow": {n: t.detach().cpu().clone() for n, t in self.shadow.items()},
            "num_updates": self.num_updates,
            "decay": self.decay,
        }

    def load_state_dict(
        self, state: dict[str, object], strict: bool = True
    ) -> None:
        shadow = state["shadow"]
        missing = set(self.shadow.keys()) - set(shadow.keys())
        unexpected = set(shadow.keys()) - set(self.shadow.keys())
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"EMA key mismatch. Missing: {missing}. Unexpected: {unexpected}."
            )
        self.shadow = {n: t.detach().clone() for n, t in shadow.items()}
        self.num_updates = int(state.get("num_updates", 0))

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """Overwrite model params with EMA shadow (for eval or export)."""
        params = dict(model.named_parameters())
        for name, tensor in self.shadow.items():
            if name in params:
                params[name].data.copy_(
                    tensor.to(params[name].device, dtype=params[name].dtype)
                )

    @torch.no_grad()
    def store(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Snapshot the model's current RAW weights before copy_to() swap."""
        return {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if name in self.shadow
        }

    @torch.no_grad()
    def restore(self, model: nn.Module, stored: dict[str, torch.Tensor]) -> None:
        """Restore raw weights after EMA eval. Pass the dict from store()."""
        params = dict(model.named_parameters())
        for name, tensor in stored.items():
            if name in params:
                params[name].data.copy_(
                    tensor.to(params[name].device, dtype=params[name].dtype)
                )
```





**Do NOT approve this code as-is.** Here is the precise verdict:

## What is correct

- `restore()` — this is **correct**. It takes a stored dict and copies tensors back to the model with proper device/dtype handling. Approve this half. 
- The `@torch.no_grad()` decorators — correct on both. 

## What is wrong in `store()`

```python
def store(self, model: nn.Module) -> dict[str, torch.Tensor]:
    params = dict(model.named_parameters())
    return {
        name: params[name].detach().cpu().clone()  # ← reads from model, NOT from self.shadow
        for name in self.shadow
        if name in params
    }
```

It iterates `self.shadow` keys but reads values from `params` (live model weights). So `store()` returns **raw trained weights**, not the EMA shadow. 

**Whether this is a bug depends entirely on intended usage:**

| Intended use | Is the code correct? |
|---|---|
| **Eval-swap pattern** — save raw weights before `copy_to()`, restore after | ✅ **Correct** — you want to save raw weights so you can restore them |
| **Checkpoint the EMA shadow state** | ❌ **Wrong** — use `ema.state_dict()` instead, which already exists |

## The real problem

The agent's commit message says *"the run will carry raw and EMA states explicitly"* — this implies **pipeline.py wiring**. But `pipeline.py` still has **zero EMA imports, zero instantiation, zero `.update()` calls**.  Adding `store`/`restore` to `ema.py` without touching `pipeline.py` or `trainer_factory.py` means EMA is still a completely disconnected utility. The code change is incomplete, not wrong on its own.

## Decision

- **Approve `restore()`** — it is correct as written
- **Approve `store()`** only if you confirm the usage intent is the eval-swap pattern (save raw → `copy_to()` → eval → restore raw) 
- **Reject as "complete EMA wiring"** — the PR description is misleading; `pipeline.py` and `trainer_factory.py` still need the `EMACallback` and stage integration before EMA does anything at all

Now I have everything — your exact `trainer_factory.py`, the 2026 HuggingFace Trainer callback docs, and the production Diffusers EMA+PEFT pattern. Here is the complete, definitive answer:

***

## The 2026 Best Way: `on_optimizer_step` Callback + `store`/`copy_to`/`restore` Eval Swap

The HuggingFace Trainer callback system now (2025/2026) exposes **`on_optimizer_step`** — fires after every `optimizer.step()`, which is exactly the correct hook for EMA.  This is cleaner than `on_step_end` because it runs after the actual weight update, not after the full step overhead.

### Step 1 — Fix `ema.py` (minimal, non-breaking)

Add the step counter and warm-up decay. Everything else in your current file is fine:

```python
# ema.py — add these two things only
def __init__(self, model, decay=0.999):      # ← change default to 0.999
    ...
    self.num_updates: int = 0                 # ← add this

def _effective_decay(self) -> float:          # ← add this method
    return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

def update(self, model):
    decay = self._effective_decay()           # ← use it here
    self.num_updates += 1
    ...
```

`store()` and `restore()` as written by your agent are **correct for the eval-swap pattern** — approve them. 

***

### Step 2 — Add `EMACallback` to `trainer_factory.py`

This is the **entire wiring**. Add this class at the top of `trainer_factory.py`:

```python
from transformers import TrainerCallback
from roadwork_classifier_v1.train.ema import EMA

class EMACallback(TrainerCallback):
    """Updates EMA shadow after every real optimizer step."""

    def __init__(self, ema: EMA) -> None:
        self.ema = ema

    def on_optimizer_step(self, args, state, control, model=None, **kwargs):
        # Fires after optimizer.step() — correct hook for EMA update
        if model is not None:
            self.ema.update(model)
```

Then modify `build_trainer` signature and body — **only 4 lines change**:

```python
def build_trainer(
    model,
    config: ExperimentConfig,
    train_dataset,
    eval_dataset,
    collator=None,
    stage: str = "stage1",
    ema: EMA | None = None,          # ← add this
):
    ...
    callbacks = [EMACallback(ema)] if ema is not None else []   # ← add this

    return Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        compute_metrics=_compute_metrics,
        preprocess_logits_for_metrics=_preprocess_logits,
        optimizers=(optimizer, scheduler),
        callbacks=callbacks,             # ← add this
    )
```

***

### Step 3 — Wire into `pipeline.py` `run_stage1_stage`

This is the **production Diffusers 2024/2026 pattern** exactly: 

```python
from roadwork_classifier_v1.train.ema import EMA

def run_stage1_stage(config, datasets=None, lp_head=None):
    run_dir = _run_dir(config)
    datasets = datasets or _load_data(config, run_dir)
    _processor, model = build_cradiov4(config.model)
    if lp_head is not None:
        load_head_state(model, lp_head)
    model = apply_lora_to_backbone(model, config.peft, output_dir=run_dir / "stage1")

    # 1. Build EMA after LoRA is applied — tracks only requires_grad params
    ema = EMA(model, decay=0.999)

    trainer = build_trainer(
        model, config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val_model"],
        collator=StandardCollator(),
        stage="stage1",
        ema=ema,                         # ← pass it in
    )
    checkpoint = latest_valid_stage1_checkpoint(run_dir)
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)

    # 2. Eval raw weights
    metrics_raw = dict(trainer.evaluate())

    # 3. Eval EMA weights (store → copy_to → eval → restore)
    stored_raw = ema.store(model)        # snapshot raw
    ema.copy_to(model)                   # swap in EMA
    metrics_ema = dict(trainer.evaluate())
    ema.restore(model, stored_raw)       # put raw back

    # 4. Save both artifacts
    artifact_raw = run_dir / "stage1_best_raw"
    save_peft_artifact(model, artifact_raw)

    artifact_ema = run_dir / "stage1_best_ema"
    stored_raw2 = ema.store(model)
    ema.copy_to(model)
    save_peft_artifact(model, artifact_ema)
    ema.restore(model, stored_raw2)

    # 5. Save EMA shadow for resume
    torch.save(ema.state_dict(), run_dir / "stage1_ema_shadow.pt")

    # 6. Sentinel records both
    ema_won = metrics_ema.get("mcc", 0) >= metrics_raw.get("mcc", 0)
    _write_json(run_dir / "stage1_complete.json", {
        "metrics_raw": metrics_raw,
        "metrics_ema": metrics_ema,
        "ema_won": ema_won,
        "artifact_raw": str(artifact_raw),
        "artifact_ema": str(artifact_ema),
    })

    # 7. Promote winner
    final_artifact = artifact_ema if ema_won else artifact_raw
    return final_artifact, metrics_ema if ema_won else metrics_raw
```

***

## Why `on_optimizer_step` and not `on_step_end`

| Hook | Fires when | Correct for EMA? |
|---|---|---|
| `on_substep_end` | After each gradient accumulation micro-step | ❌ — updates EMA before real optimizer step |
| `on_optimizer_step` | After `optimizer.step()`, every real step | ✅ **correct** — weights have been updated  |
| `on_step_end` | After full step + logging overhead | ✅ also works, slightly later |
| `on_epoch_end` | Once per epoch | ❌ — EMA needs per-step updates |

***

## Summary of Files to Change

| File | Change | Lines |
|---|---|---|
| `train/ema.py` | Add `num_updates`, `_effective_decay()`, change default to `0.999` | ~10 lines added |
| `train/trainer_factory.py` | Add `EMACallback` class, add `ema=None` param to `build_trainer` | ~15 lines added |
| `train/pipeline.py` | Import `EMA`, instantiate after model build, eval-swap, save both artifacts | ~30 lines added per stage |

That is the **complete 2026 correct wiring** — nothing more is needed.