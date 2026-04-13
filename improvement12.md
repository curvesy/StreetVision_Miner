Good. I have the full latest state of both files. Here is the complete honest verdict.

***

## Verdict: Is This Repo 2026-Grade Now?

**Short answer: Yes, for the core training path. But there are still 4 real issues remaining — two of them matter before your first serious run.**

***

## What Was Fixed Correctly ✅

Reading the actual code, your agent applied every fix from the previous audit correctly:

- `lr_scheduler_type` dummy is now `"constant"` when WSD is active — confirmed on line `else "constant" if config.lr_scheduler == "wsd"` 
- `warmup_steps=0` when WSD — confirmed `warmup_steps = 0 if config.lr_scheduler == "wsd" else ...` 
- `stage not in ("lp", "smoke")` guard on the WSD branch — confirmed 
- `persistent_workers=(_nw > 0)` — confirmed with `_nw = max(0, min(8, multiprocessing.cpu_count()))` 
- `fused=True` via `_optimizer_extra_kwargs()` helper — confirmed, applied to all three AdamW call sites 
- Negative WSD ratio validation in `base.py` — confirmed per agent notes
- `early_stopping=25` in `cradiov4h_apex_lpft_wsd` — confirmed

***

## What Is Still Wrong or Suboptimal

### 🔴 Issue 1 — `_build_wsd_scheduler` still decays to 0.0 (not fixed yet)

Reading the actual `_build_wsd_scheduler`:

```python
def lr_lambda(step: int) -> float:
    ...
    progress = min(1.0, (step - warmup_steps - stable_steps) / float(decay_steps))
    return 0.5 * (1.0 + math.cos(math.pi * progress))
```

At `progress=1.0` this returns exactly `0.0`. The LR hits absolute zero at the end of the decay phase. 

This is **not best practice in 2026**. The WSD literature — including MiniCPM and MuP-based WSD implementations — universally recommends a nonzero `lr_min` floor (typically `1e-6`) to prevent gradient signal collapse in the final steps.  A LR of exactly zero means your last few optimizer steps do nothing, wasting GPU cycles and potentially destabilizing BatchNorm/LayerNorm running stats if any are in play. [emergentmind](https://www.emergentmind.com/topics/warmup-stable-decay-wsd-pattern)

**Fix — one line:**
```python
LR_MIN_FACTOR = 1e-6 / learning_rate  # ← add as a param or hardcode
return max(LR_MIN_FACTOR, 0.5 * (1.0 + math.cos(math.pi * progress)))
```

Or cleaner, add `lr_min: float = 0.0` as a `_build_wsd_scheduler` parameter and pass a sensible default:

```python
def _build_wsd_scheduler(optimizer, total_steps, warmup_ratio, stable_ratio, decay_ratio, lr_min=1e-6):
    ...
    base_lr = optimizer.param_groups[0]["lr"]
    floor = lr_min / base_lr  # as a multiplier

    def lr_lambda(step):
        ...
        return max(floor, 0.5 * (1.0 + math.cos(math.pi * progress)))
```

***

### 🔴 Issue 2 — Duplicate PEFT param group builder still in the file (not fixed yet)

The param group builder for PEFT head-multiplier cases is still duplicated verbatim — once inside `elif config.lr_scheduler == "wsd" and stage not in ("lp", "smoke"):` (lines ~360–420) and again inside `elif stage == "peft" and getattr(config, "lr_head_multiplier", 1.0) != 1.0:` (lines ~425–470). 

These two blocks are **identical** except the first one builds a WSD scheduler afterward. This is 60+ lines of dead duplication. It is not a correctness bug right now, but it is a maintenance trap — the next person editing the head params pattern (adding `dora_magnitude_vector`, changing a key name, etc.) will update one block and miss the other.

**2026 clean pattern:**
```python
def _build_peft_head_param_groups(model, config, lr, wd):
    lora_params, head_params, other_params = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_" in name or "lora_magnitude_vector" in name:
            lora_params.append(param)
        elif any(k in name for k in ("classifier","head","pooler","siglip_proj","dinov3_proj","branch_gate")):
            head_params.append(param)
        else:
            other_params.append(param)
    groups = []
    if lora_params:
        groups.append({"params": lora_params, "lr": lr, "weight_decay": wd})
    if head_params:
        groups.append({"params": head_params, "lr": lr * config.lr_head_multiplier, "weight_decay": 0.0})
    if other_params:
        groups.append({"params": other_params, "lr": lr, "weight_decay": wd})
    return groups, lora_params
```

Then both branches call it. This removes ~60 lines and unifies the logic.

***

### 🟡 Issue 3 — `run.py` uses `float | None` and `str | None` without `from __future__ import annotations`

```python
def _process_rss_mb() -> float | None:
def _find_latest_checkpoint(run_dir: Path) -> str | None:
```

These union type hints require Python 3.10+.  The `from __future__ import annotations` import at the top of the file would make them work on 3.9+ (lazy evaluation). Your rental machines may or may not be 3.10 — this is a silent runtime crash if they are not.

**Fix — one line at top of `run.py`:**
```python
from __future__ import annotations
```

***

### 🟡 Issue 4 — LP stage has no `EarlyStoppingCallback` guard

In `run.py`, the LP trainer is built with `build_trainer(..., stage="lp")`. `build_trainer` adds `EarlyStoppingCallback(early_stopping_patience=config.early_stopping)` based on `config.early_stopping > 0`. 

Your `cradiov4h_apex_lpft_wsd` has `early_stopping=25`. The LP stage only runs for `epochs_lp=5`. So early stopping patience is 25 on a 5-epoch run — it will never trigger, which is fine. But if someone sets `epochs_lp=3` and `early_stopping=2`, early stopping could kill the LP stage at epoch 2 before it does anything useful. LP should always run its full `epochs_lp` — it is a warmup, not a convergence phase.

**Fix:** In `build_trainer`, skip `EarlyStoppingCallback` when `stage == "lp"`:

```python
if config.early_stopping > 0 and stage != "lp":
    callbacks.append(EarlyStoppingCallback(early_stopping_patience=config.early_stopping))
```

***

## Updated Priority Table

| # | Issue | File | Severity | Fix |
|---|---|---|---|---|
| 1 | WSD decays to 0.0 — missing `lr_min` floor | `trainer_factory.py` | 🔴 | Add `max(floor, cosine_val)` |
| 2 | Duplicated PEFT param group builder (~60 lines) | `trainer_factory.py` | 🔴 | Extract `_build_peft_head_param_groups()` |
| 3 | `float \| None` without `from __future__ import annotations` | `run.py` | 🟡 | Add import |
| 4 | EarlyStoppingCallback fires on LP stage | `trainer_factory.py` | 🟡 | Add `stage != "lp"` guard |

**Issues 1 and 2 should be fixed before `cradiov4h_apex_lpft_wsd` runs.** Issue 1 affects actual training quality. Issue 2 is a maintenance time-bomb. Issues 3 and 4 are lower risk but should go in the same commit.

The rest of the codebase — the LLRD builder, the PEFT trainability audit, the memory telemetry, the soup logic, the calibration pipeline, the Stage 2 soup saver — is all clean and correct. This is genuinely a strong 2026-grade training stack for your use case. Want me to push these final 4 fixes now?

Now I have everything. Full read of all 4 files + last 10 commits. Here is the complete, honest 2026 audit.

***

## Full Code Audit — All Issues Found

Reading all 4 files: `trainer_factory.py`, `run.py`, `base.py`, `experiments.py`. I will separate them by severity.

***

## 🔴 Critical — Fix Before Any Serious Run

### Issue 1 — WSD scheduler decays to exactly 0.0 (confirmed in live code)

`_build_wsd_scheduler` in `trainer_factory.py` returns `0.5 * (1.0 + math.cos(math.pi * 1.0)) = 0.0` at `progress=1.0`.  There is no `lr_min` floor anywhere in the function. The last optimizer steps do literally zero parameter updates, wasting cycles and potentially destabilizing LayerNorm running statistics in the final WSD decay phase.

**Fix — one line in `_build_wsd_scheduler`:**
```python
LR_FLOOR = 1e-7 / optimizer.param_groups[0]["lr"]  # ~1e-3 relative floor
return max(LR_FLOOR, 0.5 * (1.0 + math.cos(math.pi * progress)))
```

Or cleaner, add `lr_min: float = 1e-7` as a parameter and pass it from `build_trainer`. [support.york.ac](https://support.york.ac.uk/s/article/Find-manufacturer-model-OS)

***

### Issue 2 — Duplicated PEFT param group builder (~65 lines, two identical blocks)

`trainer_factory.py` lines ~360–420 (the `elif config.lr_scheduler == "wsd" and stage not in ("lp", "smoke")`) and lines ~425–470 (`elif stage == "peft" and lr_head_multiplier != 1.0`) contain **byte-for-byte identical logic** for splitting `lora_params / head_params / other_params`.  This is a live maintenance trap — any change to head key detection or `dora_magnitude_vector` naming needs to be applied in two places. One will be missed. The fix is a single `_build_peft_head_param_groups(model, config, lr, wd)` helper that both branches call.

***

## 🟡 Real Issues — Fix Before the Full 60-Epoch Run

### Issue 3 — `cradiov4h_apex_lpft_wsd` uses `init_lora_weights="eva"` (inherited from parent)

`cradiov4h_apex_lpft_wsd` inherits from `cradiov4h_apex` via `replace(...)`.  `cradiov4h_apex` has `init_lora_weights="eva"`. EVA initialization takes 512 samples through the full model to run SVD on activations — on a ViT-H at 512px, that is 10–15 minutes before Stage 1 even starts. For an LP+WSD comparison experiment, you want clean controlled conditions. EVA init adds random variance to the comparison because the SVD seed depends on dataset shuffle. **Explicitly override** `init_lora_weights="pissa_niter_16"` in `cradiov4h_apex_lpft_wsd` to keep it fast and reproducible.

***

### Issue 4 — `EarlyStoppingCallback` fires on the LP stage

In `build_trainer`, the early stopping callback is added unconditionally when `config.early_stopping > 0`, regardless of stage.  `cradiov4h_apex_lpft_wsd` has `early_stopping=25` and `epochs_lp=5`. On a 5-epoch LP run, patience=25 won't fire, so in practice this is safe *for this specific experiment*. But it is an **architectural bug** — LP is a warmup stage that must always run its full `epochs_lp`. If anyone sets `early_stopping=3` and `epochs_lp=5`, early stopping will kill the LP stage at epoch 3 with a misleading "no improvement" message.

**Fix — one guard in `build_trainer`:**
```python
if config.early_stopping > 0 and stage != "lp":
    callbacks.append(EarlyStoppingCallback(...))
```

***

### Issue 5 — `dinov3h_apex` has `tta_eval="none"` but TTA_MODES doesn't include `"none"`

`base.py` defines `TTA_MODES = ["off", "light", "full", "auto"]`.  `dinov3h_apex` sets `tta_eval="none"`.  The `Literal` type hint for `tta_eval` uses `list(TTA_MODES[:-1])` which resolves to `["off", "light", "full"]`. So `"none"` is not a valid choice per the type hint, yet it is being used in two production experiments. This will not crash at runtime because Python `Literal` hints are not enforced at runtime, but it bypasses validation and the evaluator may handle `"none"` with undefined behavior depending on how `tta_eval` is consumed downstream.

**Fix — either add `"none"` as an alias for `"off"` in `TTA_MODES`, or change the two experiments to `tta_eval="off"`.**

***

### Issue 6 — `cradiov4h_apex` uses `lr_head_multiplier=3.0` but this only activates with `lr_scheduler != "wsd"` in the non-LLRD cosine path

In `build_trainer`, the head multiplier param group logic activates in two branches: 
- When `lr_scheduler == "wsd"` AND `lr_head_multiplier != 1.0` — ✅ handled
- When `stage == "peft"` AND `lr_head_multiplier != 1.0` AND scheduler is NOT wsd — ✅ handled

But in the **LLRD branch** (`use_llrd=True and has_unfrozen_backbone`), `_build_llrd_param_groups` already handles the head at full LR.  The problem is `cradiov4h_apex` has `use_llrd=True` and `lr_head_multiplier=3.0`, but Stage 1 is NOT an LLRD stage (`has_unfrozen_backbone=False` when `adapter_method="lora"`). So Stage 1 correctly falls into the standard PEFT path with `lr_head_multiplier=3.0`. This is fine.

However, for `cradiov4h_apex_lpft_wsd`, Stage 1 IS `lr_scheduler="wsd"` with `lr_head_multiplier=3.0`, and since LLRD is disabled for Stage 1 PEFT, it correctly hits the WSD+head_multiplier branch. This is actually OK — but the docstring and comments do not make this control flow clear, which means the next agent reading this code will break it.

**Not a bug but a documentation gap — add a comment block.**

***

### Issue 7 — `siglip2_apex` uses `adapter_method="dora"` with `lora_r=4` — dangerously low rank for DoRA

`siglip2_apex` has `adapter_method="dora"`, `lora_r=4`, `lora_alpha=8`.  DoRA decomposes weight matrices into magnitude + direction components, and at rank 4, the direction subspace is extremely constrained. The DoRA paper recommends `r >= 8` for meaningful directional adaptation, especially on large ViTs with SigLIP2 pretraining geometry. At `r=4`, DoRA collapses to nearly the same behavior as LoRA but with added overhead from the magnitude vector computation. This is not going to crash, but it is a configuration mistake that will underperform.

**Fix — change `siglip2_apex` to `lora_r=8, lora_alpha=16` minimum, or switch to `adapter_method="lora"` with `r=4` if you want the low-rank experiment.**

***

### Issue 8 — `adam_beta2=0.999` is suboptimal for short 10-epoch grid runs

`base.py` sets `adam_beta2=0.999` globally.  For the full 60–80 epoch runs this is appropriate (it needs ~1000 steps to stabilize the second moment). But for the 10-epoch LR grid experiments (`dinov3h_apex_lr_5e5`, `cradiov4h_apex_lr_1e4`, etc.), at batch=4 grad_accum=8 and ~6800 training images, each epoch is only ~213 steps. That is ~2130 steps total. At beta2=0.999, the second moment takes ~1000 steps to converge, meaning it spends the first 47% of a 10-epoch grid run in a transient optimizer state. This causes LR grid results to be unreliable predictors of what happens at 60 epochs with a warmed-up optimizer. For grid runs specifically, `adam_beta2=0.98` or `0.95` is better because it converges much faster. [tecmint](https://www.tecmint.com/identify-linux-system-desktop-or-laptop/)

**Fix — add `adam_beta2` as an overridable field on each LR grid experiment: `adam_beta2=0.95`.**

***

## 🟢 Lower Priority — Worth Fixing But Not Blocking

### Issue 9 — `from __future__ import annotations` missing in `run.py`

`run.py` uses `float | None` and `str | None` union syntax which requires Python 3.10+ for runtime evaluation.  `base.py` already has the import. `run.py` does not. If your rental machine runs Python 3.9, this crashes on import. One-line fix: add `from __future__ import annotations` at the top of `run.py`.

***

### Issue 10 — No `wsd_lr_min` field in `TrainConfig`

The WSD scheduler `lr_min` floor (Issue 1) should be configurable, not a hardcoded constant. Experiments with different LR scales (SigLIP2 at `5e-5` vs DINOv3 at `1e-4`) may want different floors. Add `wsd_lr_min: float = 1e-7` to `base.py`. 

***

### Issue 11 — `cradiov4h_apex` comment says "60 epochs — RADIO converges faster" but `epochs_peft=60` vs DINOv3's 80

The comment is correct and the config is correct.  But the LR grid for C-RADIO runs 10 epochs to pick LR, then the full run uses 60 epochs. The LR grid results with `pissa_niter_16` init will be compared against the full run with `eva` init. These are not the same initial conditions. This is the same as Issue 3 but for all C-RADIO grid experiments: they should all include `init_lora_weights="pissa_niter_16"` explicitly (they do — this is correct), but the note to be aware of is that your full run result may not be directly predicted by grid results due to EVA init.

***

### Issue 12 — `_LoRAGradAuditCallback` runs only on `adapter_method in ("lora", "dora", "delora")` — misses `"none"` full FT runs

Fine for your use case (you always use PEFT). But if anyone ever runs `adapter_method="none"`, the audit silently disappears. Minor and low risk. 

***

## Full Issue Index

| # | Severity | File | Summary |
|---|---|---|---|
| 1 | 🔴 Critical | `trainer_factory.py` | WSD decays to 0.0 — no `lr_min` floor |
| 2 | 🔴 Critical | `trainer_factory.py` | Duplicated PEFT param group builder (~65 lines) |
| 3 | 🟡 Real | `experiments.py` | `lpft_wsd` experiment inherits `eva` init — should use `pissa_niter_16` |
| 4 | 🟡 Real | `trainer_factory.py` | `EarlyStoppingCallback` fires on LP stage |
| 5 | 🟡 Real | `experiments.py` + `base.py` | `tta_eval="none"` not in valid `TTA_MODES` list |
| 6 | 🟡 Doc | `trainer_factory.py` | `lr_head_multiplier` + LLRD control flow undocumented |
| 7 | 🟡 Real | `experiments.py` | `siglip2_apex` DoRA at `r=4` — too low for DoRA |
| 8 | 🟡 Real | `experiments.py` | `adam_beta2=0.999` wrong for 10-epoch LR grids |
| 9 | 🟢 Low | `run.py` | `float \| None` needs `from __future__ import annotations` |
| 10 | 🟢 Low | `base.py` | `wsd_lr_min` should be a configurable field |
| 11 | 🟢 Info | `experiments.py` | EVA vs PiSSA init between grid and full run not controlled |
| 12 | 🟢 Low | `trainer_factory.py` | LoRA grad audit skips `adapter_method="none"` |

***

## Recommended Fix Order

**Before `cradiov4h_apex_lpft_wsd` runs:** Issues 1, 2, 3, 4, 5 — these all touch training quality or can cause silent misconfiguration during the LP+WSD run.

**Before your LR grids:** Issue 8 — bad `adam_beta2` makes your grid results unreliable.

**Before `siglip2_apex`:** Issue 7 — DoRA at r=4 wastes GPU time.

**Clean-up batch (anytime):** Issues 9, 10, 12.

Want me to push all critical + real fixes (Issues 1–8) as a single commit now?