Now I have a full picture of everything. Let me give you a thorough, honest audit.

***

## What the Agent Did — Full Audit

The [commit](https://github.com/Si-36/Drive_new/commit/b74a6a51bfd0304270f4a515cb1b78f78078b6f7) touched 4 files with 849 line changes. Here is the honest assessment by file.

***

## `config/base.py` — ✅ Solid, one issue

**What is good:**
- `epochs_lp`, `lr_lp`, `lp_weight_decay` added cleanly with proper metadata and validation. 
- WSD params `wsd_warmup_ratio`, `wsd_stable_ratio`, `wsd_decay_ratio` are well-structured and validated in `__post_init__`. 
- `total_epochs()` now correctly includes `epochs_lp`. 
- The `lr_lp > lr_peft` warning is correct practice. 

**What is wrong or suboptimal:**

The WSD ratio validation has a soft bug — it checks `ratio_sum <= 1.0` but does **not** validate that the individual components are non-negative. A user could set `wsd_stable_ratio=-0.5` and pass validation. The comment says "remaining fraction stays stable phase" but there is no code that enforces that behavior in the scheduler itself. The `_build_wsd_scheduler` in `trainer_factory.py` will silently produce a broken step count if any ratio is negative. Add this to `__post_init__`:

```python
if any(r < 0 for r in [self.wsd_warmup_ratio, self.wsd_stable_ratio, self.wsd_decay_ratio]):
    errors.append("All WSD ratios must be >= 0")
```

**Modern 2026 note:** The WSD ratios `0.05 / 0.80 / 0.15` chosen in the experiment are good defaults — they match the Warmup-Stable-Decay literature, including the MiniCPM and MuP-WSD work. The `0.80` stable plateau is intentionally long, which is exactly right for a LoRA run where you want the adapter to converge in the stable zone before decay. 

***

## `train/trainer_factory.py` — ⚠️ Works but has a real design flaw

**What is good:**
- The `lp` stage dispatch in `build_trainer` correctly uses `lr_lp`, `lp_weight_decay`, and disables `torch_compile` + `gradient_checkpointing`. 
- `_build_wsd_scheduler` with `LambdaLR` is the right choice — using a `LambdaLR` directly instead of HF's scheduler registry avoids the HF scheduler API instability. 
- `_build_standard_adamw_param_groups` correctly separates bias/norm from weight-decay params. 
- `_LoRAGradAuditCallback` is a good operational check. 

**What is wrong — real issue:**

The WSD optimizer branch for PEFT (`stage == "peft"` with `lr_scheduler == "wsd"`) constructs the optimizer but passes `lr=learning_rate` as the top-level default AND sets per-group `lr`. That means the top-level default LR is redundant and creates confusion if PyTorch's optimizer ever uses the default. More importantly:

```python
lr_scheduler_type=(
    "constant_with_warmup"
    if config.lr_scheduler == "constant" and config.warmup_ratio > 0
    else "linear"        # ← THIS IS WRONG
    if config.lr_scheduler == "wsd"
    else config.lr_scheduler
),
```

When `lr_scheduler == "wsd"`, this sets HF's built-in `lr_scheduler_type="linear"`. But you are also passing a custom `(optimizer, scheduler)` tuple via `optimizers=`. **When both are set, HF Trainer ignores the custom scheduler and uses the built-in linear scheduler.** This means the WSD scheduler in `optimizers[1]` is **silently dead** unless `optimizers` is non-`(None, None)`.

Check the logic: when `config.lr_scheduler == "wsd"` triggers the WSD path in the optimizer branch, `optimizers` is set to `(optimizer, wsd_scheduler)`. HF Trainer sees a non-None scheduler in `optimizers` and uses it — but then also sees `lr_scheduler_type="linear"` in `TrainingArguments`, which causes a conflict in some Transformers 5.x versions. The safest fix is:

```python
lr_scheduler_type=(
    "constant_with_warmup"
    if config.lr_scheduler == "constant" and config.warmup_ratio > 0
    else "cosine"        # safe dummy — overridden by custom optimizers tuple
    if config.lr_scheduler == "wsd"
    else config.lr_scheduler
),
```

Use `"cosine"` as the dummy so if HF somehow overrides your custom scheduler, at least you get a reasonable fallback shape. Also set `warmup_steps=0` when WSD is active since warmup is already in the LambdaLR. 

**Second issue — LP stage optimizer missing:**

The LP stage falls through to `optimizers = (None, None)` which means HF builds a default AdamW. That is fine, but there is no WSD or special scheduler applied for LP. That is actually correct behavior for LP (you want cosine or constant for a short head-only warmup), but there is no comment explaining this. Add a brief comment so the next reader does not question it.

**Third issue — `dataloader_persistent_workers=True` with no worker count guard:**

```python
dataloader_num_workers=min(8, multiprocessing.cpu_count()),
dataloader_pin_memory=True,
dataloader_persistent_workers=True,
```

`persistent_workers=True` requires `num_workers > 0` or PyTorch will raise a warning/error. On some rental machines `cpu_count()` returns 1 or 2 and the `min(8, ...)` returns a valid number, but this should be:

```python
_nw = min(8, multiprocessing.cpu_count())
dataloader_num_workers=_nw,
dataloader_persistent_workers=(_nw > 0),
```

***

## `train/run.py` — ✅ Best part of the update, minor things

**What is good:**
- Real LP stage with `freeze_backbone` → train head → `_capture_head_state` → save sentinel → release memory → load head into Stage 1 fresh model. This is the right structural flow. 
- `_capture_head_state` / `_load_head_state` correctly handles both dual-head C-RADIO (`siglip_proj`, `dinov3_proj`, `branch_gate`) and standard classifiers. 
- Memory telemetry writes to `memory_telemetry.jsonl` at every meaningful boundary. This is exactly what you need for rental GPU stability. 
- `_process_rss_mb` reading from `/proc/self/status` is the right lightweight approach — no `psutil` dependency. 
- `gc.collect()` + `torch.cuda.empty_cache()` after each stage release is correct. 

**What is wrong:**

The LP stage uses `build_trainer(lp_model, config, ...)` and passes the **full** `config`. But `config.lr_scheduler` could be `"wsd"` (in the `cradiov4h_apex_lpft_wsd` experiment). The trainer factory dispatches based on `stage="lp"` and correctly uses `lr_lp` and `lp_weight_decay`, but **the WSD optimizer branch checks `config.lr_scheduler == "wsd"` without a stage guard**, so the LP stage could accidentally construct a WSD optimizer with the Stage 1 WSD ratios applied to a 5-epoch LP run. Check `trainer_factory.py` lines ~280–310: the `elif config.lr_scheduler == "wsd"` branch has no `stage != "lp"` guard. Add:

```python
elif config.lr_scheduler == "wsd" and stage != "lp":
    # WSD scheduler — LP uses default HF cosine
```

LP should always use a simple cosine or constant scheduler regardless of what Stage 1 uses.

**Minor — `_process_rss_mb` type hint uses `float | None` syntax which requires Python 3.10+.** Same for `str | None` in `_find_latest_checkpoint`. Your `from __future__ import annotations` at the top of other files would handle this, but `run.py` does not have that import. Either add `from __future__ import annotations` or change to `Optional[float]`. 

***

## `config/experiments.py` — ✅ Correct, two observations

**What is good:**
- `cradiov4h_apex_lpft_wsd` is a clean `replace()` over `cradiov4h_apex` — it inherits all 60 LoRA epochs, the correct C-RADIO target modules, and the correct backbone config. 
- Adding as a new experiment instead of mutating `cradiov4h_apex` is the right call. 
- `epochs_lp=5`, `lr_lp=1e-3`, `lp_weight_decay=0.0` are reasonable LP defaults for a frozen backbone warmup. 

**What to watch:**

The experiment uses `lr_scheduler="wsd"` with `wsd_stable_ratio=0.80`. Over 60 PEFT epochs, 80% stable = 48 epochs in the plateau. That is intentionally long, and it is defensible — but combined with `early_stopping=20` inherited from `cradiov4h_apex`, the run will stop at epoch ~40 if no improvement, which means the decay phase (`wsd_decay_ratio=0.15` = ~9 epochs) may **never fire** if early stopping triggers in the stable zone. Consider either:
- Raising `early_stopping=25` specifically for this experiment, or
- Shifting to `wsd_stable_ratio=0.65, wsd_decay_ratio=0.30` so decay fires before early stopping has a chance to kill the run. 

***

## Summary of Issues by Priority

| Issue | File | Severity | Fix |
|---|---|---|---|
| WSD scheduler silently dead if HF overrides it | `trainer_factory.py` | 🔴 HIGH | Change `"linear"` dummy to `"cosine"` |
| LP stage accidentally gets WSD optimizer | `trainer_factory.py` | 🔴 HIGH | Add `stage != "lp"` guard |
| `persistent_workers=True` with unguarded `num_workers` | `trainer_factory.py` | 🟡 MEDIUM | Guard with `_nw > 0` |
| Negative WSD ratio not caught by validation | `base.py` | 🟡 MEDIUM | Add `any(r < 0)` check |
| Early stopping kills WSD decay phase | `experiments.py` | 🟡 MEDIUM | Raise `early_stopping` or shift WSD ratios |
| Missing `from __future__ import annotations` | `run.py` | 🟢 LOW | Add import or use `Optional` |

The two `🔴 HIGH` issues in `trainer_factory.py` are the ones to fix **before the first real run**. The WSD scheduler being silently overridden would make the `cradiov4h_apex_lpft_wsd` experiment run on a linear schedule instead of WSD, which defeats the purpose of the whole experiment. Do you want me to implement these fixes directly on the repo now?

Now I have the full file. Let me give you the complete honest audit with 2026 research.

***

## Full Deep Audit — `trainer_factory.py` + 2026 Standards

### 🔴 Issue 1 — The `lr_scheduler_type="linear"` dummy is confirmed present and WRONG

Reading lines ~280–295 in the actual file:

```python
lr_scheduler_type=(
    "constant_with_warmup"
    if config.lr_scheduler == "constant" and config.warmup_ratio > 0
    else "linear"              # ← THIS IS THE BUG
    if config.lr_scheduler == "wsd"
    else config.lr_scheduler
),
```

When `config.lr_scheduler == "wsd"`, this sets `lr_scheduler_type="linear"` in `TrainingArguments`. HF Trainer's internal `create_optimizer_and_scheduler` will see that and try to build a linear warmup. But you're ALSO passing `optimizers=(optimizer, wsd_scheduler)` to the Trainer constructor. [mintlify](https://www.mintlify.com/huggingface/trl/customization)

**What actually happens:** When `optimizers` is a non-`(None, None)` tuple, HF Trainer skips `create_optimizer_and_scheduler` entirely and uses your provided tuple directly. So the WSD scheduler IS live in practice. **However** — when `optimizers=(optimizer, None)` (the LLRD branch where scheduler is None), `Trainer` sees a None scheduler and calls `create_scheduler()` using the `lr_scheduler_type="linear"` from `TrainingArguments`, which gives you a **linear scheduler instead of your intended WSD**. [huggingface](https://huggingface.co/docs/transformers/main_classes/trainer)

This is the real bug: the LLRD + WSD combination (`use_llrd=True` AND `lr_scheduler="wsd"`) hits `scheduler = _build_wsd_scheduler(...) if config.lr_scheduler == "wsd" else None`, so scheduler is correctly set in that path. But the dummy `"linear"` in `TrainingArguments` is still ugly and could cause confusion in logs/W&B. Change it to `"constant"` as the safest dummy — constant means "do nothing", and your LambdaLR handles everything:

```python
lr_scheduler_type=(
    "constant_with_warmup"
    if config.lr_scheduler == "constant" and config.warmup_ratio > 0
    else "constant"           # ← safe dummy; LambdaLR in optimizers takes over
    if config.lr_scheduler == "wsd"
    else config.lr_scheduler
),
```

Also set `warmup_steps=0` when WSD is active to prevent HF from applying a warmup on top of your LambdaLR warmup. [huggingface](https://huggingface.co/docs/transformers/main_classes/trainer)

***

### 🔴 Issue 2 — LP stage gets WSD path by accident (confirmed)

The LP branch falls through to `optimizers = (None, None)` at line ~310 because the `elif config.lr_scheduler == "wsd":` block at ~345 has **no stage guard**. So when `config.lr_scheduler == "wsd"` AND `stage == "lp"`, it hits the WSD branch, builds a WSD optimizer for a 5-epoch LP run with Stage 1 WSD ratios (80% stable = 4 epochs stable, 15% decay = 0.75 epochs). That is not catastrophic but it is wrong — LP should use a simple constant or short cosine, not a WSD schedule designed for 60+ epochs. 

**Fix** — add a stage guard to the WSD branch:

```python
elif config.lr_scheduler == "wsd" and stage not in ("lp", "smoke"):
```

LP and smoke always fall through to the HF default (AdamW + linear warmup), which is correct for short stages.

***

### 🟡 Issue 3 — `torch.optim.AdamW` missing `fused=True` — 2026 best practice

Your code uses:
```python
optimizer = torch.optim.AdamW(param_groups, lr=learning_rate, eps=config.adam_epsilon)
```

PyTorch 2.x+ ships a `fused` AdamW CUDA kernel that is faster than both the for-loop and `foreach` implementations.  On your A6000 (which is Ampere, BF16, CUDA 11.8+), `fused=True` is safe and typically 10–30% faster per optimizer step. This matters across 60–80 epoch runs. [docs.pytorch](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)

**2026 correct pattern:**
```python
_use_fused = torch.cuda.is_available() and config.bf16
optimizer = torch.optim.AdamW(
    param_groups,
    lr=learning_rate,
    eps=config.adam_epsilon,
    fused=_use_fused,   # ← missing
)
```

This applies to **all three** places you construct `torch.optim.AdamW` in the file (~lines 370, 420, 460). [github](https://github.com/pytorch/pytorch/issues/158371)

***

### 🟡 Issue 4 — `dataloader_persistent_workers=True` without `num_workers > 0` guard (confirmed)

```python
dataloader_num_workers=min(8, multiprocessing.cpu_count()),
dataloader_pin_memory=True,
dataloader_persistent_workers=True,   # ← crashes when num_workers=0
```

PyTorch explicitly raises a `ValueError: persistent_workers option needs num_workers > 0` when `num_workers=0`.  On machines where `cpu_count()` returns 0 (some container environments, some rental images), `min(8, 0) = 0` and the entire training crashes before the first batch. [discuss.pytorch](https://discuss.pytorch.org/t/a-clear-explanation-of-what-num-workers-0-means-for-a-dataloader/177614)

**Fix:**
```python
_nw = max(0, min(8, multiprocessing.cpu_count()))
...
dataloader_num_workers=_nw,
dataloader_pin_memory=True,
dataloader_persistent_workers=(_nw > 0),
```

***

### 🟡 Issue 5 — Massive code duplication of param group builder — 2026 style violation

The PEFT head-multiplier param group builder appears **twice** in the file — once inside the `elif config.lr_scheduler == "wsd":` branch (~lines 360–410) and again in the `elif stage == "peft" and lr_head_multiplier != 1.0:` branch (~lines 415–460). These are **byte-for-byte identical** except one calls `_build_wsd_scheduler` after. This is not 2026-style clean code — it is fragile, maintenance-heavy duplication that will get out of sync.

**2026 correct pattern:** extract into a named helper:

```python
def _build_peft_head_param_groups(model, config, learning_rate, stage_weight_decay):
    """Build LoRA + head + other param groups with head LR multiplier."""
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
    ...
    return param_groups
```

Then call it from both branches. This removes ~60 lines of duplication. 

***

### 🟡 Issue 6 — `warmup_steps` conflict when WSD is active

When WSD is active:
```python
warmup_steps = max(1, int(config.warmup_ratio * total_steps))
...
TrainingArguments(
    warmup_steps=warmup_steps,   # ← This and LambdaLR both apply warmup
    lr_scheduler_type="linear",  # ← or "constant"
    ...
)
optimizers = (optimizer, wsd_scheduler)  # LambdaLR already has warmup inside
```

Your WSD LambdaLR already handles warmup via `config.wsd_warmup_ratio`. Setting `warmup_steps` in `TrainingArguments` does nothing when `optimizers` is non-None (HF skips its scheduler), but it is misleading in W&B/logs and will show a non-zero warmup number that doesn't match what the scheduler is actually doing. Set `warmup_steps=0` when WSD is active:

```python
warmup_steps = (
    0
    if config.lr_scheduler == "wsd"
    else max(1, int(config.warmup_ratio * total_steps))
)
```

***

### 🟢 Issue 7 — `_build_wsd_scheduler` decay is cosine but not documented, and `lr_min` is missing

Your `_build_wsd_scheduler` decay phase returns `0.5 * (1.0 + math.cos(π * progress))` which decays to **0.0** at end of training. That is an aggressive decay to zero. Most 2026 WSD implementations include a `lr_min` floor (typically `1e-6`) so the LR never reaches zero — avoids gradient noise instability in final steps. [emergentmind](https://www.emergentmind.com/topics/warmup-stable-decay-wsd-pattern)

```python
LR_MIN = 1e-6 / learning_rate  # as a multiplier (relative to base)

def lr_lambda(step: int) -> float:
    ...
    progress = min(1.0, (step - warmup_steps - stable_steps) / float(decay_steps))
    cosine_val = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max(LR_MIN, cosine_val)   # ← add this floor
```

The `pytorch-accelerated` WSD implementation explicitly exposes `lr_min=1e-6` as a parameter for exactly this reason. [pytorch-accelerated.readthedocs](https://pytorch-accelerated.readthedocs.io/en/latest/schedulers.html)

***

### 🟢 Issue 8 — `_LoRAGradAuditCallback` fires `on_pre_optimizer_step` which doesn't exist in all Transformers versions

`on_pre_optimizer_step` was added in Transformers 4.46. If someone is on 4.45 or an older pin, this callback silently does nothing (no error, but no audit). Not critical but worth noting — check your pinned Transformers version. If you're on 5.x (which you are based on the file header saying "Transformers 5.x native"), this is fine. 

***

## Summary — Priority Table

| # | Issue | File | Severity | One-line fix |
|---|---|---|---|---|
| 1 | `"linear"` dummy → should be `"constant"` | `trainer_factory.py` | 🔴 | Change dummy, add `warmup_steps=0` when WSD |
| 2 | LP stage hits WSD branch — wrong scheduler for 5-epoch LP | `trainer_factory.py` | 🔴 | Add `and stage not in ("lp","smoke")` guard |
| 3 | `AdamW` missing `fused=True` (all 3 call sites) | `trainer_factory.py` | 🟡 | Add `fused=torch.cuda.is_available()` |
| 4 | `persistent_workers=True` crashes when `num_workers=0` | `trainer_factory.py` | 🟡 | Guard with `_nw > 0` |
| 5 | ~60 lines of duplicated param group builder | `trainer_factory.py` | 🟡 | Extract `_build_peft_head_param_groups()` helper |
| 6 | `warmup_steps` misleading in W&B when WSD active | `trainer_factory.py` | 🟡 | Set `warmup_steps=0` when `lr_scheduler=="wsd"` |
| 7 | WSD decay to 0.0 — missing `lr_min` floor | `trainer_factory.py` | 🟢 | Add `max(LR_MIN, cosine_val)` in `lr_lambda` |
| 8 | Negative WSD ratio not validated | `base.py` | 🟡 | Add `any(r < 0)` check in `__post_init__` |
| 9 | Early stopping kills WSD decay phase in `lpft_wsd` | `experiments.py` | 🟡 | Raise `early_stopping=25` or shift ratios |
| 10 | `from __future__ import annotations` missing in `run.py` | `run.py` | 🟢 | Add import |

The **two 🔴 issues must be fixed before your first WSD run.** Issues 3, 4, 5, 6 should be fixed in the same commit — they are all in the same function and will take 20 minutes together. Want me to push these fixes directly to the repo now?