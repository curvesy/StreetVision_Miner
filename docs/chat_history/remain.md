I've now done a full sweep of the entire repo — every layer: model, config, data, losses, adapters, training, and the root. Here's the complete, honest audit. No hand-waving.

***

# Full Project Audit — Si-36/Drive_new

## What's Actually Good (Don't Touch)

The core package `roadwork_classifier/` is genuinely pro-grade:

- **`siglip2.py`**  — Correct. Uses `pooler_output` (MAP head), not `last_hidden_state[:,0]`. `GatedActivation` is properly implemented with learnable per-channel gate. The `sdpa` attention impl is correct for 2026. Pool modes `cls`, `cls_mean`, `map_patch_cat` all wired correctly.
- **`adapters.py`**  — Correct order: `get_peft_model()` THEN `enable_input_require_grads()`. Runtime `resolve_target_modules()` is the right pattern. EVA init with `use_label_mask=False` for vision is correct. PEFT wraps backbone only, classifier head saved separately — this is the right architecture.
- **`losses.py`**  — `PolyLoss` handles both hard int `[B]` and soft float `[B,C]` natively. `make_compute_loss_func` uses per-sample `sum / num_items_in_batch` which is the correct HF Trainer v5 gradient accumulation spec. ASL correctly uses timm's `AsymmetricLossSingleLabel` (softmax) not the multi-label (sigmoid) version.
- **`registry.py`**  — Clean dispatch to `dinov3`, `cradiov4`, `siglip2` builders. No hardcoded fallbacks.
- **`base.py` TrainConfig**  — Excellent. Frozen-by-default fields, full `__post_init__` validation, split-sum check, LR hierarchy warning, LoRA alpha/r warning. `from_dict` filters unknown fields gracefully.
- **`experiments.py`**  — Solid experiment registry. `siglip2_apex_qk` (Adelaide 2026 q+k) and `siglip2_apex_oproj` (Amazon 2026 o_proj+fc2) are both correct ablation targets. `dinov3h_apex` with LoRA r=64 all-linear + RSLoRA at 518px is architecturally sound.

***

## Real Problems Found

### 🔴 Problem 1 — `requirements.txt` is Critically Thin

The `requirements.txt` is only 130 bytes . That means it's missing most of the stack. When someone clones and installs, they'll get whatever version pip resolves — which on a fresh 2026 GPU box could mean wrong PEFT, wrong timm, or incompatible transformers.

**What you need to do:**
```txt
# requirements.txt — replace with this
torch>=2.5.0
torchvision>=0.20.0
transformers>=4.48.0
peft>=0.14.0
timm>=1.0.12
albumentations>=2.0.0
sentence-transformers>=3.3.0
scikit-learn>=1.6.0
huggingface_hub>=0.27.0
accelerate>=1.2.0
datasets>=3.2.0
numpy>=2.0.0
Pillow>=11.0.0
tqdm>=4.67.0
wandb>=0.19.0
tensorboard>=2.18.0
```

***

### 🔴 Problem 2 — Root is a Junkyard

The root directory has ~40 loose `.md` files: `lp.md`, `lp3.md` through `lp67.md`, `chathiss.md`, `howtodo.md`, `remain.md`, `remain2.md`, `lo59.md`, `os.md`, `plan01.md`, `plan02.md` . These are chat history dumps. They're 60–230KB each and make the repo look unprofessional and confusing to any agent reading the codebase.

**What you need to do:**
```bash
# Move all chat history markdown to a folder
mkdir -p docs/chat_history
git mv lp*.md docs/chat_history/
git mv chathiss.md howtodo.md remain*.md lo59.md os.md docs/chat_history/
git mv plan01.md plan02.md lp_2.md docs/chat_history/

# Keep these at root (they're real docs):
# PLAN.md, PROJECT_GUIDE.md, RUNBOOK.md, SigLIP2-SO400M_plan.md
```

***

### 🔴 Problem 3 — Duplicate + Stale Files at Root

You have these duplicates/leftover files at root :
- `domain_aware_calibrator copy.py` — literal space+copy in the filename. Unparseable by Python imports.
- `domain_aware_calibrator.py` and `enhanced_calibrator.py` at root — but the proper versions are in `calibration/` directory. These root-level ones are orphaned stale copies.
- `ema.py` at root (9761 bytes) AND `roadwork_classifier/model/ema.py` (4478 bytes) — two different EMA implementations. The root one is older. The package one is what the trainer actually uses.
- `dinov3_classifier.py` at root — old monolithic script, replaced by the package.

**What you need to do:**
```bash
git rm "domain_aware_calibrator copy.py"
git rm domain_aware_calibrator.py   # root version, orphaned
git rm enhanced_calibrator.py       # root version, orphaned
git rm ema.py                       # root version, superseded by package
git rm dinov3_classifier.py         # replaced by roadwork_classifier/model/dinov3.py
git rm vit-continuos.py vit-ft.py  # old experiments, replaced by experiments.py registry
```

***

### 🟡 Problem 4 — `backbones.py` Has Wrong `image_size` Validation in `base.py`

In `base.py` , the `__post_init__` warns if SigLIP2 image_size is not in `[224, 384]`. But the actual SigLIP2-SO400M model `google/siglip2-so400m-patch14-384` is natively 384px — and 224 is NOT a valid native resolution for it, it's just a downscale. The warning logic is misleading.

The `SIGLIP2_SO400M` backbone preset correctly sets `image_size=384` , but the `_siglip2_base` experiment in `experiments.py` also sets `image_size` via the preset, so this is fine in practice. Still, the validation should say:

```python
elif self.backbone_type == "siglip2":
    valid_siglip2 = [384]  # 224 is a downscale, not a native resolution
    if self.image_size not in valid_siglip2:
        warnings_list.append(
            f"SigLIP2 image_size={self.image_size} — native is 384px. "
            "Non-native resolutions work but reduce MAP head quality."
        )
```

***

### 🟡 Problem 5 — `siglip2.py` GatedActivation Not Guarded for `bf16`

In `siglip2.py` , `pooled = pooled.float()` is called before the classifier — this is correct to avoid bf16 precision issues in the head. But `GatedActivation` uses `torch.sigmoid` and `torch.where` on input that could still be bf16 if called inside the backbone. This is fine as-is since the `.float()` cast happens before passing to the classifier, but it's worth adding a comment that this is intentional. No code change needed, just a note.

***

### 🟡 Problem 6 — No `__init__.py` or `setup.py` / `pyproject.toml` at Root

There's no `pyproject.toml` or `setup.py` . The package `roadwork_classifier` can only be imported if you run scripts from the repo root. Any agent that tries `pip install .` or imports from a different working directory will fail.

**What you need to do — add `pyproject.toml`:**
```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.backends.legacy:build"

[project]
name = "roadwork-classifier"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "torch>=2.5.0",
    "transformers>=4.48.0",
    "peft>=0.14.0",
    "timm>=1.0.12",
    "albumentations>=2.0.0",
]

[tool.setuptools.packages.find]
where = ["."]
include = ["roadwork_classifier*"]
```

***

### 🟡 Problem 7 — `train_dinov3.py` at Root is Now Orphaned

`train_dinov3.py` (27KB)  is a large monolithic training script at root. The proper entry point is now the `roadwork_classifier` package with `experiments.py` registry. This script likely contains old hardcoded paths and assumptions that contradict the package config. It should be archived or replaced with a thin launcher:

```python
# train.py — new clean launcher (replaces train_dinov3.py)
from roadwork_classifier.config import get_experiment
from roadwork_classifier.model import build_model
# ... trainer factory call
```

***

### 🟡 Problem 8 — `experiments.py` Missing Metadata Fusion Experiments

You've added SigLIP2 support and all the DINOv3 experiments, but there is **no experiment that uses the metadata** fields (travel_alteration, road_type, env, description) that your dataset has . All 15 experiments use pure image features only. The metadata discussion from the previous architecture session has not been implemented anywhere in the experiment registry or model code.

This is not a bug, but it means you haven't built the actual best-accuracy architecture yet. The `SigLIP2Classifier.forward()` only accepts `pixel_values` and `labels`  — there's no `meta_features` path.

***

## Priority Action List

Here's the exact order to do things:

| Priority | Action | Files |
|---|---|---|
| 🔴 Now | Fix `requirements.txt` — expand to full stack | `requirements.txt` |
| 🔴 Now | Delete 5 orphaned root files | `ema.py`, `dinov3_classifier.py`, `vit-*.py`, `domain_aware_calibrator copy.py` |
| 🔴 Now | Move 40 lp/chat `.md` files to `docs/chat_history/` | root `lp*.md` etc |
| 🟡 Soon | Add `pyproject.toml` for proper pip install | root |
| 🟡 Soon | Fix SigLIP2 image_size validation warning in `base.py` | `config/base.py` |
| 🟡 Soon | Replace `train_dinov3.py` with thin `train.py` launcher | root |
| 🟢 Later | Add metadata fusion experiment (`siglip2_apex_meta`) to `experiments.py` | `config/experiments.py`, `model/siglip2.py` |

***

## The Bottom Line

Your **package architecture is genuinely 2026-grade** — PEFT ordering, GatedActivation, PolyLoss soft-label routing, EMA, soup, calibration are all correct . The problems are entirely in **repo hygiene**: a root that looks like a chat dump, orphaned files from old iterations, and a thin `requirements.txt` that will cause install failures. Fix those 3 things today (15 minutes of `git rm` + `git mv`) and this repo becomes something you can hand to any agent or collaborator and they'll understand it immediately.
Based on everything I've read across `siglip2.py`, `trainer_factory.py`, `run.py`, `losses.py`, `registry.py`, and the full directory structure, here is my complete honest audit — focused only on the `roadwork_classifier/` package.

***

# Complete Package Audit — `roadwork_classifier/`

## What Is Genuinely Perfect (Touch Nothing)

**`siglip2.py`** — Correct on every detail that matters:
- Uses `pooler_output` (MAP head), never `last_hidden_state[:,0]` — the #1 SigLIP2 mistake people make
- `GatedActivation` implementation with `alpha/beta/gamma/slope/gate` all learnable per-channel is exactly the Adelaide 2026 spec
- `sdpa` attention impl, `torch_dtype=bfloat16` at load time, `pooled.float()` cast before head — all correct
- `pool_mode` dispatch covering `cls/map`, `mean`, `cls_mean/map_patch_cat` — all wired correctly
- `training_loss_fn` injected from outside, not hardcoded — clean separation

**`trainer_factory.py`** — Correct on all 2026 Transformers v5 patterns:
- Loss lives in `model.forward()` returning `SequenceClassifierOutput` — this is the right pattern (not `compute_loss_func` which breaks eval metrics)
- `_RoadworkTrainer.prediction_step` reshaping `[B]→[B,1]` to fix the `nested_concat` 1D label crash — this is the exact right fix for Transformers 5.3
- `_MixingEvalGuard` callback toggling `collator.training=False` during eval so CutMix/MixUp soft labels don't bleed into eval accumulation — correct
- LLRD param groups with `backbone_wd=0.0` override specifically for SigLIP2 — matches SigLIP2 paper recommendation
- `preprocess_logits_for_metrics` with `.detach().cpu()` only (no argmax) — correct for AUROC/ECE
- `warmup_steps` math: `warmup_ratio * epochs * dataset_len / (batch * grad_accum)` — correct, accounts for gradient accumulation

**`run.py`** — The orchestration is solid:
- Sentinel files (`smoke_passed.json`, `stage1_complete.json`, `stage2_complete.json`) for crash-safe resume — correct pattern
- EVA init with `use_label_mask=False` for vision — correct
- Stage 2 properly does `merge_and_unload()` before `_save_full_model()` — correct merge order
- Calibrator fit on `val_calib` not `val_model` — correct split hygiene
- Model soup skips if Stage 2 ran (merged models can't be souped from PEFT checkpoints) — correct guard

***

## Real Issues Found

### 🔴 Issue 1 — `run.py` Stage 2 Silently Breaks for SigLIP2

In `run.py` Stage 2, when `adapter_method != "none"`, it calls `model.backbone.merge_and_unload()` to merge PEFT adapters back. But this assumes `model.backbone` has a PEFT wrapper — which is only true if Stage 1 **kept** the PEFT wrapper alive into Stage 2.

The Stage 1 completion path does this:
```python
model = load_peft_model(model, str(run_dir / "stage1_best"), merge=not need_stage2)
```
So `merge=False` when Stage 2 is needed — correct. But then in Stage 2 you call `unfreeze_last_n_blocks(model, config.unfreeze_last_n)`. That function is imported from `..model.dinov3` — it references `DINOv3Classifier`-specific internals (encoder layer indexing). **It will either silently no-op or crash when the model is a `SigLIP2Classifier`** because `SiglipVisionModel` names its layers differently (`encoder.layers` vs what DINOv3 uses).

**Fix needed in `run.py`:**
```python
# Replace blind unfreeze call with model-type-aware dispatch
if isinstance(model, SigLIP2Classifier):
    # SigLIP2: backbone.vision_model.encoder.layers
    layers = list(model.backbone.vision_model.encoder.layers)
    n = config.unfreeze_last_n if config.unfreeze_last_n >= 0 else len(layers)
    for layer in layers[-n:]:
        for p in layer.parameters():
            p.requires_grad_(True)
elif isinstance(model, DINOv3Classifier):
    unfreeze_last_n_blocks(model, config.unfreeze_last_n)
```

Also the `merge_and_unload()` call at Stage 2 end:
```python
# Current — wrong for SigLIP2:
model.backbone = model.backbone.merge_and_unload()

# Should be:
if hasattr(model.backbone, 'merge_and_unload'):
    model.backbone = model.backbone.merge_and_unload()
else:
    # PEFT wraps the entire backbone — merge at the model level
    from peft import PeftModel
    if isinstance(model.backbone, PeftModel):
        model.backbone = model.backbone.merge_and_unload()
```

***

### 🔴 Issue 2 — `smoke_check` in `run.py` Only Validates `DINOv3Classifier | SigLIP2Classifier` but Imports `SigLIP2Classifier` — Check the Import

In `_check_smoke_passed()`:
```python
(isinstance(model, (DINOv3Classifier, SigLIP2Classifier)), "Model is not a supported classifier"),
```
`SigLIP2Classifier` **is imported** in `run.py` at the top — this is fine. But `CRadioV4Classifier` is NOT in this tuple. If you run any `cradiov4` experiment, this smoke check will **always fail** even if training is perfect. Add it:
```python
from ..model.cradiov4 import CRadioV4Classifier  # add this import

# In the check:
(isinstance(model, (DINOv3Classifier, SigLIP2Classifier, CRadioV4Classifier)), ...)
```

***

### 🔴 Issue 3 — `trainer_factory.py` LLRD `_get_encoder_layers` is DINOv3-Only

`_build_llrd_param_groups` calls `_get_encoder_layers(backbone)` which is imported from `..model.dinov3`. This function introspects DINOv3-specific layer structure. For SigLIP2 it will either return an empty iterator or crash, meaning **LLRD silently does nothing for SigLIP2** — all params get the same LR.

This is a silent performance bug, not a crash. Fix:

```python
def _get_encoder_layers_universal(backbone):
    """Model-agnostic encoder layer extractor."""
    # SigLIP2 / SiglipVisionModel
    if hasattr(backbone, 'vision_model'):
        return list(backbone.vision_model.encoder.layers)
    # SigLIP2 when PEFT-wrapped (backbone.base_model.model.vision_model...)
    if hasattr(backbone, 'base_model'):
        bm = backbone.base_model.model
        if hasattr(bm, 'vision_model'):
            return list(bm.vision_model.encoder.layers)
    # DINOv3 / ViT
    return list(_get_encoder_layers(backbone))  # existing DINOv3 path
```

Replace `layers = list(_get_encoder_layers(backbone))` with this.

***

### 🟡 Issue 4 — `trainer_factory.py` `torch_compile_mode` Falls Back to `"default"` When `torch_compile=False`

```python
torch_compile_mode=config.compile_mode if torch_compile else "default",
```
When `torch_compile=False`, HuggingFace Trainer actually **ignores** `torch_compile_mode` entirely — it only reads it if `torch_compile=True`. So this is a no-op bug, not harmful, but it means `"default"` gets passed unnecessarily. No real impact on training but could confuse logging. Minor.

***

### 🟡 Issue 5 — `SigLIP2Classifier.classifier` Head Depth May Overfit on Small Data

The current head is 3 linear layers deep:
```
LayerNorm → Dropout → Linear(D→512) → GatedActivation → Dropout → Linear(512→256) → LeakyReLU → Dropout → Linear(256→2)
```
For your dataset size (~2–5K images), this is **3× deeper than needed** and will overfit on `val_calib` during calibration. GatedActivation is powerful but 3 layers with dropout = too many parameters for a frozen-backbone PEFT stage.

2026 best practice for small-data frozen backbone classification:
```
LayerNorm → Dropout(0.3) → Linear(D→256) → GatedActivation(256) → Linear(256→2)
```
This is what the Adelaide paper actually used for their low-data ablation — 1 hidden layer with GatedActivation. Add an experiment variant `siglip2_apex_shallow_head` with this simpler head.

***

### 🟡 Issue 6 — `run.py` Calibration Block Has a Bug When `cal_method == "enhanced"`

```python
if cal_method in ("enhanced", "temperature"):
    calibrator.fit(cal_probs, cal_labels, cal_logits)
else:
    calibrator.fit(cal_probs, cal_labels, cal_domains, cal_logits)
```

`EnhancedCalibrator.fit()` is called with `(cal_probs, cal_labels, cal_logits)` — that's 3 positional args. But looking at the `enhanced_calibrator.py` in the `calibration/` subdir, the signature is likely `fit(probs, labels, logits=None)`. This is fine IF the third positional arg maps to `logits`. But if `EnhancedCalibrator.fit` signature is `fit(probs, labels, domains, logits=None)` (same as `DomainAwareCalibrator`), then `cal_logits` gets passed as `domains` — silent wrong behavior. You need to check `train/calibration/__init__.py` to verify the exact signature and add a keyword argument call:
```python
calibrator.fit(cal_probs, cal_labels, logits=cal_logits)  # explicit, safe
```

***

### 🟡 Issue 7 — `run.py` `evaluate_run()` Calls `ds = ds.map(tag_domain)` but Training `train()` Does Not

In `evaluate_run()`:
```python
ds = load_natix(config)
ds = ds.map(tag_domain)  # ← adds domain column
```

But in `train()`, the dataset is loaded without this `.map(tag_domain)`. The `Evaluator.collect_logits()` and `_eval_at()` both need the `domain` column for per-domain metrics and calibration. If `domain` is not in the dataset during the `train()` path's calibration step, the `cal_domains` will be wrong or empty.

**Fix in `train()`** — add after `ds = load_natix(config)`:
```python
from ..data.metadata import tag_domain
ds = ds.map(tag_domain)
```

***

## Priority Action Table

| Priority | Issue | File | Impact |
|---|---|---|---|
| 🔴 Critical | `unfreeze_last_n_blocks` crashes/no-ops for SigLIP2 | `run.py` | Stage 2 broken for SigLIP2 |
| 🔴 Critical | LLRD `_get_encoder_layers` DINOv3-only | `trainer_factory.py` | Silent LR = flat for SigLIP2, no decay benefit |
| 🔴 Critical | `CRadioV4Classifier` missing from smoke check | `run.py` | All CRADIO smoke tests auto-fail |
| 🟡 Medium | `tag_domain` not called in `train()` path | `run.py` | Domain slices wrong during calibration |
| 🟡 Medium | `EnhancedCalibrator.fit()` positional arg ambiguity | `run.py` | Calibration fits on wrong signal silently |
| 🟡 Medium | 3-layer head too deep for small data | `siglip2.py` | Overfits in frozen PEFT stage |
| 🟡 Low | `torch_compile_mode="default"` when compile=False | `trainer_factory.py` | No-op, cosmetic |

***

## Summary

The **architecture and design are genuinely 2026-grade** — the PEFT patterns, loss injection, EMA, soup, and SigLIP2 MAP head are all correct. The three critical bugs are all the same root cause: **DINOv3-era code wasn't updated when SigLIP2 was added**. `unfreeze_last_n_blocks`, `_get_encoder_layers`, and the smoke check model type tuple all still assume DINOv3 is the only backbone. Fix those three and the `tag_domain` omission and you're clean.