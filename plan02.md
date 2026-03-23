# Roadwork Classifier — Complete Plan v2

## The Full Picture

**Where you are:** Pipeline gets 91%. Old `vit-continuos.py` gets 96-97%. Top miners on leaderboard: 96-99%.

**Why:** 5 confirmed bugs + noisy data + frozen backbone. The pipeline itself is well-built (EMA, calibration, TTA, 3-way splits) — it just has bugs preventing it from working.

**NATIX validator:** `reward = (0.5 * MCC_100 + 0.5 * accuracy_10) ** 3.0` at hard threshold 0.50. Cubic scoring means going from 0.95 to 0.97 = **+6.5% reward increase** (0.857 → 0.913). Your domain-aware calibrator is the competitive edge.

---

## 5 Confirmed Bugs

| # | File | Bug | Impact |
|---|------|-----|--------|
| 1 | `model/dinov3.py:216` | `if n <= 0: return` — `n=-1` silently does nothing | Stage 2 full unfreeze never happens |
| 2 | `train/run.py:217-218` | `freeze_backbone(model)` runs unconditionally in Stage 1 | `adapter_method="none"` full FT mode broken |
| 3 | `train/run.py:290,297,384` | `config.unfreeze_last_n > 0` — when n=-1 this is FALSE | Stage 2 is SKIPPED entirely when n=-1 |
| 4 | `train/run.py:409` | Soup selection uses `ds["val_model"]` | Data leakage — same split used for training eval |
| 5 | `config/base.py:341` | `valid_range: (0, 48)` for `unfreeze_last_n` | -1 would fail validation in `__post_init__` |

**Bug #3 is critical and was missed by all previous plans.** The Stage 2 block entry checks `config.unfreeze_last_n > 0`. When you set `unfreeze_last_n=-1` (meaning "all blocks"), `-1 > 0 = False`, so Stage 2 is NEVER entered. The model gets merged with `merge=True` (line 292 — because `need_stage2` is False) and goes straight to calibration. You get Stage 1 LoRA results only.

---

## Where Clean Data Comes From

You have a data extraction pipeline that's NOT connected to the training pipeline:

```
Step 1: python extractor.py
  → Downloads natix-network-org/roadwork from HuggingFace
  → Saves to clean_dataset/positive_cases/, negative_cases/, unsure_cases/
  → Each image: JPEG (quality=90) + JSON metadata
  → Filters by: label=1 WITH scene_description → positive
                label=0 WITHOUT scene_description → negative
                mixed → unsure (review manually)

Step 2: python mover.py clean_dataset
  → Restructures into train/test split (80/20, seed=42)
  → Creates: clean_dataset/train/positive_cases/
              clean_dataset/train/negative_cases/
              clean_dataset/test/positive_cases/
              clean_dataset/test/negative_cases/

Step 3: vit-continuos.py loads with:
  dataset = load_dataset("imagefolder", data_dir="clean_dataset")
  → Gets 96-97% accuracy
```

**Right now:** `clean_dataset/` DOES NOT EXIST on disk. You need to run `extractor.py` + `mover.py` first. The roadwork_classifier pipeline has NO way to load it (missing `local_data_dir` field).

**Related extractors that exist:**
- `extractor.py` — NATIX dataset (primary)
- `zod_extractor.py` — Zenseact Open Dataset
- `nexar_extractor.py` — Nexar collision dataset

---

## What Already Works (Keep These)

| Feature | File | Status |
|---------|------|--------|
| EMA callback | `model/ema.py` | Working (decay=0.9999) |
| Domain-aware calibration | `train/calibration.py` | Working — your competitive edge |
| TTA (light/full) | `infer/tta.py` | Working |
| 3-way val split | `data/datasets.py` | Working (val_model/val_calib/test) |
| Focal loss | `model/losses.py` | Working |
| ASL loss | `model/losses.py` | Working (from timm, gamma_pos=1, gamma_neg=4) — **never used with ViT-H+** |
| CutMix/MixUp | `data/augmentation.py` | Working |
| Eval transform | `data/transforms.py` | Fixed (SmallestMaxSize + CenterCrop) |
| PEFT adapter factory | `model/adapters.py` | Working (LoRA, DoRA, DeLoRA, RSLoRA, EVA init) |
| Greedy/uniform soup | `model/soup.py` | Working (except val_model leakage bug) |
| trainer_factory.py | `train/trainer_factory.py` | Working — correctly uses `lr_partial` for stage="partial" |
| Stratified splits | `data/datasets.py` | Working — `create_stratified_splits()` and `_split_train_with_test()` both exist |

---

## All Changes (12 Steps)

### Step 1: Fix `unfreeze_last_n_blocks` for n=-1
**File:** `roadwork_classifier/model/dinov3.py` — line 214

**Before (broken):**
```python
def unfreeze_last_n_blocks(model, n: int) -> None:
    """Unfreeze last N transformer blocks. Handles PEFT-wrapped models."""
    if n <= 0:
        return
    # ... rest
```

**After:**
```python
def unfreeze_last_n_blocks(model, n: int) -> None:
    """Unfreeze last N transformer blocks. n=-1 = ALL blocks."""
    if n == 0:
        return

    freeze_backbone(model)
    backbone = _get_backbone(model)

    if n < 0:  # -1 = unfreeze ALL blocks
        for p in backbone.parameters():
            p.requires_grad = True
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Unfroze ALL backbone blocks. Trainable params: {trainable:,}")
        return

    layers = _get_encoder_layers(backbone)
    total = len(layers)

    for layer in layers[-n:]:
        for p in layer.parameters():
            p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Unfroze last {n}/{total} blocks. Trainable params: {trainable:,}")
```

### Step 2: Fix Stage 2 condition — `> 0` → `!= 0` (3 places)
**File:** `roadwork_classifier/train/run.py` — lines 290, 297, 384

**Before (broken — Stage 2 skipped when n=-1):**
```python
# Line 290
need_stage2 = (config.epochs_partial > 0 and config.unfreeze_last_n > 0)
# Line 297
if config.epochs_partial > 0 and config.unfreeze_last_n > 0 and not stage2_sentinel.exists():
# Line 384
ran_stage2 = config.epochs_partial > 0 and config.unfreeze_last_n > 0
```

**After:**
```python
# Line 290
need_stage2 = (config.epochs_partial > 0 and config.unfreeze_last_n != 0)
# Line 297
if config.epochs_partial > 0 and config.unfreeze_last_n != 0 and not stage2_sentinel.exists():
# Line 384
ran_stage2 = config.epochs_partial > 0 and config.unfreeze_last_n != 0
```

### Step 3: Fix unconditional freeze in Stage 1
**File:** `roadwork_classifier/train/run.py` — lines 214-218

**Before (broken — always freezes even for full FT):**
```python
processor, model = build_model(config)  # Fresh model
model = apply_adapter(model, config)
freeze_backbone(model)
```

**After:**
```python
processor, model = build_model(config)  # Fresh model
if config.adapter_method != "none":
    model = apply_adapter(model, config)
    freeze_backbone(model)
# else: full fine-tune — backbone stays unfrozen, all params train
```

### Step 4: Fix soup data leakage — val_model → val_calib
**File:** `roadwork_classifier/train/run.py` — line 409

**Before:**
```python
logits, labels, _ = evaluator.collect_logits(ds["val_model"])
```

**After:**
```python
logits, labels, _ = evaluator.collect_logits(ds["val_calib"])
```

### Step 5: Fix `unfreeze_last_n` valid_range to allow -1
**File:** `roadwork_classifier/config/base.py` — line 341

**Before:**
```python
unfreeze_last_n: int = field(
    default=4,
    metadata={
        "doc": "Number of transformer blocks to unfreeze in Stage 2. "
               "Only used if epochs_partial > 0.",
        "valid_range": (0, 48)
    }
)
```

**After:**
```python
unfreeze_last_n: int = field(
    default=4,
    metadata={
        "doc": "Number of transformer blocks to unfreeze in Stage 2. "
               "-1 = ALL blocks (full fine-tune). 0 = skip Stage 2.",
        "valid_range": (-1, 48)
    }
)
```

### Step 6: Add `local_data_dir` to TrainConfig
**File:** `roadwork_classifier/config/base.py` — add after `zod_data_dir` field

```python
local_data_dir: str | None = field(
    default=None,
    metadata={
        "doc": "Local imagefolder path (like clean_dataset/). "
               "If set, used INSTEAD of hf_dataset. "
               "Must have class subdirectories or train/test splits."
    }
)
```

### Step 7: Add local imagefolder loading branch
**File:** `roadwork_classifier/data/datasets.py` — in `load_natix_dataset()`

At the top of the function, before the HF load:
```python
def load_natix_dataset(config):
    if getattr(config, "local_data_dir", None):
        print(f"Loading local dataset from {config.local_data_dir}")
        raw = load_dataset("imagefolder", data_dir=str(config.local_data_dir))
        if "train" in raw and "test" in raw:
            ds = _split_train_with_test(raw, config)
        else:
            ds = create_stratified_splits(raw["train"], config)
    else:
        # ... existing HF load code unchanged
```

Both `_split_train_with_test()` and `create_stratified_splits()` already exist in datasets.py and handle the 3-way split (train/val_model/val_calib/test).

### Step 8: Fix `evaluate_run()` to load merged Stage 2 models
**File:** `roadwork_classifier/train/run.py` — in `evaluate_run()` function

Currently only loads from `stage1_best/` or `soup/`. Add Stage 2 priority:

```python
# Load best available checkpoint — Stage2 > Soup > Stage1
stage2_path = run_dir / "stage2_partial" / "full_model.pt"
soup_path = run_dir / "soup"
stage1_path = run_dir / "stage1_best"

if stage2_path.exists():
    print(f"Loading Stage 2 merged model from {stage2_path}")
    _load_full_model(model, run_dir / "stage2_partial")
elif soup_path.exists():
    print(f"Loading soup model from {soup_path}")
    model = load_peft_model(model, str(soup_path))
elif stage1_path.exists():
    print(f"Loading Stage 1 model from {stage1_path}")
    model = load_peft_model(model, str(stage1_path))
else:
    raise FileNotFoundError(f"No saved model found in {run_dir}")
```

### Step 9: Clean experiments.py — 40 → 5 experiments
**File:** `roadwork_classifier/config/experiments.py`

**Delete all 40 experiments.** Replace with 5:

```python
from dataclasses import replace
from .backbones import DINOV3_H16

# ──────────────────────────────────────────────────────────────
# 1. PRIMARY: LoRA Stage 1 → merge → full FT Stage 2
#    MIDOG 2025 winner verified + clean data + RSLoRA
# ──────────────────────────────────────────────────────────────
EXPERIMENTS["dinov3h_final"] = replace(
    DINOV3_H16,
    run_name="dinov3h_final",
    local_data_dir="clean_dataset",
    # PEFT
    adapter_method="lora",
    lora_r=8, lora_alpha=16,        # MIDOG verified
    lora_dropout=0.05,
    target_modules="auto",               # Auto-resolver tries q_proj/v_proj first, then fallbacks
    use_rslora=True,
    # Head
    pooling="cls_mean",
    head_dropout=0.2,               # MIDOG verified
    # Loss — ASL for 83/17 imbalance (better than focal for binary)
    loss_type="asl",
    label_smoothing=0.03,
    # Stage 1: LoRA (60 epochs, MIDOG verified)
    epochs_peft=60,
    lr_peft=1e-4,
    batch_size=16, grad_accum=2,    # Effective 32
    warmup_ratio=0.10,
    # Stage 2: Full FT after merge (20 epochs)
    epochs_partial=20,
    unfreeze_last_n=-1,             # ALL blocks (full fine-tune)
    lr_partial=2e-5,
    # Pipeline advantages
    use_ema=True, ema_decay=0.9999,
    use_calibration=True, calibration_method="domain_aware",
    soup_strategy="none",           # No soup for merged models
    tta_eval="light", tta_infer="auto",
    # Infrastructure
    torch_compile=False,            # Avoid Stage 2 crash
    gradient_checkpointing=True,    # Save VRAM for full FT
)

# ──────────────────────────────────────────────────────────────
# 2. COMPARISON: Pure full FT (no LoRA, like vit-continuos.py
#    but with DINOv3-H+ backbone)
# ──────────────────────────────────────────────────────────────
EXPERIMENTS["dinov3h_full_ft"] = replace(
    EXPERIMENTS["dinov3h_final"],
    run_name="dinov3h_full_ft",
    adapter_method="none",          # No LoRA — full FT from start
    lr_peft=2e-5,                   # Lower for full FT
    warmup_ratio=0.10,
    epochs_peft=40,
    epochs_partial=0,               # No Stage 2 (already full FT)
    soup_strategy="none",
)

# ──────────────────────────────────────────────────────────────
# 3. 518px native resolution — ceiling shot
#    Only run AFTER dinov3h_final works at 224px
# ──────────────────────────────────────────────────────────────
EXPERIMENTS["dinov3h_final_518"] = replace(
    EXPERIMENTS["dinov3h_final"],
    run_name="dinov3h_final_518",
    image_size=518,                 # Native DINOv3 max resolution
    batch_size=4, grad_accum=8,     # Still effective 32, but fits VRAM
    # 518px needs more conservative crop
)

# ──────────────────────────────────────────────────────────────
# 4. HF dataset fallback (when clean_dataset not available)
# ──────────────────────────────────────────────────────────────
EXPERIMENTS["dinov3h_final_hf"] = replace(
    EXPERIMENTS["dinov3h_final"],
    run_name="dinov3h_final_hf",
    local_data_dir=None,            # Use HF dataset
)

# ──────────────────────────────────────────────────────────────
# 5. Quick debug (2 epochs, no bells)
# ──────────────────────────────────────────────────────────────
EXPERIMENTS["dinov3_minimal"] = replace(
    EXPERIMENTS["dinov3h_final"],
    run_name="dinov3_minimal",
    epochs_peft=2, epochs_partial=0,
    batch_size=4, grad_accum=1,
    use_ema=False, use_calibration=False,
    soup_strategy="none",
    local_data_dir=None,            # HF data fine for debug
)
```

**Why ASL instead of Focal:** Your dataset is 83% negative / 17% positive. ASL (`gamma_pos=1, gamma_neg=4`) already exists in `losses.py` (imported from timm) but was never used with ViT-H+. It asymmetrically down-weights easy negatives harder than focal loss does, which is exactly right for your imbalance ratio.

### Step 10: Upgrade `find_errors.py` with Cleanlab confident learning
**File:** `roadwork_classifier/tools/find_errors.py`

Add after the existing error analysis (keep existing code, add cleanlab on top):

```python
# === Cleanlab Confident Learning ===
try:
    from cleanlab.filter import find_label_issues
    from cleanlab.rank import get_label_quality_scores
    import numpy as np

    # Use model's softmax predictions (already computed above)
    pred_probs = np.stack([1 - all_probs, all_probs], axis=1)  # shape: (N, 2)

    issue_indices = find_label_issues(
        labels=np.array(all_labels),
        pred_probs=pred_probs,
        return_indices_ranked_by="self_confidence",
    )
    quality_scores = get_label_quality_scores(
        labels=np.array(all_labels),
        pred_probs=pred_probs,
    )

    cleanlab_results = {
        "num_issues": len(issue_indices),
        "mislabel_rate": f"{100 * len(issue_indices) / len(all_labels):.1f}%",
        "issue_indices": issue_indices.tolist(),
        "lowest_quality_indices": np.argsort(quality_scores)[:20].tolist(),
    }

    with open(run_dir / "cleanlab_issues.json", "w") as f:
        json.dump(cleanlab_results, f, indent=2)

    print(f"Cleanlab: {len(issue_indices)} label issues "
          f"({100 * len(issue_indices) / len(all_labels):.1f}% mislabel rate)")

except ImportError:
    print("cleanlab not installed — run: pip install cleanlab>=2.7.0")
```

### Step 11: Add `cleanlab` to requirements
**File:** `roadwork_classifier/requirements.txt` or `setup.cfg`

Add: `cleanlab>=2.7.0`

### Step 12: Create clean_dataset (manual step)
**Commands:**
```bash
cd /home/sina/projects/driver
python extractor.py          # Downloads from HF → clean_dataset/
python mover.py clean_dataset # Restructures into train/test for imagefolder
```

Verify structure:
```
clean_dataset/
  train/
    positive_cases/
      img001.jpg ...
    negative_cases/
      img001.jpg ...
  test/
    positive_cases/
      img001.jpg ...
    negative_cases/
      img001.jpg ...
```

---

## Files Modified Summary

| File | Changes |
|------|---------|
| `model/dinov3.py` | Fix `unfreeze_last_n_blocks` for n=-1 |
| `train/run.py` | Fix Stage 2 condition (3 places), fix unconditional freeze, fix soup leakage, fix `evaluate_run()` |
| `config/base.py` | Fix `unfreeze_last_n` valid_range, add `local_data_dir` field |
| `data/datasets.py` | Add local imagefolder loading branch |
| `config/experiments.py` | Replace 40 experiments with 5 |
| `tools/find_errors.py` | Add cleanlab confident learning |

---

## Execution Order

### Phase 0: Create Clean Data (no GPU needed)
```bash
cd /home/sina/projects/driver
python extractor.py
python mover.py clean_dataset
# Verify: ls clean_dataset/train/positive_cases/ | wc -l
```

### Phase 1: Apply All Code Fixes (no GPU needed)
Apply Steps 1-8 above (5 bug fixes + 2 new features + 1 eval fix).

Verify eval transform is correct:
```bash
python3 -c "
from roadwork_classifier.data.transforms import build_eval_transform
import inspect
print(inspect.getsource(build_eval_transform))
"
# Must show SmallestMaxSize + CenterCrop
```

### Phase 2: Training Runs

| # | Command | What Happens | Expected Accuracy | VRAM |
|---|---------|-------------|-------------------|------|
| 1 | `python -m roadwork_classifier.train.run train --experiment dinov3_minimal` | Smoke test all fixes | Any (2 epochs) | ~16GB |
| 2 | `python -m roadwork_classifier.train.run train --experiment dinov3h_final_hf` | LoRA→merge→full FT on HF data | 92-95% | ~36GB |
| 3 | `python -m roadwork_classifier.tools.find_errors --run runs/dinov3h_final_hf` | Cleanlab → identify noisy labels | — | ~8GB |
| 4 | Review `cleanlab_issues.json`, manually remove worst mislabeled from `clean_dataset/` | | | |
| 5 | `python -m roadwork_classifier.train.run train --experiment dinov3h_final` | **MAIN RUN** — LoRA→merge→full FT on clean data | **96-98%** | ~40GB |
| 6 | `python -m roadwork_classifier.train.run train --experiment dinov3h_full_ft` | Pure full FT comparison | **96-99%** | ~44GB |
| 7 | `python -m roadwork_classifier.train.run eval --run runs/dinov3h_final` | Calibrated NATIX score | | |
| 8 | (Optional) `python -m roadwork_classifier.train.run train --experiment dinov3h_final_518` | 518px ceiling shot | **97-99%** | ~48GB |

Take whichever of Run 5, 6, or 8 is highest. Calibrate. Deploy.

### Phase 3: If OOM on Stage 2 Full FT
```python
# Already in config:
gradient_checkpointing=True  # Saves ~30% VRAM

# If still OOM, reduce batch:
batch_size=8, grad_accum=4   # Same effective 32, less VRAM
```

---

## Expected Accuracy Progression

| Step | What Changes | Expected Accuracy |
|------|-------------|-------------------|
| Current pipeline (LoRA-only, noisy data) | Nothing | 91% |
| Fix 5 bugs (no retraining) | Bugs fixed | — |
| `dinov3h_final_hf` (LoRA→FT, HF data) | Fixed Stage 2 actually runs | 92-95% |
| After cleanlab label removal | Noisy labels removed | +1-3% |
| `dinov3h_final` (LoRA→FT, clean data) | Clean data + full FT | **96-98%** |
| `dinov3h_full_ft` (pure full FT, clean data) | No LoRA overhead | **96-99%** |
| + EMA (built-in) | Weight averaging | +0.2-0.5% |
| + Domain-aware calibration | NATIX threshold edge | Score boost |
| `dinov3h_final_518` (518px) | Native resolution | +0.5-1% |

---

## 2026 Research Backing

| Decision | Source | Result |
|----------|--------|--------|
| LoRA → merge → full FT | [PreLoRA (arXiv 2509.21619)](https://arxiv.org/abs/2509.21619) | Hybrid preserves accuracy, reduces compute 3x |
| DINOv3-H+ LoRA r=8, q_proj+v_proj | [MIDOG 2025 Winner (arXiv 2508.21041)](https://arxiv.org/abs/2508.21041) | SOTA cross-domain with 1.3M trainable params |
| LoRA intruder dimensions → must merge+FT | NeurIPS 2025 "LoRA vs Full FT: Illusion of Equivalence" | LoRA creates orthogonal singular vectors that hurt accuracy |
| Greedy soup +0.5-0.7% | Wortsman et al. ICML 2022, confirmed Feb 2026 | Consistent improvement over best single checkpoint |
| EMA decay=0.9999 | NeurIPS 2024 systematic study | EMA always outperforms last iterate |
| Cleanlab confident learning | MIT DCAI 2024 | Outperforms MentorNet/Co-Teaching by 30% at 40% noise |
| ASL > Focal for imbalanced binary | [ICCV 2021 ASL paper](https://arxiv.org/pdf/2009.14119) | gamma_neg=4 down-weights easy negatives harder |
| cls_mean pooling | DINOv3 Semantic Selection Gap, Feb 2026 arXiv | Patch tokens carry complementary spatial info |
| RSLoRA | PEFT library (use_rslora=True) | Scales alpha/sqrt(r) instead of alpha/r — stabilizes higher ranks |
| 518px native DINOv3 | DINOv3 architecture spec | Native patch-compatible resolutions: 224, 384, 518 |

---

## NATIX Score Math

```
reward = (0.5 * MCC_100 + 0.5 * accuracy_10) ^ 3.0

| Calibrated score | NATIX reward |
|-----------------|-------------|
| 0.91 (current)  | 0.754       |
| 0.95 (bug fixes)| 0.857       |
| 0.97 (clean+FT) | 0.913       |
| 0.99 (518px+all)| 0.970       |
```

The cubic exponent means **every 2% accuracy gain is worth ~6% more reward at the top**. Your domain-aware calibrator at threshold 0.50 is the feature most likely not replicated by other miners.

---

## Quick Checklist

```
PHASE 0 — DATA (before any training)
[ ] Run python extractor.py
[ ] Run python mover.py clean_dataset
[ ] Verify clean_dataset/train/ has positive_cases/ and negative_cases/

PHASE 1 — 5 BUG FIXES + 3 FEATURES
[ ] dinov3.py: n=-1 → unfreeze all blocks
[ ] run.py: Stage 2 condition > 0 → != 0 (3 places: lines 290, 297, 384)
[ ] run.py: freeze only when adapter_method != "none"
[ ] run.py: soup uses val_calib not val_model
[ ] base.py: unfreeze_last_n valid_range (0,48) → (-1,48)
[ ] base.py: add local_data_dir field
[ ] datasets.py: add imagefolder load branch
[ ] run.py: evaluate_run() loads Stage 2 > soup > Stage 1

PHASE 2 — EXPERIMENTS
[ ] Clean experiments.py: 40 → 5 experiments
[ ] Upgrade find_errors.py with cleanlab

PHASE 3 — TRAINING (in order)
[ ] Smoke: dinov3_minimal
[ ] HF baseline: dinov3h_final_hf
[ ] Cleanlab: find_errors → review → clean dataset
[ ] MAIN: dinov3h_final (clean data, LoRA→merge→full FT)
[ ] COMPARE: dinov3h_full_ft (pure full FT)
[ ] EVAL: calibrate winner
[ ] OPTIONAL: dinov3h_final_518 (518px ceiling shot)
```
