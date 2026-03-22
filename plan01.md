# Roadwork Classifier 2026 — Complete Plan

> Binary image classification for Bittensor subnet 72 (NATIX StreetVision).
> Target: push from 97% to 99%+ accuracy. March 2026.

---

## 1. Where We Are Now

| Model | Accuracy | Notes |
|---|---|---|
| C-RADIOv4-H (653M params, dual-head) | 97.0% | Best result so far |
| ViT-base double fine-tuned (colleague) | 96.58% | Simple approach, strong |
| SigLIP2-base (our attempt) | 95.10% | Wrong model type (contrastive) |

**Data**: ~8,400 images from `natix-network-org/roadwork` on HuggingFace. Mix of real dashcam + SDXL synthetic. Class imbalance: ~83% positive, ~17% negative. Current extractor.py filters aggressively (label + description match), leaving only ~5,400 usable images.

**Problem**: The gap from 97% to 99% is NOT a backbone problem. It is a **system problem** — data quality, evaluation quality, calibration, and training strategy all matter more than swapping one backbone for another.

---

## 2. Core Strategy

### PEFT-First, Not Full-FT-First

CVPR 2025 evidence: PEFT consistently outperforms full fine-tuning on all 19 tested visual tasks. Less overfitting, better distribution shift robustness. For our small, noisy, mixed real+synthetic dataset, PEFT is strictly better as the default path.

### Multi-Backbone Benchmarking

We already have C-RADIOv4-H at 97%. Any new system MUST beat that under the **same split, same metrics, same thresholding, same TTA policy**. Build one framework that supports both DINOv3 and C-RADIOv4-H so we can compare fairly.

### Eval + Data Quality Over Architecture Tricks

The last 2% usually comes from:
- Fixing mislabeled samples
- Removing train/test leakage (near-duplicates)
- Better calibration and threshold selection
- Domain-aware evaluation (real vs synthetic)
- Error mining and targeted retraining

NOT from yet another optimizer or adapter variant.

### Calibration Strategy: Domain-Aware Ensemble (not simple temperature scaling)

The project has three production-grade calibration files from a prior project:
- `enhanced_calibrator.py` — Venn-ABERS + Beta + Platt + ATS-CP ensemble, auto-weighted
- `ats_cp.py` — Adaptive Temperature Scaling + Conformal Prediction (95% statistical coverage)
- `domain_aware_calibrator.py` — separate calibrators for real vs synthetic images

These replace simple temperature scaling. Venn-ABERS achieves best log-loss improvement (-14.17%) across 150+ datasets (arxiv 2601.19944, Jan 2026). Domain-aware calibration is critical because synthetic images have systematically different confidence distributions than real ones — a single calibrator cannot fix both.

Port them into `roadwork_classifier/train/calibration/` as-is with minimal adaptation.

### Label Quality: Cleanlab over Manual Loss Ranking

Use Cleanlab's Confident Learning algorithm for label noise detection instead of manual high-loss ranking. Cleanlab cross-references predicted probabilities with actual labels to identify systematic noise, not just hard examples. Validated on medical and natural image datasets to safely improve model performance.

### Hard Negative Mining Loop

After Stage 1 training, collect top-200 highest-confidence false positives. Oversample these 2-3x in Phase E retraining. This is the main source of false positives for roadwork vs non-roadwork.

---

## 3. Project Structure

```
roadwork_classifier/
  __init__.py
  requirements.txt

  config/
    __init__.py
    base.py               # TrainConfig dataclass — single source of truth
    backbones.py           # Per-backbone config presets (dinov3, cradiov4)
    experiments.py         # Named experiment configs for reproducibility

  data/
    __init__.py
    datasets.py            # Load Natix HF, normalize labels, attach metadata
    splits.py              # Reproducible stratified splits, save indices to JSON
    transforms.py          # Albumentations train/eval pipelines
    collators.py           # CutMix/MixUp collator (optional, config-driven)
    quality.py             # Duplicate detection, label noise detection
    metadata.py            # Source tagging (real/synthetic/unknown)

  model/
    __init__.py
    registry.py            # build_model("dinov3", config) dispatcher
    dinov3.py              # DINOv3-L/16 via HF AutoModel
    cradiov4.py            # C-RADIOv4-H wrapper (same interface)
    adapters.py            # LoRA / DeLoRA factory via PEFT 0.18
    heads.py               # Classification head (LayerNorm -> Dense -> GELU -> Dropout -> Dense)
    losses.py              # FocalLoss (hard + soft labels), weighted CE
    ema.py                 # EMA as TrainerCallback
    soup.py                # Uniform + greedy model soup

  train/
    __init__.py
    trainer_factory.py     # Build Trainer with compute_loss_func hook (v5)
    evaluator.py           # Full eval: no-TTA, TTA, raw, calibrated, per-slice
    metrics.py             # Threshold sweep, MCC, balanced_accuracy, confusion matrix
    calibration/
      __init__.py          # select_best_calibration() fallback logic
      enhanced_calibrator.py  # Venn-ABERS + Beta + Platt + ATS-CP ensemble (ported)
      ats_cp.py            # Adaptive Temperature Scaling + Conformal Prediction (ported)
      domain_aware_calibrator.py  # Per-domain calibrators: real vs synthetic (ported)
      platt_scaling.py     # Simple LogisticRegression on logits (new, required by enhanced)
    callbacks.py           # EMA callback, early stopping config
    run.py                 # Orchestrator: smoke -> PEFT -> partial unfreeze -> soup -> eval

  infer/
    __init__.py
    tta.py                 # ClassificationTTA (adapted from optimizations_2026/)
    predict.py             # Load run, TTA, threshold, return dict + CLI

  reports/
    __init__.py
    export.py              # Save all metrics/configs as JSON artifacts
    error_mining.py        # FP/FN/uncertain sample export
    galleries.py           # HTML/markdown visual galleries for error review

  runs/                    # Auto-created per experiment
```

---

## 4. Config System

### 4.1 `config/base.py` — TrainConfig

Single dataclass. Zero hardcoded values anywhere else.

```
# BACKBONE
model_name          = "facebook/dinov3-vitl16-pretrain-lvd1689m"
backbone_type       = "dinov3"          # "dinov3" | "cradiov4"
image_size          = 224               # DINOv3 pretrained at 256, HF processor crop_size=224
                                        # 384 is NOT a native DINOv3 resolution — use 224 or 518
pooling             = "cls"             # "cls" | "mean" | "cls_mean"
                                        # cls = CLS token only (default, standard for DINOv3)
                                        # mean = mean of patch tokens (skip CLS + 4 register tokens)
                                        # cls_mean = concat CLS + mean → 2x hidden_size
drop_path_rate      = 0.1               # Only matters when backbone is UNFROZEN (Stage 2+)
                                        # Irrelevant on frozen backbone (Stage 1 PEFT) — stochastic depth
                                        # only affects training gradient flow through unfrozen layers

# ADAPTER (PEFT)
adapter_method      = "lora"            # "lora" | "dora" | "delora" | "none"
lora_r              = 8
lora_alpha           = 16               # int, not float — PEFT expects integer
lora_dropout        = 0.05
target_modules      = "auto"              # "auto" | "all-linear" | explicit list e.g. ["q_proj","v_proj"]
                                        # "auto" = resolved at runtime from actual backbone module names
                                        # Tries ["q_proj","v_proj"] → ["query","value"] → "all-linear"
                                        # Result persisted to resolved_target_modules.json for reproducibility
init_lora_weights   = True               # True (default Kaiming) | "eva" (data-driven SVD redistribution)
num_labels          = 2
head_dropout        = 0.1               # Dropout in classification head
label_smoothing     = 0.05              # ε for noisy label robustness (applied in loss)

# DATA
hf_dataset          = "natix-network-org/roadwork"
use_zod             = False
zod_data_dir        = "clean_dataset_zod"
val_model_split     = 0.10              # For epoch eval, early stopping, checkpoint selection, soup
val_calib_split     = 0.10              # For calibration + threshold sweep (prevents leakage)
test_split          = 0.10
seed                = 42

# TRAINING STAGES
epochs_smoke        = 1                 # Stage 0: sanity check
epochs_peft         = 30                # Stage 1: PEFT only
epochs_partial      = 20                # Stage 2: partial unfreeze (if needed)
unfreeze_last_n     = 4                 # How many blocks to unfreeze in Stage 2

# OPTIMIZER
lr_peft             = 1e-4              # Stage 1 LR (MIDOG 2025 winner setting)
lr_partial          = 2e-5              # Stage 2 LR
batch_size          = 16
grad_accum          = 2                 # Effective batch = 32
weight_decay        = 0.05
warmup_ratio        = 0.05
lr_scheduler        = "cosine"
grad_clip           = 1.0

# LOSS
focal_alpha         = 0.25
focal_gamma         = 2.0
loss_type           = "focal"           # "focal" | "asl" | "ce" | "weighted_ce"
                                        # label_smoothing applied inside focal/ASL when > 0

# AUGMENTATION
mixing_mode         = "none"            # "none" | "mixup" | "cutmix" | "both"
use_coarse_dropout  = False
use_blur            = True

# EMA
use_ema             = True
ema_decay           = 0.9999

# SOUP
soup_strategy       = "greedy"          # "none" | "uniform" | "greedy"
save_top_k          = 5

# CALIBRATION
use_calibration     = True              # Temperature scaling after training

# TTA
tta_eval            = "light"           # "off" | "light" | "full"
tta_infer           = "auto"            # "off" | "light" | "full" | "auto"
tta_scales          = [0.8, 1.0, 1.2]
tta_hflip           = True
tta_uncertainty_threshold = 0.15        # for auto TTA: fire if uncertainty > this

# TRAINING INFRA
bf16                = True
torch_compile       = True
compile_mode        = "reduce-overhead"
gradient_checkpointing = True           # Trainer handles via TrainingArguments; enable_input_require_grads() called BEFORE get_peft_model()
early_stopping      = 10
output_root         = "runs"
run_name            = "dinov3_lora_v1"
report_to           = "tensorboard"
```

### 4.2 `config/backbones.py` — Per-Backbone Presets

```
DINOV3_L16:
  model_name       = "facebook/dinov3-vitl16-pretrain-lvd1689m"
  hidden_size      = 1024               # ViT-L (ViT-B=768, ViT-S=384)
  image_size       = 224                # HF processor crop_size=224; pretrained at 256
  patch_size       = 16
  num_registers     = 4                 # DINOv3 has 4 register tokens after CLS
  drop_path_rate   = 0.1               # Only relevant when backbone unfrozen (Stage 2+)
  target_modules   = "auto"                  # Resolved at runtime; DINOv3 ViT uses q_proj/v_proj

DINOV3_B16:                              # Fallback if VRAM tight
  model_name       = "facebook/dinov3-vitb16-pretrain-lvd1689m"
  hidden_size      = 768
  image_size       = 224
  patch_size       = 16
  num_registers     = 4
  drop_path_rate   = 0.1
  target_modules   = "auto"

CRADIOV4_H:
  model_name       = "nvidia/C-RADIOv4-H"
  image_size       = 432                 # CHECK: verify against existing cradiov4_classifier.py
  drop_path_rate   = 0.0
  adapter_method   = "none"             # C-RADIO uses full FT baseline
```

### 4.3 `config/experiments.py` — Named Experiments

```
dinov3_lora_baseline:     backbone=dinov3, adapter=lora, mixing=none
dinov3_dora_baseline:     backbone=dinov3, adapter=dora, mixing=none
dinov3_delora_baseline:   backbone=dinov3, adapter=delora, mixing=none  # requires PEFT >= 0.14
dinov3_lora_cutmix:       backbone=dinov3, adapter=lora, mixing=cutmix
dinov3_lora_asl:          backbone=dinov3, adapter=lora, loss=asl       # ASL vs focal ablation
dinov3_eva_lora:          backbone=dinov3, adapter=lora, init_lora_weights="eva"  # EVA: data-driven rank redistribution
dinov3_layer_aware:       backbone=dinov3, adapter=lora, rank_pattern={...}       # Per-layer r and alpha
dinov3_lora_partial:      backbone=dinov3, adapter=lora, unfreeze_last_n=4
cradiov4_full_ft:         backbone=cradiov4, adapter=none, full FT baseline
dinov3_lora_calibrated:   backbone=dinov3, adapter=lora, calibration=True
dinov3_lora_soup_tta:     backbone=dinov3, adapter=lora, soup=greedy, tta=full
```

---

## 5. Data Pipeline

### 5.1 `data/datasets.py` — Loading

- Load `natix-network-org/roadwork` from HuggingFace via `datasets.load_dataset()`
- Normalize labels to `0` (negative) / `1` (roadwork)
- Attach metadata columns: `source_dataset`, `domain_type` (real/synthetic/unknown)
- When `use_zod=True`: load ZOD via `load_dataset("imagefolder", data_dir=...)`, merge into train only
- Use `.with_transform()` for lazy per-batch transforms (no disk materialization)

### 5.2 `data/splits.py` — Reproducible Splits

- Stratified train/val/test with **3-way val split** to prevent data leakage:
  - `train` (70%) → training
  - `val_model` (10%) → epoch-level eval, early stopping, checkpoint selection, greedy soup
  - `val_calib` (10%) → calibration fitting + threshold sweep (NEVER seen during training/soup)
  - `test` (10%) → final reporting only, never touched during development
  - Using the same val set for soup selection AND calibration inflates reported accuracy
- Save exact indices to `split_manifest.json` — never silently regenerate
- If near-duplicates are detected, group them into same split to prevent leakage
- Val and test are always Natix-only (even when ZOD is added to train)

### 5.3 `data/transforms.py` — Albumentations

**Train** (strong, road-scene-safe):
```
RandomResizedCrop(size=(image_size, image_size), scale=(0.5, 1.0))  # size must be tuple (H,W) in albu 2.0+; 0.5 is standard for scene classification
HorizontalFlip(p=0.5)
RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3)
HueSaturationValue(hue_shift=5, sat_shift=20, val_shift=20, p=0.3)
GaussianBlur(blur_limit=3, p=0.2)
CoarseDropout(num_holes_range=(1,8), hole_height_range=(0.05,0.1), hole_width_range=(0.05,0.1), fill=128, p=0.1)  # fill=128 (gray) not 0 (black) — black patches create artificial dark features; albumentations 2.0+ API
Normalize(mean=processor.image_mean, std=processor.image_std)
ToTensorV2()
```

**Eval** (deterministic):
```
Resize(size)
CenterCrop(size)
Normalize(mean=processor.image_mean, std=processor.image_std)
ToTensorV2()
```

Rules:
- No vertical flips (roads are horizontal)
- No aggressive rotation (max 10 degrees if any)
- All randomness in train only
- Configurable via flags: `use_coarse_dropout`, `use_blur`

### 5.4 `data/collators.py` — CutMix/MixUp

- `mixing_mode = none | mixup | cutmix | both` (config-driven, NOT always-on)
- MixUp: Beta(0.2, 0.2) interpolation, soft labels
- CutMix: random bbox paste, soft labels proportional to area
- When active, loss must handle soft labels via manual `-(labels * log_softmax).sum(-1)` with focal weighting
  (NOT `F.binary_cross_entropy_with_logits` — that's for single-label binary, not 2-class soft targets)
- **Default: OFF**. Enable only after measuring it helps on val

### 5.5 `data/quality.py` — Data Quality (CRITICAL)

This is the most important module for reaching 99%.

**Exact duplicate detection:**
- MD5 hash of raw file bytes
- Export: `data_quality/exact_duplicates.json`

**Near-duplicate detection:**
- Perceptual hash (pHash/dHash via `imagehash`)
- Optionally: embedding cosine similarity using backbone features
- Export: `data_quality/near_duplicates.json`
- **Check cross-split leakage**: flag any near-duplicates that span train/val or train/test

**Label noise detection via Cleanlab:**
- **CRITICAL**: Cleanlab requires **out-of-fold** (cross-validated) probabilities, NOT in-distribution train probs.
  Passing probs from a model trained on the same data gives garbage results.
- **Option A (best, for our 4320 train images)**: 5-fold stratified CV on train set.
  For each fold: train lightweight 5-epoch model on fold-train, collect probs on fold-val.
  Concatenate all out-of-fold probs → pass to `find_label_issues()`.
- **Option B (practical shortcut)**: Use Stage 1 checkpoint to collect probs on held-out `val_calib` only.
  Valid for val-set label review, but NOT a substitute for train-set OOF probs.
  For train-set label cleaning, use 5-fold OOF predictions only (Option A).
- **Recommendation**: Start with Option B on val_calib. If >20 issues found, run full Option A on train.
- **Two-phase Cleanlab scan** (catches more issues):
  - **CRITICAL**: `pred_probs` must be 2D shape `(N, 2)` — both class columns from `softmax(logits, axis=-1)`
    Do NOT slice to `[:, 1]` (1D) — Cleanlab crashes or gives wrong results with 1D array
  - Phase 1: `find_label_issues(labels, pred_probs_2d, filter_by="prune_by_noise_rate")` — aggressive
  - Phase 2: `find_label_issues(labels, pred_probs_2d, filter_by="both")` — conservative
  - Union of both phases gives best recall for noisy labels
- Use `cleanlab.rank.get_label_quality_scores(labels, pred_probs)`
- This is much better than manual loss-ranking because loss is also high for genuinely hard examples, not just mislabeled ones
- Export: `data_quality/label_issues.json` (ranked list of likely mislabeled images)
- Export: `data_quality/label_quality_scores.csv` (score per image, 0=bad, 1=clean)
- Export: `data_quality/dataset_health_score.json` (overall quality score)

Source: [Cleanlab tutorial](https://docs.cleanlab.ai/v2.2.0/tutorials/indepth_overview.html)

**Hard negative mining:**
- After Stage 1 training, run model over all negative-labeled images
- Collect negatives where model predicts roadwork with probability > 0.3
- These are the hardest false positives — visually similar to roadwork
- Sort by confidence descending, export top-200
- Export: `data_quality/hard_negatives.json`
- In Phase E retraining: oversample these 2-3x in training data

**Uncertain sample export:**
- Predictions within 0.1 of threshold
- Export: `data_quality/uncertain_samples.json`

### 5.6 `data/metadata.py` — Domain Tagging

- Tag each image: `real` | `synthetic` | `unknown`
- Infer from filename, HF metadata, or description field if available
- This enables per-domain evaluation which is essential for understanding the real/synthetic shift

---

## 6. Model System

### 6.1 `model/registry.py` — Model Factory

```python
def build_model(backbone_name: str, config) -> tuple[processor, model]:
    if backbone_name == "dinov3":
        return build_dinov3(config)
    elif backbone_name == "cradiov4":
        return build_cradiov4(config)
    raise ValueError(f"Unknown backbone: {backbone_name}")
```

### 6.2 `model/dinov3.py` — DINOv3-L/16 (Custom Head Required)

**CRITICAL**: There is NO `DINOv3VitForImageClassification` in transformers. DINOv3 ViT only
provides `DINOv3ViTModel` (backbone) and `DINOv3ViTBackbone`. You MUST build a custom classifier.

```python
from transformers.modeling_outputs import SequenceClassifierOutput

class DINOv3Classifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pooling = config.pooling  # "cls" | "mean" | "cls_mean"
        self.backbone = AutoModel.from_pretrained(
            config.model_name,
            torch_dtype=torch.bfloat16,
        )
        # Read register count from loaded config — not hardcoded
        # DINOv3 ViT-B/L both have 4, but read dynamically for safety
        self.num_registers = getattr(self.backbone.config, "num_register_tokens", 4)
        hidden_size = self.backbone.config.hidden_size  # 1024 for ViT-L, 768 for ViT-B
        head_input_size = hidden_size * 2 if self.pooling == "cls_mean" else hidden_size
        self.classifier = nn.Sequential(
            nn.LayerNorm(head_input_size),
            nn.Dropout(p=config.head_dropout),
            nn.Linear(head_input_size, config.num_labels),
        )

    def forward(self, pixel_values, labels=None):
        outputs = self.backbone(pixel_values=pixel_values)
        hidden = outputs.last_hidden_state
        # Use pooler_output if available (safer — handles eval/train mode differences)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            cls_token = outputs.pooler_output
        else:
            cls_token = hidden[:, 0]  # CLS token at position 0

        if self.pooling == "cls":
            features = cls_token
        elif self.pooling == "mean":
            # Skip CLS (idx 0) + 4 register tokens (idx 1-4) → patch tokens start at idx 5
            patch_tokens = hidden[:, 1 + self.num_registers :]
            features = patch_tokens.mean(dim=1)
        elif self.pooling == "cls_mean":
            patch_tokens = hidden[:, 1 + self.num_registers :]
            features = torch.cat([cls_token, patch_tokens.mean(dim=1)], dim=-1)

        logits = self.classifier(features)
        # Return SequenceClassifierOutput for HF Trainer compatibility
        return SequenceClassifierOutput(logits=logits)
```

- Load processor via `AutoImageProcessor.from_pretrained(config.model_name)`
- `freeze_backbone()`: freeze `self.backbone` params, keep `self.classifier` trainable
- `unfreeze_last_n_blocks(n)`: unfreeze `self.backbone.encoder.layer[-n:]`
- `gradient_checkpointing`: `enable_input_require_grads()` called BEFORE `get_peft_model()`; Trainer handles `gradient_checkpointing_enable()` via TrainingArguments
- DINOv3 ViT attention layers use `q_proj`, `k_proj`, `v_proj`, `o_proj` (confirmed transformers v5.3.0 source)
  But use `target_modules="auto"` to resolve at runtime — never hardcode assumptions about layer names
- **Return type**: `SequenceClassifierOutput(logits=logits)` — NOT a plain dict.
  HF Trainer expects this output type with `.logits` attribute for `compute_loss_func` and metrics.
- DINOv3 has 4 register tokens (positions 1-4 in hidden_state). When using mean pooling,
  skip first 5 tokens: 1 CLS + 4 registers. Patch tokens start at index 5.

Source: [algofly.ai DINOv3 classification tutorial](https://algofly.ai/blog/how-to-train-an-image-classification-model-with-dinov3-on-a-custom-dataset), [DINOv3 paper](https://arxiv.org/html/2508.10104v1)

### 6.3 `model/cradiov4.py` — C-RADIOv4-H Wrapper

- Wrap existing `cradiov4_classifier.py` dual-head architecture
- Same interface as dinov3: `forward(pixel_values) -> logits`
- Same processor pipeline
- This lets us compare C-RADIO vs DINOv3 under identical eval

### 6.4 `model/adapters.py` — PEFT Factory

**CRITICAL**: PEFT wraps `model.backbone` ONLY, not the full `DINOv3Classifier`.
The classifier head lives outside PEFT scope — save/load it separately.

```python
import json
import os
import torch.nn as nn
from peft import LoraConfig, get_peft_model, TaskType
try:
    from peft import DeloraConfig
    DELORA_AVAILABLE = True
except ImportError:
    DELORA_AVAILABLE = False

# Runtime target module resolution — eliminates hardcoded assumptions
PREFERRED_TARGET_CANDIDATES = [
    ["q_proj", "v_proj"],          # DINOv3 ViT (confirmed from transformers v5.3.0 source)
    ["query", "value"],            # DINOv2 / classic ViT
    ["query", "key", "value"],     # Broader classic ViT variant
]

def resolve_target_modules(backbone, target_modules):
    """Resolve 'auto' target_modules from actual backbone linear layer names."""
    if isinstance(target_modules, list):
        return target_modules
    if target_modules == "all-linear":
        return "all-linear"

    linear_names = [n for n, m in backbone.named_modules() if isinstance(m, nn.Linear)]

    if target_modules == "auto":
        for candidate in PREFERRED_TARGET_CANDIDATES:
            if all(any(n.endswith(s) for n in linear_names) for s in candidate):
                return candidate
        return "all-linear"  # safe fallback

    raise ValueError(f"Unsupported target_modules: {target_modules}")

def apply_adapter(model: DINOv3Classifier, config):
    if config.adapter_method == "none":
        return model

    # 1. Resolve target modules from actual backbone
    resolved = resolve_target_modules(model.backbone, config.target_modules)
    # Persist for reproducibility
    out_path = os.path.join(config.output_root, config.run_name)
    os.makedirs(out_path, exist_ok=True)
    with open(os.path.join(out_path, "resolved_target_modules.json"), "w") as f:
        json.dump({
            "resolved": resolved,
            "all_linear": [n for n, m in model.backbone.named_modules() if isinstance(m, nn.Linear)],
        }, f, indent=2)

    # 2. Build adapter config
    if config.adapter_method == "delora" and DELORA_AVAILABLE:
        adapter_config = DeloraConfig(
            r=config.lora_r, lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout,
            target_modules=resolved, bias="none", task_type=TaskType.FEATURE_EXTRACTION,
        )
    else:
        extra_kwargs = {}
        if getattr(config, "init_lora_weights", None) == "eva":
            from peft import EvaConfig
            extra_kwargs["init_lora_weights"] = "eva"
            extra_kwargs["eva_config"] = EvaConfig(
                rho=2.0,
                whiten=True,                   # beneficial for vision domain
                adjust_scaling_factors=True,   # normalize gradient scale across layers
                use_label_mask=False,          # REQUIRED for image classification
            )
        if getattr(config, "rank_pattern", None):
            extra_kwargs["rank_pattern"] = config.rank_pattern
        if getattr(config, "alpha_pattern", None):
            extra_kwargs["alpha_pattern"] = config.alpha_pattern

        adapter_config = LoraConfig(
            r=config.lora_r, lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout,
            target_modules=resolved, bias="none",
            use_dora=(config.adapter_method == "dora"),
            task_type=TaskType.FEATURE_EXTRACTION,
            **extra_kwargs,
        )

    # 3. enable_input_require_grads BEFORE get_peft_model (PEFT maintainer recommended)
    model.backbone.enable_input_require_grads()

    # 4. Wrap BACKBONE only — classifier head is outside PEFT
    model.backbone = get_peft_model(model.backbone, adapter_config)
    model.backbone.print_trainable_parameters()

    # NOTE: gradient_checkpointing_enable() handled by Trainer via TrainingArguments
    return model
```

- `modules_to_save` is NOT used — classifier lives on `model.classifier`, outside PEFT
- Default: LoRA (guaranteed stable in PEFT 0.18 for vision)
- Optional: DoRA (`use_dora=True` in LoraConfig) — weight-decomposed, better for domain shift
- Optional: DeLoRA (`DeloraConfig`, separate class, PEFT >= 0.14) — Frobenius-norm bounded
- Optional: EVA LoRA (`init_lora_weights="eva"` + `EvaConfig(rho=2.0, whiten=True)`) — data-driven
  rank redistribution based on SVD of activations on real data. After `get_peft_model()`,
  call `initialize_lora_eva_weights(model, dataloader)` with vision-specific prepare functions.
  - `whiten=True` is recommended for vision domain (per PEFT docs)
  - `use_label_mask=False` is REQUIRED for image classification (default `True` is for language models)
  - `adjust_scaling_factors=True` (default) normalizes gradient scale across differently-ranked layers
  - Must override `prepare_model_inputs_fn` and `prepare_layer_inputs_fn` — defaults use attention
    mask filtering which is wrong for vision (no padding tokens in images)
- Optional: Per-layer rank/alpha (`rank_pattern`, `alpha_pattern` dicts in LoraConfig) — assign
  higher rank to later layers that are more task-specific (e.g., layers 20-23 get r=16, rest get r=8)
- Save: `model.backbone.save_pretrained()` + `torch.save(model.classifier.state_dict())`
- Load: `PeftModel.from_pretrained(backbone)` + load classifier head separately
- For inference: `model.backbone.merge_and_unload()` fuses adapter weights (zero overhead)

Source: [PEFT custom models guide](https://huggingface.co/docs/peft/en/developer_guides/custom_models), [PEFT DeLoRA](https://github.com/huggingface/peft/blob/main/src/peft/tuners/delora/config.py)

### 6.5 `model/heads.py` — Classification Head

Now needed for BOTH DINOv3 and C-RADIOv4-H since DINOv3 has no built-in classification class.
DINOv3 head: `LayerNorm(hidden_size) -> Dropout(0.1) -> Linear(hidden_size, num_labels)`
C-RADIOv4-H: existing dual-head from `cradiov4_classifier.py`

### 6.6 `model/losses.py` — Loss Functions

**FocalLoss** (default):
- `alpha=0.25, gamma=2.0`
- Hard labels: `F.cross_entropy` with focal weighting
- Soft labels (from CutMix/MixUp): manual `-(labels * log_probs).sum(dim=-1)` with focal weighting
- Auto-detect based on `labels.dtype`

**AsymmetricLoss (ASL)** (recommended ablation — often beats focal for imbalanced binary):
- Use `AsymmetricLossSingleLabel` (NOT `AsymmetricLossMultiLabel` — that's for multi-label sigmoid)
- `from timm.loss import AsymmetricLossSingleLabel`
- `asl_fn = AsymmetricLossSingleLabel(gamma_pos=1, gamma_neg=4, eps=0.1)`
- Different gamma for positives vs negatives: down-weights easy negatives more aggressively
- Confirmed to outperform focal on binary imbalanced classification (ICCV 2021)
- Source: [ASL paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.pdf)

**Weighted CE** (ablation):
- Class weights inversely proportional to frequency

**Config-driven**: `loss_type = "focal" | "asl" | "ce" | "weighted_ce"`
**Recommendation**: Run `focal` vs `asl` on val set — pick the winner. ASL is often better for your 83/17 imbalance.

**Label smoothing**: When `config.label_smoothing > 0`, apply inside `losses.py`:
- Hard labels → `labels = labels * (1 - ε) + ε / num_classes` before loss computation
- **DO NOT** set `label_smoothing_factor` in `TrainingArguments` — it has NO EFFECT when `compute_loss_func` is set (Trainer's internal smoothing only applies to its own default loss, which we override)

**num_items_in_batch**: Canonical transformers v5 pattern for correct gradient accumulation:
```python
def focal_compute_loss_func(outputs, labels, num_items_in_batch=None):
    logits = outputs.logits
    # Use sum reduction when num_items_in_batch is provided (grad accum),
    # mean reduction otherwise (eval, or no grad accum)
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss = focal_loss_fn(logits, labels, reduction=reduction)
    if num_items_in_batch is not None:
        # Cast to same device as loss to avoid CPU/CUDA mismatch (confirmed v5 bug #37886)
        n = torch.tensor(num_items_in_batch, dtype=loss.dtype, device=loss.device)
        loss = loss / n
    return loss
```
- Use `reduction="sum"` + divide by `num_items_in_batch` — NOT `mean` + multiply
- `num_items_in_batch` is also passed during eval in v5 — the `reduction` switch handles both correctly
- Cast `num_items_in_batch` to loss device to avoid RuntimeError (CPU int vs CUDA tensor)

### 6.7 `model/ema.py` — EMA TrainerCallback

Adapted from existing `ema.py`:
- `on_train_begin`: deep copy trainable params to shadow dict
- `on_step_end`: `shadow = decay * shadow + (1-decay) * param.data` with adaptive warmup
- `on_evaluate`: swap EMA weights in, evaluate, swap back
- `on_train_end`: copy EMA weights into model permanently
- Handles new params added after init (e.g., LoRA adapters applied mid-training)
- **CRITICAL**: Decorate these methods with `@torch._dynamo.disable`:
  - `on_step_end` — in-place shadow weight update
  - `on_evaluate` — swaps EMA weights in/out (data pointer mutation invalidates compiled graph)
  - `on_train_end` — copies EMA weights permanently
  - `on_train_begin` does NOT need it (only copies params, before any compiled graph exists)
- Pure eager Python — no torch.compile conflicts when decorated properly

### 6.8 `model/soup.py` — Model Soup (PEFT-Aware)

Adapted from existing `optimizations_2026/model_soup.py`, but PEFT-aware:

**CRITICAL**: When using PEFT, saved checkpoints contain adapter-only state dicts, not full model.
Soup must average adapter weights only, then reload into base model.

- `greedy_soup_peft(base_model, checkpoint_dirs, val_fn)`:
  - Load each checkpoint's adapter weights (handle safetensors format):
    ```python
    def load_adapter_weights(checkpoint_dir):
        st_path = f"{checkpoint_dir}/adapter_model.safetensors"
        bin_path = f"{checkpoint_dir}/adapter_model.bin"
        if os.path.exists(st_path):  # PEFT 0.9+ default format
            import safetensors.torch
            return safetensors.torch.load_file(st_path, device="cpu")
        return torch.load(bin_path, map_location="cpu", weights_only=True)
    ```
  - Extract adapter weights using prefix tuple:
    `ADAPTER_PREFIXES = ("lora_A", "lora_B", "lora_magnitude_vector", "delora_")`
    `{k: v for k, v in state_dict.items() if any(p in k for p in ADAPTER_PREFIXES)}`
    - `lora_magnitude_vector` is DoRA-specific — must be included when using `use_dora=True`
  - Average adapter weights only
  - Reload averaged adapter weights into backbone
  - Iteratively add only if val metric improves
- `uniform_soup_peft(base_model, checkpoint_dirs)`: simple average of adapter weights
- **Must also average `classifier_head.pt`** weights alongside adapter weights:
  ```python
  head_weights = [torch.load(f"{d}/classifier_head.pt", map_location="cpu") for d in selected_ckpts]
  avg_head = {k: torch.stack([w[k] for w in head_weights]).mean(0) for k in head_weights[0]}
  model.classifier.load_state_dict(avg_head)
  ```
- No BN recalibration by default (DINOv3 uses LayerNorm)
- Use EMA checkpoints as soup ingredients when available
- Save soup as single merged model (zero inference cost increase)

Source: PEFT checkpoints only save adapter delta, not full model weights

---

## 7. Training Strategy

### The Ladder (replaces old LP -> Full FT)

#### Stage 0 — Smoke Test (EXPANDED — catches silent bugs)
- 1 epoch, batch_size=4, compile=False, no TTA, no soup
- Verify the full pipeline works end-to-end
- **Mandatory verification checks:**
  1. Dump all `nn.Linear` names in backbone → persist to `resolved_target_modules.json`
  2. Resolve PEFT target modules from actual backbone (auto-detect `q_proj`/`v_proj` or fallback)
  3. `model.backbone.print_trainable_parameters()` → log trainable param count (varies with target_modules)
  4. Assert LoRA was applied to >0 modules (catches wrong target_modules silently training nothing)
  5. **Gradient proof**: run 1 forward + backward pass, assert at least one adapter param has nonzero `.grad`
  6. Assert `model.classifier` has `requires_grad=True` (head must train)
  7. Assert classification head output shape is `[B, num_labels]`
  8. Loss is decreasing after 1 epoch
  9. Metrics computing without crash
  10. Checkpoint saving (both `backbone_adapter/` and `classifier_head.pt`)
  11. CoarseDropout not crashing (new API test)
  12. `compute_loss_func` called with `num_items_in_batch` without crash
  13. `preprocess_logits_for_metrics` working (logits detached, not accumulating on GPU)
  14. Model returns `SequenceClassifierOutput` (not plain dict) — Trainer `.logits` access works
  15. If EVA LoRA: `initialize_lora_eva_weights()` completes without shape error
  16. Recompile logging: `torch._logging.set_logs(recompiles=True)` — run 3 steps, verify no per-step recompiles

#### Stage 1 — PEFT (Main Training)

**Pre-training init (in `run.py`, AFTER `apply_adapter()` and BEFORE `trainer.train()`):**
```python
# EVA LoRA requires a data-driven SVD pass before training
if config.adapter_method == "lora" and getattr(config, "init_lora_weights", None) == "eva":
    from peft import initialize_lora_eva_weights

    # Vision-specific prepare functions — EVA defaults are for language modeling
    # (uses attention mask to filter padding tokens, wrong for images)
    def vision_prepare_model_inputs_fn(model_input, peft_config):
        return None  # no mask needed for image classification

    def vision_prepare_layer_inputs_fn(layer_input, model_input, layer_name):
        x = layer_input[0]  # (B, N, D) — batch, tokens, hidden
        return x.reshape(-1, x.shape[-1])  # (B*N, D) — 2D required by EVA SVD

    initialize_lora_eva_weights(
        model.backbone,
        dataloader=train_dataloader,   # real training data — EVA needs actual activations
        prepare_model_inputs_fn=vision_prepare_model_inputs_fn,
        prepare_layer_inputs_fn=vision_prepare_layer_inputs_fn,
    )
```

- Backbone completely frozen
- Train classifier head + LoRA/DeLoRA adapters only
- Trainable adapter params (count depends on resolved target_modules) + classifier head params
- `lr=1e-4`, cosine schedule, warmup 5%
- 30 epochs with early stopping (patience=10)
- EMA enabled
- This is the **default main experiment**

#### Stage 2 — Partial Unfreeze (Only If Needed)
- Run ONLY if Stage 1 plateaus (val metric stops improving)
- Unfreeze last 2-4 blocks of backbone
- `lr=2e-5` (10x lower than Stage 1)
- 20 more epochs
- Compare carefully against Stage 1 — partial unfreeze doesn't always help

#### Stage 3 — Full FT Ablation (Optional)
- Unfreeze everything
- `lr=5e-6` with cosine annealing
- Run only as a controlled comparison, not as default
- Log whether it actually beats Stage 1/2

### Post-Training Pipeline

1. **Collect val_calib logits** with domain tags (real/synthetic/unknown) — use `val_calib` split ONLY
2. **Fit domain-aware ensemble calibrator** on val_calib probs (Venn-ABERS + Beta + Platt + ATS-CP)
3. **Select calibration policy**: compare ECE + Brier raw vs calibrated, save `calibration_policy.json`
4. **Threshold sweep** on val_calib calibrated (or raw) probs: sweep 0.05-0.95, pick best `balanced_accuracy`
5. **Calibration metrics**: ECE, Brier, NLL — raw and calibrated, per domain
6. **Slice metrics**: all, real-only, synthetic-only, per-source
7. **Greedy model soup** over top-5 EMA checkpoints
8. **Final eval on test**: with fixed threshold from val, with/without TTA, with/without calibration
9. **Conformal coverage**: report % of test predictions where `conformal_valid=True` (should be >= 95%)
10. **Error mining**: export FP, FN, uncertain, high-loss, suspected mislabeled
11. **Cleanlab label noise scan** on train set (using OUT-OF-FOLD probs, NOT in-distribution)
    - **CRITICAL**: Pass 2D `pred_probs` shape `(N, 2)` with BOTH class columns to `find_label_issues()`
    - Do NOT slice to `softmax(...)[:, 1]` (1D) — Cleanlab requires full `(N, K)` probability matrix
12. **Hard negative mining**: top-200 highest-confidence FPs for retraining

---

## 8. Evaluation System (CRITICAL)

This is where we win or lose the last 2%.

### 8.1 `train/metrics.py` — Core Metrics

For every eval run, compute:
- Accuracy
- **Balanced accuracy** (primary metric for threshold selection)
- **MCC** (Matthews Correlation Coefficient — most honest metric for imbalanced binary)
  - Set `metric_for_best_model="mcc"` in TrainingArguments — catches models gaming majority class
- Precision, Recall, F1 (binary)
- AUROC
- ECE (Expected Calibration Error)
- Brier score
- Confusion matrix
- `best_threshold` (from val sweep — never hardcode 0.5)

**Threshold optimization**: Sweep 0.01–0.99 (200 steps) maximizing `balanced_accuracy`.
For calibrated model: optimal threshold ~ F1_max / 2, not 0.5.

### 8.2 `train/calibration/` — Domain-Aware Ensemble Calibration

**Threshold tuning**: "where do I cut probability into class 0/1?"
**Calibration**: "does 0.90 really mean 90% likely?"
Both matter. This is NOT simple temperature scaling — it is a 2026 ensemble stack.

**Files:**
- `train/calibration/__init__.py` — `select_best_calibration()` fallback logic
- `train/calibration/enhanced_calibrator.py` — ported from prior project
- `train/calibration/ats_cp.py` — ported from prior project
- `train/calibration/domain_aware_calibrator.py` — ported from prior project
- `train/calibration/platt_scaling.py` — new (required dependency of enhanced_calibrator)

**What this gives you:**
1. **Venn-ABERS**: best log-loss improvement (-14.17%), gives (p0, p1) uncertainty intervals
2. **Beta Calibration**: best for well-separated binary classes (83/17 split)
3. **Platt Scaling**: classic, reliable fallback
4. **ATS-CP**: temperature + isotonic + conformal guarantee (95% statistical coverage)
5. **Domain split**: separate calibrators for real vs synthetic images

**How to fit after training:**

Step 1 — Collect val_calib logits with domain tags (NOT val_model — prevents leakage):
```
val_logits, val_labels, val_domains = evaluator.collect_logits(val_calib_dataset)
val_probs = softmax(val_logits)[:, 1]
```

Step 2 — Split by domain:
```
real_mask  = [d == "real"      for d in val_domains]
synth_mask = [d == "synthetic" for d in val_domains]
```
NOTE: if fewer than ~50 samples in either domain, merge into single calibrator.

Step 3 — Fit domain-aware calibrator:
```
calibrator = DomainAwareCalibrator()
calibrator.fit(
    real_probs=val_probs[real_mask], real_labels=val_labels[real_mask],
    synthetic_probs=val_probs[synth_mask], synthetic_labels=val_labels[synth_mask],
)
```

Step 4 — Threshold sweep on calibrated probs:
```
cal_probs = [calibrator.calibrate(p, is_synthetic=(d=="synthetic"))
             for p, d in zip(val_probs, val_domains)]
best_threshold = sweep_threshold(cal_probs, val_labels)  # max balanced_accuracy
```

Step 5 — Save artifacts:
```
save_pkl("runs/<name>/calibrator.pkl", calibrator)
save_json("runs/<name>/threshold.json", {"threshold": best_threshold})
```

**Calibration fallback logic** (`select_best_calibration()`):
- Compare ECE + Brier score: raw vs calibrated
- If BOTH improve: use calibrated
- If EITHER degrades: log warning, fall back to raw probs
- Save decision to `calibration_policy.json` so inference knows which to use

**What to report (`calibration_metrics.json`):**
- ECE (Expected Calibration Error) — raw and calibrated
- Brier score — raw and calibrated
- NLL (Negative Log-Likelihood) — raw and calibrated
- Venn-ABERS avg uncertainty width (p1 - p0)
- Conformal coverage rate from ATS-CP (should be >= 95%)

**`platt_scaling.py`** (new file, required by enhanced_calibrator):
- Simple `LogisticRegression(C=1.0)` wrapper on 2D logits
- `fit(logits_2d, labels)` and `predict_proba(logits_2d)` matching sklearn API

### 8.3 `train/evaluator.py` — Full Evaluation

Run a complete eval matrix:

| Condition | Metrics |
|---|---|
| Raw logits, no TTA | accuracy, balanced_acc, MCC, P/R/F1 |
| Raw logits, with TTA | same |
| Calibrated probs, no TTA | same + ECE, Brier |
| Calibrated probs, with TTA | same + ECE, Brier |

Per-slice breakdown:
- All data
- Real-only
- Synthetic-only
- Unknown-only
- Natix-only
- ZOD-only (when enabled)

This is how you find the real failure modes.

### 8.4 Error Exports

For each eval run, save:
- **False positives**: predicted roadwork but actually negative
- **False negatives**: predicted negative but actually roadwork
- **Uncertain samples**: predictions within 0.1 of threshold
- **High-loss samples**: top-50 highest training loss
- **Backbone disagreements**: samples where DINOv3 and C-RADIO disagree (invaluable)
- **Suspected mislabeled**: high confidence wrong predictions that are consistent across epochs

---

## 9. Inference Module

### 9.1 `infer/tta.py` — Test-Time Augmentation

Adapted directly from `optimizations_2026/tta.py` (proven code):
- TTAConfig: scales, hflip, vflip, max_views, reduction
- ClassificationTTA: generate views, run model, aggregate
- Snap sizes to patch stride multiples
- Geometric mean reduction for binary tasks

Policies (config-driven):
- `off`: no TTA
- `light`: original + hflip (2 views)
- `full`: multi-scale [0.8, 1.0, 1.2] + hflip (6 views)

### 9.2 `infer/predict.py` — Production API

```python
predict(image, run_dir, use_tta="auto") -> {
    "label": 0 or 1,
    "label_name": "roadwork" | "negative",
    "prob_roadwork": float,
    "prob_calibrated": float,
    "uncertainty_interval": [p0, p1],   # Venn-ABERS interval
    "uncertainty_width": float,          # p1 - p0
    "tta_triggered": bool,
    "conformal_valid": bool,             # ATS-CP: within 95% guarantee zone
    "confidence_level": 0.95,
    "calibration_method": "domain_aware" | "raw",
    "threshold_used": float,
    "num_views": int,
    "run_dir": str,
}
```

**Uncertainty-triggered TTA (when `use_tta="auto"`):**
```
raw_prob = model(image)
if calibrator.should_trigger_tta(raw_prob, threshold=0.15):
    # Uncertainty interval is wide — model unsure — apply TTA
    raw_prob = tta_model(image, views="full")
is_synth = metadata.get("domain_type") == "synthetic"
calibrated = calibrator.calibrate(raw_prob, is_synthetic=is_synth)
label = 1 if calibrated > threshold else 0
```
This means TTA only fires on uncertain images (~10-20% of cases), not everything. Smart cost saving.

**Conformal validity flag:**
When `conformal_valid=False`, the prediction is outside the ATS-CP 95% coverage zone — downstream logic should treat it with extra skepticism.

- Load processor via `AutoImageProcessor.from_pretrained(config.model_name)`
- Build `DINOv3Classifier`, load backbone adapter via `PeftModel.from_pretrained()`
- Load `classifier_head.pt` separately
- `model.backbone.merge_and_unload()` fuses adapter weights (zero overhead inference)
- Load `threshold.json`, `calibrator.pkl`, `calibration_policy.json`
- Apply eval transform -> uncertainty check -> optional TTA -> calibrate -> threshold
- CLI: `python -m roadwork_classifier.infer.predict --run-dir runs/... --images img1.jpg img2.jpg`
- Batch mode: `predict_batch(image_paths, run_dir, batch_size=8)`

---

## 10. Reports and Error Mining

### 10.1 `reports/export.py` — Experiment Artifacts

Every run saves:
```
runs/<run_name>/
  config_resolved.json       # Full config snapshot
  versions.json              # torch, transformers, peft, etc versions
  split_manifest.json        # Exact train/val/test indices
  val_metrics.json           # All val metrics
  test_metrics.json          # All test metrics
  threshold.json             # Best threshold from val
  calibrator.pkl             # Fitted DomainAwareCalibrator
  calibration_policy.json    # "calibrated" or "raw" — auto-selected
  calibration_metrics.json   # ECE, Brier, NLL raw + calibrated, per domain
  uncertainty_stats.json     # Avg Venn-ABERS interval width, conformal coverage rate
  conformal_threshold.json   # ATS-CP conformal threshold value
  slice_metrics.json         # Per-domain breakdown
  error_summary.json         # FP/FN/uncertain counts
  eval_matrix.json           # Full TTA x calibration matrix
  label_issues.json          # Cleanlab-found suspected noisy labels
  hard_negatives.json        # Top-N hardest false positives for retraining
  conformal_coverage_rate.json  # % of test predictions with 95% guarantee
  checkpoint-*/              # Top-k model checkpoints
    backbone_adapter/        #   PEFT adapter weights (LoRA/DeLoRA delta only)
    classifier_head.pt       #   Classification head state_dict (saved separately from PEFT)
```

### 10.2 `reports/error_mining.py` — Sample Export

Export CSV/JSON of:
- Top-50 false positives (with image paths, probs, metadata)
- Top-50 false negatives
- All uncertain predictions (within 0.1 of threshold)
- Top-50 highest-loss training samples
- Backbone disagreement samples

### 10.3 `reports/galleries.py` — Visual Review

Generate small HTML galleries for manual review:
- FP gallery: "model thinks roadwork, but it's not"
- FN gallery: "model missed this roadwork"
- Uncertain gallery: "model is unsure"
- Low-confidence-correct gallery: "got it right, but barely"

This is how you actually find the missing 2%.

---

## 11. Library Versions (March 2026)

```
# Core ML
torch==2.10.0                    # Current stable — Jan 21 2026
torchvision==0.25.0              # Matches torch 2.10.0
transformers==5.3.0              # Exact pin — PEFT/Transformers compat is version-sensitive
peft==0.18.1                     # Exact pin — required for Transformers v5 compat
datasets==4.7.0
accelerate==1.6.0

# Metrics + threshold tuning
scikit-learn==1.7.0
numpy==2.2.0

# Loss functions
timm==1.0.25                     # AsymmetricLossSingleLabel for ASL

# Augmentation + images
Pillow==11.1.0
albumentations==2.0.8            # Last MIT-licensed release (May 2025)
                                 # NOTE: albumentationsx>=2.0.14 is successor but AGPL-3.0 licensed
imagehash==4.3.2                 # pHash/dHash for near-duplicate detection

# Calibration (domain-aware ensemble)
venn-abers==1.4.6                # NOTE: pip name is venn-abers, import as venn_abers (underscore)
betacal==1.1.0                   # Latest version on PyPI (Apr 2021)
scipy==1.15.0

# Serialization
safetensors==0.4.5               # PEFT 0.9+ saves adapter_model.safetensors by default

# Data quality
cleanlab==2.6.8

# Logging + tracking
tensorboard==2.18.0
loguru==0.7.3
```

Key v5 Transformers changes (released Jan 25 2026):
- PyTorch-only (no TF/JAX)
- `eval_strategy` not `evaluation_strategy`
- `compute_loss_func` hook in TrainingArguments — replaces Trainer subclassing
  - Signature: `func(outputs, labels, num_items_in_batch=None)`
  - `num_items_in_batch` REQUIRED in v5 — old `compute_loss` subclass without it will TypeError
  - Canonical pattern: use `reduction="sum"` when `num_items_in_batch is not None`, then `loss / n`
  - Cast `num_items_in_batch` to loss device: `torch.tensor(n, dtype=loss.dtype, device=loss.device)`
  - Also passed during eval `prediction_step` — the `reduction` switch handles both paths
- `preprocess_logits_for_metrics` — pass this to Trainer to detach logits before metrics computation
  - Saves GPU memory during evaluation (logits don't accumulate on device)
  - Implementation: `lambda logits, labels: logits.detach().cpu()` — keeps full logits for AUROC/ECE
  - **DO NOT** use `logits.argmax(dim=-1)` — that destroys probability info needed for AUROC, ECE, Brier, threshold sweep
  - Reserve argmax-only mode for extreme GPU memory situations
- 20-30% faster inference

Key PEFT 0.18.1 features (Jan 8 2026):
- **DeLoRA**: separate `DeloraConfig` class (NOT a flag in LoraConfig)
  - `from peft import DeloraConfig` — key param: `delora_lambda`
  - Frobenius-norm bounded, decouples angle + magnitude
- **DoRA**: `use_dora=True` flag in LoraConfig (available since PEFT 0.9+)
- **TaskType**: always set `task_type=TaskType.FEATURE_EXTRACTION` for backbone PEFT
- Transformers v5 compatibility fixes

Key PyTorch 2.10 (Jan 21 2026):
- `torch.compile(mode="reduce-overhead")` for ViT training [STABLE since 2.7]
- Reduced TorchInductor kernel launch overhead [NEW in 2.10]
- Python 3.14 torch.compile support [NEW in 2.10]
- CUDA 12.8/13.0 wheel support [STABLE]
- Keep EMA callback in eager mode (outside compiled region) [REQUIRED]
- NOTE: Volta GPU support dropped in CUDA 12.8 builds starting 2.11 (H100 = fine)

Source: [PEFT PyPI](https://pypi.org/project/peft/), [PEFT releases](https://github.com/huggingface/peft/releases), [venn-abers PyPI](https://pypi.org/project/venn-abers/)

---

## 12. Expected Accuracy Trajectory

| Stage | Expected Accuracy | What Drives It |
|---|---|---|
| Stage 1 PEFT only | 96-97% | Strong backbone + adapter tuning |
| + Threshold sweep (balanced_accuracy) | +0.5-1% | Optimal decision boundary |
| + Domain-aware ensemble calibration | +0.3-0.8% | Real vs synthetic prob correction |
| + EMA | +0.2-0.5% | Smoother weights |
| + Greedy soup (EMA checkpoints) | +0.3-0.7% | Best checkpoint combination |
| + Uncertainty-triggered TTA | +0.2-0.5% | TTA only where it matters |
| + Full TTA at inference | +0.5-1.5% | Multi-view robustness |
| + Cleanlab label cleaning | +0.5-1% | Remove confirmed noisy labels |
| + Hard negative mining retraining | +0.3-0.8% | Fix main FP source |
| + Partial unfreeze (if needed) | +0.2-0.5% | More backbone capacity |
| **Combined realistic** | **98.5-99.5%** | All stacked |

---

## 13. Experiment Order

### Phase A: Foundation (build the framework)
1. Create project skeleton, requirements, config system
2. Implement data pipeline (datasets, splits, transforms)
3. Implement model registry (DINOv3 + C-RADIO)
4. Implement adapter system (LoRA/DeLoRA)
5. Implement losses, EMA callback, trainer factory
6. Implement metrics + threshold sweep
7. Implement run.py orchestrator
8. Smoke test (1 epoch, verify end-to-end)

### Phase B: First Real Training
9. Run DINOv3 + LoRA PEFT Stage 1 (30 epochs)
10. Run C-RADIOv4-H full FT baseline (same splits)
11. Compare under same metrics — establish true baseline

### Phase C: Calibration + Optimization
12. Port three calibration files into `train/calibration/`
13. Create `platt_scaling.py` (missing dependency)
14. Fit DomainAwareCalibrator on val logits
15. Compare ECE/Brier/NLL raw vs calibrated — if not improving, use raw
16. Threshold sweep on calibrated probs
17. Add TTA (light + full policies)
18. Wire uncertainty-triggered TTA in `predict.py`
19. Add model soup (greedy over top-5 EMA checkpoints)
20. Run full eval matrix (TTA x calibration x raw)

### Phase D: Data Quality
21. Run data quality checks (exact duplicates, near-duplicates via imagehash)
22. Check cross-split leakage (near-duplicates spanning train/val or train/test)
23. Run Cleanlab label noise detection on train set predicted probs
24. Manual review of top Cleanlab-flagged label issues
25. Run error mining (FP/FN/uncertain/high-loss galleries)
26. Run hard negative mining: collect top-200 highest-confidence FPs
27. Fix labels, remove leakage duplicates, save cleaned split

### Phase E: Push to 99%
28. Retrain with cleaned labels + oversampled hard negatives (2-3x)
29. Run DoRA experiment (compare vs LoRA): `adapter_method="dora"`
30. Run DeLoRA experiment (compare vs LoRA): `adapter_method="delora"` (requires PEFT >= 0.14)
31. Run EVA LoRA experiment: `init_lora_weights="eva"` + `EvaConfig(rho=2.0)` — data-driven rank redistribution
32. Run layer-aware LoRA: `rank_pattern={"layer.20": 16, "layer.21": 16, ...}` — higher rank for later layers
33. Run ASL vs Focal loss ablation: `loss_type="asl"` vs `loss_type="focal"`
34. Run CutMix/MixUp ablation: `mixing_mode="cutmix"` or `"both"`
35. Run partial unfreeze if PEFT plateaued
36. Run backbone disagreement analysis (DINOv3 vs C-RADIO)
37. Final greedy PEFT-aware soup + uncertainty-triggered TTA + domain-aware calibration
38. Report final test metrics + conformal coverage rate
39. Generate HTML galleries for manual review of remaining errors

### Phase F: Future (not now)
- Add ZOD data (set `use_zod=True`)
- Hard negative mining on unlabeled traffic images
- Ensemble DINOv3 + C-RADIO predictions
- Domain adaptation for real/synthetic shift
- Extend LoRA to `["q_proj", "k_proj", "v_proj", "o_proj"]` for stronger adaptation
