# PLAN UPDATE 001 — Roadwork Classifier 2026 Comprehensive Upgrade

**Date**: 2026-04-08 (revised with improvement12.md corrections)
**Current Best**: MCC 0.8218, Accuracy 94.25% (dinov3h_max, 224px)
**Target**: MCC 0.95+, Accuracy 98-99%
**Sources**: improvement9-12.md + independent verification against live codebase + PEFT source code audit
**GPU**: Rented (A100/H100 class). NOT local laptop.

---

## STATUS OF CODEBASE RIGHT NOW

### What's already done (from last session, uncommitted):
- `roadwork_classifier/__init__.py` — created (was missing)
- `roadwork_classifier/pyproject.toml` — created inside package
- `roadwork_classifier/requirements.txt` — updated with pinned deps
- `roadwork_classifier/config/experiments.py` — dinov3h_apex, cradiov4h_apex + grids added
- `roadwork_classifier/train/metrics.py` — natix_*_opt metrics added
- `roadwork_classifier/model/soup.py` — uniform_soup_full, greedy_soup_full added
- `roadwork_classifier/model/__init__.py` — fixed stale exports
- `roadwork_classifier/infer/ensemble.py` — EnsembleClassifier created
- `roadwork_classifier/infer/__init__.py` — ensemble export added
- `PLAN.md` — execution guide created

### What's NOT done yet (this plan):
All the changes below.

---

## PART A — C-RADIOv4 FIXES (Highest Impact, Do First)

These are verified against actual code. Every line reference is from live files.

---

### A1. SigLIP2 Adaptor Head — THE #1 CHANGE (+2-3% accuracy)

**Problem**: `cradiov4.py:146` does `summary, _spatial = self.backbone(pixel_values)` → gets 2560-dim blended summary (SigLIP2 + DINOv3 + SAM3 mixed). For binary classification, this dilutes the text-aligned SigLIP2 signal with SAM3 segmentation noise.

**Fix**: Use per-teacher adaptor heads from C-RADIOv4 API.

**What to change in `cradiov4.py`**:

The correct HF loading pattern (from improvement12.md, verified against RADIO source):
```python
# In CRADIOv4Classifier.__init__():

# CORRECT: Pass adaptor_names via AutoConfig BEFORE loading
from transformers import AutoConfig, AutoModel

cfg = AutoConfig.from_pretrained(HF_REPO, trust_remote_code=True)
cfg.adaptor_names = ["siglip2", "dino_v3"]  # populate adaptors dict at load time
self.backbone = AutoModel.from_pretrained(
    HF_REPO,
    trust_remote_code=True,
    config=cfg,
    torch_dtype=torch.bfloat16 if bf16 else torch.float32,
)

# ⚠️ ADAPTOR KEY NAMES ARE DISPUTED across improvement docs:
#   improvement10.md says: 'siglip2' and 'dino_v3'
#   improvement11.md says: 'siglip2-g' and 'dino_v3'  
#   improvement12.md says BOTH at different points (self-contradictory)
#   RADIO README (per improvement12.md): 'siglip2-g' and 'dino_v3'
#
# MUST VERIFY at runtime before writing any code:
# print(list(model.adaptors.keys()))  OR  print(list(model.model.adaptors.keys()))

# In forward() — after verifying correct keys:
output = self.backbone(pixel_values)
# If output is dict (adaptor mode):
siglip2_feat = output["KEY_TBD"].summary   # verify key name
dinov3_feat = output["KEY_TBD"].summary    # verify key name
pooled = torch.cat([siglip2_feat, dinov3_feat], dim=-1).float()
# If output is still (summary, spatial) tuple, access adaptors separately:
# summary, spatial = self.backbone(pixel_values)
# siglip2_feat = self.backbone.adaptors["KEY_TBD"](summary, spatial).summary
```

**⚠️ AUTO-DETECT summary_dim — NEVER hardcode 2432 or 1152**:
improvement12.md correctly notes that DINOv3 adaptor output may be 1536 (from DINOv3-7B teacher),
not 1280. The plan originally hardcoded 2432 — this could crash at runtime.
```python
# In __init__(), after loading backbone:
with torch.no_grad():
    dummy = torch.zeros(1, 3, 224, 224)
    out = self.backbone(dummy)
    if self.use_dual_head:
        d1 = out["siglip2_key"].summary.shape[-1]
        d2 = out["dinov3_key"].summary.shape[-1]
        summary_dim = d1 + d2
    elif self.use_siglip2_head:
        summary_dim = out["siglip2_key"].summary.shape[-1]
    else:
        # Fallback to blended summary
        summary_dim = out[0].shape[-1] if isinstance(out, tuple) else out.shape[-1]
print(f"C-RADIOv4 summary_dim: {summary_dim} (auto-detected)")
```

**New config fields needed in `base.py`**:
```python
use_dual_head: bool = False      # Use SigLIP2 + DINOv3 adaptor heads (C-RADIOv4 only)
use_siglip2_head: bool = False   # Use SigLIP2 adaptor head only
```

**Verification required BEFORE implementing** (Phase 1, Step 0):
```bash
python -c "
from transformers import AutoConfig, AutoModel
import torch

# Method 1: HF with adaptor_names in config
cfg = AutoConfig.from_pretrained('nvidia/C-RADIOv4-H', trust_remote_code=True)
cfg.adaptor_names = ['siglip2', 'dino_v3']
m = AutoModel.from_pretrained('nvidia/C-RADIOv4-H', trust_remote_code=True, config=cfg)
print('Type:', type(m))
print('Has adaptors:', hasattr(m, 'adaptors'))
print('Has model.adaptors:', hasattr(m, 'model') and hasattr(m.model, 'adaptors'))
# Try to get actual keys
for path in [m, getattr(m, 'model', None)]:
    if path and hasattr(path, 'adaptors'):
        print('Adaptor keys:', list(path.adaptors.keys()))

# Run dummy forward to check output format + shapes
x = torch.randn(1, 3, 512, 512)
out = m(x)
print('Output type:', type(out))
if isinstance(out, dict):
    for k, v in out.items():
        print(f'  {k}: summary shape = {v.summary.shape}')
elif isinstance(out, tuple):
    print(f'  summary shape: {out[0].shape}, spatial shape: {out[1].shape}')
"
```

**Expected gain**: +2-3% accuracy, +0.04-0.07 MCC
**Confidence**: HIGH (documented API, multiple sources confirm)
**Risk**: Adaptor key names + access path need runtime verification first

---

### A2. Classification Head Upgrade — 3-Stage Bottleneck (+0.5-1%)

**Problem**: `cradiov4.py:96-103` compresses 2560→256 in ONE Linear (10x). Plus mid-MLP LayerNorm at line 100 is unnecessary.

**Current code** (`cradiov4.py:96-103`):
```python
self.classifier = nn.Sequential(
    nn.LayerNorm(summary_dim),     # 2560
    nn.Linear(summary_dim, 256),   # 10x compression ← too aggressive
    nn.GELU(),
    nn.LayerNorm(256),             # ← unnecessary mid-MLP LN
    nn.Dropout(p=head_dropout),
    nn.Linear(256, num_labels),
)
```

**New code** (summary_dim is AUTO-DETECTED from A1, not hardcoded):
```python
self.classifier = nn.Sequential(
    nn.LayerNorm(summary_dim),
    nn.Linear(summary_dim, 512),   # ~5x compression
    nn.GELU(),
    nn.Dropout(0.1),
    nn.Linear(512, 128),           # 4x compression
    nn.GELU(),
    nn.Dropout(head_dropout),
    nn.Linear(128, num_labels),
)
```

**Why no mid-LayerNorm**: DINOv3 fine-tuning papers use LN only at input. Mid-MLP LN collapses activation distribution and slows convergence. Your SigLIP2 model (`siglip2.py:80-89`) already uses the correct pattern (no mid-LN).

**Also fix DINOv3 head?**: `dinov3.py:87-94` has the same mid-LN pattern with `head_dim→256→2`. For DINOv3-H with cls_mean pooling, head_dim=2560 (same bottleneck problem). Consider same fix but ONLY after validating dinov3h_apex with current head first — changing it invalidates the baseline.

**Expected gain**: +0.1-0.3% (improvement12.md correctly notes that for binary classification, head architecture matters less than for multi-class — the original +0.5-1% estimate was overstated)
**Confidence**: HIGH for correctness, MEDIUM for impact size

---

### A3. PiSSA Instead of EVA for C-RADIOv4 (Saves 7.5hrs + Safer)

**Problem**: `experiments.py:283` has `init_lora_weights="eva"` for `cradiov4h_apex`. EVA requires full forward pass over training data (~7.5 GPU hours at 512px). For C-RADIOv4's fused `attn.qkv: Linear(1280, 3840)`, EVA's rank-16 SVD decomposes the input activation space without separating Q/K/V streams — semantically misaligned. PiSSA does weight-space SVD directly (60 seconds, no data dependency).

**Fix in `experiments.py`**:
```python
# In EXPERIMENTS["cradiov4h_apex"]:
init_lora_weights="pissa_niter_16",  # was "eva"
```

**Grid experiments already correct** — they use `pissa_niter_16`.

**Expected gain**: Saves 7.5 GPU hours, slightly better init for fused QKV
**Confidence**: HIGH (multiple sources + verified code path in adapters.py:261-262)

---

### A4. RSLoRA Scaling Fix at r=16

**Problem**: `cradiov4h_apex` has `use_rslora=True` with `lora_r=16, lora_alpha=32`.

**VERIFIED from PEFT 0.18.1 source code** (`peft/tuners/lora/layer.py:200`):
```python
# RSLoRA:  self.scaling[adapter_name] = lora_alpha / math.sqrt(r)
# Standard: self.scaling[adapter_name] = lora_alpha / r
```

Actual values for `r=16, alpha=32`:
- **Standard LoRA**: `32/16 = 2.0`
- **RSLoRA**: `32/sqrt(16) = 32/4 = 8.0` (4× larger)

And for DINOv3 apex `r=64, alpha=128`:
- **Standard LoRA**: `128/64 = 2.0`
- **RSLoRA**: `128/sqrt(64) = 128/8 = 16.0` (8× larger)

**The real issue** (from improvement12.md, correctly explained): RSLoRA at r=16 with alpha=32 gives scaling=8.0. Combined with `lr_peft=8e-5`, the effective LR on LoRA weight updates is `8e-5 × 8.0 = 6.4e-4`. This is very high for a 512px ViT-H fine-tune and may cause instability (grad_norm spikes in early epochs).

RSLoRA was designed for high-rank (r>=64) where standard `alpha/r` becomes too small. At r=16, standard scaling already gives a healthy 2.0 — RSLoRA overcorrects to 8.0.

**Recommendation**: Change the default apex config to disable RSLoRA at r=16, AND test alternatives in grid:

```python
# DEFAULT for cradiov4h_apex:
use_rslora=False,
lora_alpha=32,    # standard scaling = 32/16 = 2.0

# Grid variant A: RSLoRA with reduced alpha to match ~2.0 scaling
EXPERIMENTS["cradiov4h_apex_rslora_a8_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_rslora_a8_lr_1e4",
    use_rslora=True,
    lora_alpha=8,   # RSLoRA scaling = 8/4 = 2.0 (matches standard)
)

# Grid variant B: No RSLoRA, conservative scaling=1.0
EXPERIMENTS["cradiov4h_apex_norslora_a16_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_norslora_a16_lr_1e4",
    use_rslora=False,
    lora_alpha=16,   # standard scaling = 16/16 = 1.0
)
```

**⚠️ ALSO CHECK DINOv3 apex**: `dinov3h_apex` uses `r=64, alpha=128, use_rslora=True` → scaling=16.0. This is also very large. If DINOv3 grid runs show instability, same fix applies.

**Expected gain**: Prevents instability, may improve convergence
**Confidence**: HIGH (verified from PEFT source code)

---

### A5. Aspect-Preserving Resize for Dashcam (+0.5-1.5%)

**Problem**: `cradiov4.py:176-178` forces 512×512 center crop. Dashcam images are 16:9 — center crop loses left/right road shoulder context where roadwork cones/barriers typically appear.

**Current code** (`cradiov4.py:176-178`):
```python
processor.do_resize = True
processor.size = {"shortest_edge": config.image_size}
processor.crop_size = {"height": config.image_size, "width": config.image_size}
```

**Fix**: C-RADIOv4 uses CPE (Conditional Positional Encoding), trained on non-square inputs.

```python
# In build_cradiov4():
if getattr(config, 'aspect_preserve', False):
    h = config.image_size  # 512
    w = getattr(config, 'image_width', round(h * 16 / 9 / 16) * 16)  # 896
    processor.do_resize = True
    processor.do_center_crop = False
    processor.size = {"height": h, "width": w}
    processor.crop_size = {"height": h, "width": w}
else:
    # Original square crop (backward compatible)
    processor.do_resize = True
    processor.size = {"shortest_edge": config.image_size}
    processor.crop_size = {"height": config.image_size, "width": config.image_size}
```

**New config fields in `base.py`**:
```python
aspect_preserve: bool = False
image_width: Optional[int] = None  # If None, auto-calc from 16:9
```

**⚠️ VRAM IMPACT**: Token count increases from 32×32=1024 to 56×32=1792.
With FlashAttention/SDPA (PyTorch 2.10+), attention is O(N) memory not O(N²) — so VRAM increase is ~75% for activations, not 3x as improvement12.md claims (their O(N²) analysis is outdated for FA2/SDPA).
On rented A100 80GB: batch_size=4 likely still fits. On A100 40GB: reduce to batch_size=2, grad_accum=16.

**Also affects**: Augmentation pipeline. The Albumentations transforms in `data/transforms.py` may need height/width awareness instead of square assumptions.

**⚠️ VERIFY FIRST**: Check if your dataset actually contains dashcam 16:9 images or if they're already cropped/square. If mixed resolutions, this needs smarter handling.

```bash
# Check image dimensions in dataset:
python -c "
from PIL import Image; import os
sizes = set()
for f in os.listdir('clean_dataset/roadwork')[:50]:
    img = Image.open(f'clean_dataset/roadwork/{f}')
    sizes.add(img.size)
print(sorted(sizes))
"
```

**Expected gain**: +0.5-1.5% on dashcam-source images (IF images are actually 16:9)
**Confidence**: MEDIUM-HIGH (real benefit, but depends on actual image dimensions)
**Priority**: Do AFTER basic C-RADIOv4 runs work. It's an optimization, not a prerequisite.

---

### A6. PolyLoss Grid Variant (Free A/B Test)

**Problem**: `cradiov4h_apex` uses `loss_type="focal"`. Your `losses.py:28-76` already has PolyLoss implemented. ICAART 2026 found PolyLoss > FocalLoss for ViT on balanced binary tasks. Your 80:20 split is mild imbalance — Focal's gamma=2.0 may be overkill.

**Add to `experiments.py`**:
```python
EXPERIMENTS["cradiov4h_apex_poly_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_poly_lr_1e4",
    loss_type="poly",
    poly_epsilon=2.0,
    label_smoothing=0.01,
)
```

**Expected gain**: +0.5% maybe
**Confidence**: MEDIUM
**Cost**: 3 GPU hours (same as one grid run)

---

### A7. DoRA Grid Variant for C-RADIOv4 (+0.5-1%)

**Problem**: DoRA separates weight magnitude from direction. C-RADIOv4's multi-teacher weights push in opposing directions (SigLIP2 vs DINOv3). DoRA's magnitude recalibration helps here. At r=16, DoRA overhead is ~8% (not 2x like at r=64).

**Add to `experiments.py`**:
```python
EXPERIMENTS["cradiov4h_apex_dora_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_dora_lr_1e4",
    adapter_method="dora",
)
```

Your `adapters.py:153` already handles DoRA via `use_dora=(config.adapter_method == "dora")`.

**Expected gain**: +0.5-1%
**Confidence**: MEDIUM
**Cost**: 3 GPU hours

---

### A8. Head LR Separation for C-RADIOv4 (+0.3-0.7%)

**Problem**: Stage 1 PEFT uses single `lr_peft=8e-5` for both LoRA adapters AND the freshly initialized classification head. C-RADIOv4's summary features have lower magnitude (Angular Dispersion loss). The head needs higher LR.

**Current optimizer creation** (`trainer_factory.py:266-278`):
- LLRD case: head gets `base_lr` (full LR), layers get decayed LR ✅
- Non-LLRD case (Stage 1 PEFT): `optimizers = (None, None)` → Trainer auto-creates single AdamW with uniform LR for ALL params ❌

**Fix in `trainer_factory.py`**: For Stage 1 PEFT with C-RADIOv4, create param groups:
```python
# When config.backbone_type == "cradiov4" and Stage 1 (PEFT):
head_lr_mult = getattr(config, 'lr_head_multiplier', 1.0)
if head_lr_mult != 1.0:
    lora_params = [p for n, p in model.named_parameters() 
                   if p.requires_grad and 'lora_' in n]
    head_params = [p for n, p in model.named_parameters() 
                   if p.requires_grad and ('classifier' in n or 'head' in n)]
    optimizer = AdamW([
        {"params": lora_params, "lr": learning_rate},
        {"params": head_params, "lr": learning_rate * head_lr_mult, "weight_decay": 0.0},
    ], eps=config.adam_epsilon)
    optimizers = (optimizer, None)
```

**New config field in `base.py`**:
```python
lr_head_multiplier: float = 1.0  # Head LR = lr_peft * this. 3.0 for C-RADIOv4.
```

**In `experiments.py` for `cradiov4h_apex`**:
```python
lr_head_multiplier=3.0,
```

**Note**: LLRD already handles this correctly (head gets full `base_lr`, layers get decayed LR). This fix is ONLY for Stage 1 PEFT where LLRD is not used.

**Expected gain**: +0.3-0.7%
**Confidence**: MEDIUM-HIGH (standard practice for multi-LR fine-tuning)

---

## PART B — DINOv3 CHANGES (Already Configured, Minor Tweaks)

The `dinov3h_apex` experiment is already well-configured from last session. Only minor items:

---

### B1. DINOv3 Head — Consider Same 3-Stage Fix

**Current** (`dinov3.py:87-94`): `head_dim → 256 → 2` with mid-LN.
- With `cls_mean` pooling: `head_dim = 1280*2 = 2560 → 256 → 2` (10x compression, same problem as C-RADIOv4)
- With `cls` pooling: `head_dim = 1280 → 256 → 2` (5x, acceptable)

**Recommendation**: For `dinov3h_apex` which uses `pooling="cls_mean"`, the head_dim=2560→256 IS a bottleneck. Fix same way as A2.

**⚠️ CAUTION**: Changing this invalidates comparison with previous `dinov3h_max` run. Run one experiment with old head first to confirm baseline, then one with new head to measure improvement.

**Action**: Add a grid variant:
```python
EXPERIMENTS["dinov3h_apex_bighead"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_bighead",
    # Needs code change in dinov3.py to use 3-stage head when head_dim > 1024
)
```

---

### B2. DINOv3 early_stopping=20 vs 12

**Last session**: Changed from 20 to 12 based on dinov3h_max plateau analysis.
**improvement10.md**: Suggests 20 because "Stage 2 deep blocks need 13-17 epochs to activate."

**Current code** (`experiments.py:138`): `early_stopping=20`

**My recommendation**: Keep 20. Stage 2 runs 20 epochs with LLRD. Deep blocks with `llrd_decay=0.92` at 6 blocks deep get `lr * 0.92^6 = 0.6x` of base LR — these take longer to converge. 12 is too aggressive for Stage 2. The early_stopping=12 was correct for Stage 1 PEFT (where it was observed in dinov3h_max), but Stage 2 is different.

**No action needed** — current value of 20 is correct.

---

## PART C — NEW CONFIG FIELDS IN base.py

All new fields needed for the changes above:

```python
# In TrainConfig dataclass (base.py):

# C-RADIOv4 adaptor head control
use_dual_head: bool = field(
    default=False,
    metadata={"doc": "Use SigLIP2 + DINOv3 dual adaptor heads (C-RADIOv4 only). "
              "Dim is auto-detected at init (likely ~2432-2688). "
              "Requires adaptor_names in model config at load time."}
)

use_siglip2_head: bool = field(
    default=False,
    metadata={"doc": "Use SigLIP2 adaptor head only (1152-dim, C-RADIOv4 only). "
              "Best for pure classification tasks. Mutually exclusive with use_dual_head."}
)

# Aspect-preserving resize
aspect_preserve: bool = field(
    default=False,
    metadata={"doc": "Preserve aspect ratio in preprocessing. For dashcam 16:9, "
              "uses image_width instead of square crop."}
)

image_width: Optional[int] = field(
    default=None,
    metadata={"doc": "Image width when aspect_preserve=True. None = auto-calc from 16:9. "
              "Must be divisible by 16 (patch_size)."}
)

# Head LR separation
lr_head_multiplier: float = field(
    default=1.0,
    metadata={"doc": "Head LR = lr_peft * this multiplier. Use 3.0 for C-RADIOv4 "
              "(lower-magnitude summary features need faster head learning)."}
)
```

---

## PART D — UPDATED cradiov4h_apex EXPERIMENT CONFIG

After all fixes, the full config becomes:

```python
EXPERIMENTS["cradiov4h_apex"] = replace(
    CRADIOV4_H,
    run_name="cradiov4h_apex",
    local_data_dir="clean_dataset",
    # --- PEFT: LoRA r=16 on RADIO-specific targets ---
    adapter_method="lora",
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"],
    use_rslora=False,                     # CHANGED: was True — RSLoRA gives 8.0 scaling at r=16, too large
    init_lora_weights="pissa_niter_16",   # CHANGED: was "eva" — saves 7.5hrs, safer for fused QKV
    # --- Resolution + Adaptor ---
    image_size=512,
    gradient_checkpointing=True,
    use_dual_head=True,                   # NEW: SigLIP2+DINOv3 dual head → 2432-dim
    # aspect_preserve=True,               # NEW: enable AFTER verifying image dimensions
    # image_width=896,                    # NEW: 16:9 aspect ratio, divisible by 16
    # --- Head ---
    pooling="cls",
    head_dropout=0.15,
    drop_path_rate=0.0,
    lr_head_multiplier=3.0,               # NEW: head gets 3x LR
    # --- Loss ---
    loss_type="focal",
    focal_alpha=0.25,
    focal_gamma=2.0,
    label_smoothing=0.0,
    # --- Stage 1: LoRA ---
    epochs_peft=60,
    lr_peft=8e-5,
    batch_size=4,
    grad_accum=8,
    warmup_ratio=0.05,
    weight_decay=0.10,
    lr_scheduler="cosine",
    grad_clip=1.0,
    # --- Stage 2: Partial unfreeze ---
    epochs_partial=20,
    unfreeze_last_n=5,
    lr_partial=1.5e-5,
    use_llrd=True,
    llrd_decay=0.92,
    # --- Augmentation ---
    mixing_mode="cutmix",
    use_heavy_aug=True,
    crop_scale_min=0.72,
    use_coarse_dropout=True,
    use_blur=True,
    # --- Pipeline ---
    use_ema=True,
    ema_decay=0.999,
    soup_strategy="uniform",
    save_top_k=8,
    use_calibration=True,
    calibration_method="enhanced",
    tta_eval="none",
    tta_infer="auto",
    val_model_split=0.10,
    val_calib_split=0.05,
    test_split=0.10,
    torch_compile=False,
    bf16=True,
    early_stopping=20,
)
```

---

## PART E — UPDATED GRID EXPERIMENTS

### E1. C-RADIOv4 LR Grid (3 runs × ~3 GPU hrs each)
Already exists: `cradiov4h_apex_lr_5e5`, `_lr_1e4`, `_lr_2e4`
These use `pissa_niter_16` ✅

### E2. NEW: PolyLoss Grid Variant
```python
EXPERIMENTS["cradiov4h_apex_poly_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_poly_lr_1e4",
    loss_type="poly",
    poly_epsilon=2.0,
    label_smoothing=0.01,
)
```

### E3. NEW: DoRA Grid Variant
```python
EXPERIMENTS["cradiov4h_apex_dora_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_dora_lr_1e4",
    adapter_method="dora",
)
```

### E4. NEW: RSLoRA Scaling Variants
```python
# Variant A: RSLoRA with reduced alpha to match ~2.0 scaling
EXPERIMENTS["cradiov4h_apex_rslora_a8_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_rslora_a8_lr_1e4",
    use_rslora=True,
    lora_alpha=8,   # RSLoRA: 8/sqrt(16) = 2.0
)

# Variant B: No RSLoRA, conservative scaling=1.0
EXPERIMENTS["cradiov4h_apex_norslora_a16_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_norslora_a16_lr_1e4",
    use_rslora=False,
    lora_alpha=16,   # standard: 16/16 = 1.0
)
```

### E5. NEW: r=32 Grid Variant (after best LR found)
```python
EXPERIMENTS["cradiov4h_apex_r32"] = replace(
    EXPERIMENTS["cradiov4h_apex"],
    run_name="cradiov4h_apex_r32",
    lora_r=32,
    lora_alpha=64,
    epochs_peft=10,
    epochs_partial=0,
    save_top_k=2,
    early_stopping=0,
    soup_strategy="none",
    init_lora_weights="pissa_niter_16",
    mixing_mode="none",
    use_heavy_aug=False,
)
```

---

## PART F — SigLIP2 STANDALONE (Already In Codebase!)

Your codebase already has `siglip2.py` with `SigLIP2Classifier` and `GatedActivation`. The backbone preset `SIGLIP2_SO400M` exists in `backbones.py`. But there are **NO SigLIP2 experiments** in `experiments.py`.

### F1. Add SigLIP2 Apex Experiment

SigLIP2-SO400M is 412M params with 1152-dim features. Already has:
- GatedActivation (Adelaide 2026) ✅
- MAP head pooling (correct, no CLS) ✅
- DoRA support ✅
- 3-stage head (512→256→2) ✅

```python
EXPERIMENTS["siglip2_apex"] = replace(
    SIGLIP2_SO400M,
    run_name="siglip2_apex",
    local_data_dir="clean_dataset",
    adapter_method="dora",      # DoRA r=4 validated by Adelaide 2026
    lora_r=4,
    lora_alpha=8,
    lora_dropout=0.05,
    target_modules="auto",      # resolves to q_proj/v_proj for SigLIP2
    use_rslora=False,
    init_lora_weights="pissa_niter_16",
    image_size=384,             # SigLIP2-SO400M native
    gradient_checkpointing=True,
    pooling="cls",              # = MAP head (pooler_output)
    head_dropout=0.15,
    loss_type="poly",           # PolyLoss better for SigLIP2 backbone
    poly_epsilon=2.0,
    label_smoothing=0.01,
    epochs_peft=60,
    lr_peft=5e-5,               # Lower than DINOv3 — SigLIP2 is more sensitive
    batch_size=8,               # 384px is cheaper than 518px
    grad_accum=4,               # effective batch = 32
    warmup_ratio=0.05,
    weight_decay=0.10,
    lr_scheduler="cosine",
    grad_clip=1.0,
    epochs_partial=12,
    unfreeze_last_n=4,          # 4 of 27 blocks
    lr_partial=1e-5,
    use_llrd=True,
    llrd_decay=0.90,
    mixing_mode="cutmix",
    use_heavy_aug=True,
    crop_scale_min=0.72,
    use_ema=True,
    ema_decay=0.999,
    soup_strategy="uniform",
    save_top_k=8,
    use_calibration=True,
    calibration_method="enhanced",
    tta_eval="none",
    tta_infer="auto",
    val_model_split=0.10,
    val_calib_split=0.05,
    test_split=0.10,
    torch_compile=False,
    bf16=True,
    early_stopping=20,
)
```

### F2. SigLIP2 LR Grid
```python
for lr_val, lr_name in [(3e-5, "3e5"), (5e-5, "5e5"), (1e-4, "1e4")]:
    EXPERIMENTS[f"siglip2_apex_lr_{lr_name}"] = replace(
        EXPERIMENTS["siglip2_apex"],
        run_name=f"siglip2_apex_lr_{lr_name}",
        lr_peft=lr_val,
        epochs_peft=10,
        epochs_partial=0,
        save_top_k=2,
        early_stopping=0,
        soup_strategy="none",
        mixing_mode="none",
        use_heavy_aug=False,
    )
```

**Why SigLIP2 standalone matters**: For the final 3-model ensemble (DINOv3 + C-RADIOv4 + SigLIP2), each model makes different errors. SigLIP2 is text-aligned (semantic), DINOv3 is structural (spatial), C-RADIOv4 blends both. Three orthogonal error patterns → strongest ensemble.

---

## PART G — ENSEMBLE STRATEGY (Final Stage)

After individual models are trained:

### G1. 2-Model Ensemble: DINOv3 + C-RADIOv4
```bash
python -m roadwork_classifier.infer.ensemble \
    --models runs/dinov3h_apex/best runs/cradiov4h_apex/best \
    --weights 0.5 0.5 \
    --test-dir clean_dataset \
    --calibrate
```

### G2. 3-Model Ensemble: DINOv3 + C-RADIOv4 + SigLIP2
```bash
# DO NOT hardcode weights — use optimization on val_calib split
python -m roadwork_classifier.infer.ensemble \
    --models runs/dinov3h_apex/best runs/cradiov4h_apex/best runs/siglip2_apex/best \
    --weights 0.33 0.33 0.33 \
    --test-dir clean_dataset \
    --calibrate \
    --optimize-weights  # Nelder-Mead or grid search on val_calib split
```
Note: Initial weights 0.33/0.33/0.33 are just the starting point for optimization.
The `--optimize-weights` flag should search for MCC-maximizing weights on val_calib.
Never ship pre-specified weights — always optimize empirically.

### G3. Soup Strategy (Two Levels)

**Level 1: Uniform soup WITHIN each run** — average top-8 checkpoints from a single training run.
Same hyperparams, different epochs → uniform is correct (Model Soup paper, ICML 2022).
```bash
python -m roadwork_classifier.train.run soup --experiment dinov3h_apex --strategy uniform
python -m roadwork_classifier.train.run soup --experiment cradiov4h_apex --strategy uniform
python -m roadwork_classifier.train.run soup --experiment siglip2_apex --strategy uniform
```

**Level 2: Greedy soup ACROSS grid variants** — iteratively merge the best checkpoint from each
LR/loss/adapter grid run, keeping only if val MCC improves. Different hyperparams → checkpoints
have variable quality → greedy outperforms uniform here.
```bash
# After all C-RADIOv4 grid runs complete:
python -m roadwork_classifier.train.run soup \
    --experiments cradiov4h_apex_lr_5e5 cradiov4h_apex_lr_1e4 cradiov4h_apex_lr_2e4 \
                  cradiov4h_apex_poly_lr_1e4 cradiov4h_apex_dora_lr_1e4 \
    --strategy greedy \
    --val-split val_model
# Expected: +0.5-0.7% over single best grid run
```

---

## PART H — WHAT TO SKIP (Claims That Are Wrong or Low-Value)

| Suggestion | Verdict | Reason |
|---|---|---|
| Add `norm1`/`norm2` to LoRA targets | **WRONG** | LayerNorm is not nn.Linear. PEFT LoRA can't target it. Would crash or silently no-op. |
| Sigmoid activation in head | **WRONG** | Sigmoid saturates gradients in MLP. GELU is correct. SigLIP2's contrastive loss ≠ head activation. |
| `label_smoothing=0.1` | **WRONG** | NOBLE paper (2603.06492) warns CutMix + high smoothing = triple regularization. Keep 0.01. |
| `ema_decay=0.9995` for C-RADIO | **MARGINAL** | Difference from 0.999 is negligible at batch 32. Not worth the complexity. |
| FlashAttention-3 forced | **UNNECESSARY** | PyTorch 2.10+ auto-selects best attention backend via SDPA. Manual override can break on non-H100. |
| Molmo/Qwen VL as encoder | **WRONG** | VLM encoders, not standalone classifiers. Weaker than SigLIP2-g at classification. |
| Temperature scaling | **ALREADY DONE** | Your `calibration_method="enhanced"` already includes temperature scaling + more. |

---

## EXECUTION ORDER

### Phase 1: Verification (30 min, no GPU)
1. Verify C-RADIOv4 adaptor API access (`hasattr(model, 'adaptors')`)
2. Check dataset image dimensions (are they 16:9 dashcam or already square?)
3. Verify adaptor key names (`'siglip2'` vs `'siglip_2'` vs other)

### Phase 2: Code Changes (2-3 hours)
1. Add new fields to `base.py` (Part C)
2. Update `cradiov4.py` — adaptor head + 3-stage classifier (A1 + A2)
3. Update `build_cradiov4()` — aspect-preserve option (A5)
4. Update `trainer_factory.py` — head LR separation (A8)
5. Update `experiments.py` — fix cradiov4h_apex + add grid variants (A3 + Part E)
6. Add SigLIP2 experiments (Part F)
7. Smoke test: `python -m roadwork_classifier.train.run train --experiment dinov3_minimal`

### Phase 3: DINOv3 Training (~21 GPU hrs)
1. Run LR grid: `dinov3h_apex_lr_5e5`, `_lr_1e4`, `_lr_2e4` (~3 hrs each)
2. Pick best LR → update `dinov3h_apex`
3. Run full `dinov3h_apex` (Stage 1: 80 epochs + Stage 2: 20 epochs, ~18 hrs)
4. Apply uniform soup to top-8 checkpoints

### Phase 4: C-RADIOv4 Training (~24 GPU hrs)
1. Run LR grid: `cradiov4h_apex_lr_5e5/1e4/2e4` + poly + dora variants (~3 hrs each)
2. Pick best LR + loss + adapter → update `cradiov4h_apex`
3. Run full `cradiov4h_apex` (~16 hrs)
4. Apply uniform soup

### Phase 5: SigLIP2 Training (~18 GPU hrs)
1. Run LR grid: `siglip2_apex_lr_3e5/5e5/1e4` (~2 hrs each)
2. Pick best LR → run full `siglip2_apex` (~12 hrs)
3. Apply uniform soup

### Phase 6: Ensemble + Calibration (~1 hr)
1. 2-model ensemble (DINOv3 + C-RADIOv4)
2. 3-model ensemble (DINOv3 + C-RADIOv4 + SigLIP2)
3. Optimize ensemble weights on val_calib split
4. Apply enhanced calibration (Venn-ABERS + Beta + Platt + ATS-CP)
5. Report final MCC/Accuracy/AUROC on held-out test split

---

## EXPECTED PERFORMANCE TRAJECTORY

| Stage | Model | Expected MCC | Expected Accuracy |
|---|---|---|---|
| Current best | dinov3h_max (224px) | 0.822 | 94.25% |
| After Phase 3 | dinov3h_apex (518px, LoRA r64) | 0.87-0.90 | 96-97% |
| After Phase 4 | cradiov4h_apex (dual head, 512px) | 0.84-0.88 | 95-97% |
| After Phase 5 | siglip2_apex (384px, DoRA r4) | 0.78-0.84 | 92-95% (ensemble diversity value, not standalone champion) |
| 2-model ensemble | DINOv3 + C-RADIOv4 | 0.91-0.94 | 97-98.5% |
| 3-model ensemble | DINOv3 + C-RADIOv4 + SigLIP2 | 0.93-0.96 | 98-99% |
| + Calibration | Final production model | **0.94-0.97** | **98-99%** |

---

## TOTAL GPU TIME ESTIMATE

| Phase | Hours |
|---|---|
| DINOv3 LR grid | 9 |
| DINOv3 full apex | 18 |
| C-RADIOv4 LR grid (6 variants) | 18 |
| C-RADIOv4 full apex | 16 |
| SigLIP2 LR grid | 6 |
| SigLIP2 full apex | 12 |
| Ensemble + calibration | 1 |
| **Total** | **~80 GPU hrs** |

On A100 80GB: ~3-4 days sequential, ~2 days with parallel grid runs.
On RTX 4090 24GB: Use `dinov3h_apex_384` fallback, ~5-6 days.

---

## FILES TO MODIFY

| File | Changes |
|---|---|
| `config/base.py` | Add 5 new fields: use_dual_head, use_siglip2_head, aspect_preserve, image_width, lr_head_multiplier |
| `model/cradiov4.py` | Adaptor head loading, 3-stage classifier, aspect-preserve in build_cradiov4() |
| `model/dinov3.py` | Optional 3-stage classifier for cls_mean (after baseline validated) |
| `config/experiments.py` | Fix cradiov4h_apex + add 5 new grid variants + SigLIP2 experiments |
| `train/trainer_factory.py` | Head LR separation for non-LLRD Stage 1 |

---

## THINGS THAT NEED VERIFICATION BEFORE CODING

1. **C-RADIOv4 adaptor API**: Load with `AutoConfig.adaptor_names=["siglip2","dino_v3"]` + `AutoModel.from_pretrained()`. Check if `.adaptors` dict is populated. If not, try `torch.hub.load()`.
2. **Adaptor key names**: LIKELY RESOLVED — RADIO README + GitHub issue #163 confirm keys are `"siglip2"` and `"dino_v3"` for C-RADIOv4 (NOT `"siglip2-g"` which was C-RADIOv3). Still run `print(list(model.adaptors.keys()))` to confirm.
3. **Adaptor output dims**: Run dummy forward, print `.summary.shape` for each adaptor. Don't assume 1152/1280 — may be different.
4. **Adaptor access path**: Is it `model.adaptors[key]` or `model.model.adaptors[key]`? Depends on wrapping.
5. **Dataset image dimensions**: Are they 16:9 dashcam or already cropped?
6. **SigLIP2 LoRA targets**: Does `"auto"` resolve correctly for SiglipVisionModel?

---

## WHAT'S DIFFERENT FROM WHAT THE OTHER AGENTS SAID

| Agent Claim | My Verdict |
|---|---|
| "RSLoRA gives 8× smaller contribution at r=16" (improvement11.md) | **WRONG** — VERIFIED from PEFT source: RSLoRA = `alpha/sqrt(r)` = 8.0 (4× LARGER than standard 2.0). But improvement12.md is correct that this OVER-AMPLIFIES at r=16 → disable RSLoRA. |
| "EVA will crash on C-RADIOv4" (improvement9.md) | **PARTIALLY WRONG** — EVA won't crash (shapes work), but rank decomposition is semantically misaligned for fused QKV. PiSSA is still better. |
| "Use torch.hub.load for C-RADIOv4" (improvement10/11) | **FALLBACK** — Try HF AutoModel with `AutoConfig.adaptor_names` first (compatible with PEFT). Only switch to torch.hub if HF doesn't expose adaptors. |
| "Adaptor keys are 'siglip2-g' and 'dino_v2'" (improvement12.md first section) | **SELF-CONTRADICTORY** — Same doc later says 'dino_v3'. Multiple docs disagree. MUST verify at runtime. |
| "Head bottleneck fix gives +0.5-1%" (my original plan) | **OVERSTATED** — improvement12.md correctly notes for binary classification, head matters less. Realistic: +0.1-0.3%. |
| "Dual-head dim = 2432 (1152+1280)" (my original plan) | **POSSIBLY WRONG** — DINOv3 adaptor may output 1536 from DINOv3-7B teacher. Auto-detect, never hardcode. |
| "Aspect-preserve VRAM is 3x (O(N²))" (improvement12.md) | **WRONG** — With FlashAttention/SDPA, attention is O(N) memory. Real increase ~75% for activations. |
| "Aspect-preserving resize is complex" (improvement9.md) | **WRONG** — It's ~10 lines in build_cradiov4(). |
| "Add norm1/norm2 to LoRA" (improvement9.md) | **WRONG** — LayerNorm ≠ Linear. PEFT can't LoRA it. |
| "SigLIP2-g-512 standalone" (improvement9.md) | **OVERKILL** — You already have SigLIP2-SO400M at 384px in your codebase. Use that. |
| "No head LR separation" (improvement10/11) | **CORRECT** — Stage 1 PEFT uses single LR. Verified in trainer_factory.py. |
| "SigLIP2 standalone = MCC 0.82-0.86" (my original plan) | **OVERSTATED** — Realistic for domain-specific task: MCC 0.78-0.84. Still valuable for ensemble diversity. |
| "Ensemble weights 0.4/0.35/0.25" (my original plan) | **REMOVED** — Arbitrary. Use Nelder-Mead optimization on val_calib split. |
