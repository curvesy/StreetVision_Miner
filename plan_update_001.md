# PLAN UPDATE 001 — Roadwork Classifier 2026 Comprehensive Upgrade

**Date**: 2026-04-09 (revised with improvement4/10/12 corrections + deep 2026 research)
**Current Best**: MCC 0.8218, Accuracy 94.25% (dinov3h_max, 224px)
**Target**: MCC 0.95+, Accuracy 98-99%
**Sources**: improvement4-12.md + independent verification against live codebase + PEFT source code audit + 2026 web research (NVlabs README, arXiv 2602.09689, arXiv 2603.17782, PEFT docs)
**GPU**: Rented (A100/H100 class). NOT local laptop.

---

## KEY INSIGHT

> **The missing 1-3% is NOT mainly a backbone problem — it is a pipeline rigor problem.**
> Your backbone choices (DINOv3-H + C-RADIOv4-H + SigLIP2) are already 2026-strong.
> The path to 99% is: verify the C-RADIOv4 path, fix RSLoRA scaling, calibrate before ensembling,
> add MonoSoup, separate calibration from model selection, and mine/fix hard examples.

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

## PLAN-VS-CODE IMPLEMENTATION STATUS

| Item | In Plan | In Code | Status |
|---|---|---|---|
| `use_rslora=False` (C-RADIOv4) | yes | NO | **BLOCKER** |
| `use_rslora=False` (DINOv3) | yes (NEW) | NO | **BLOCKER** |
| `init_lora_weights="pissa_niter_16"` (C-RADIOv4) | yes | NO | **BLOCKER** |
| Adaptor key `"siglip2-g"` (not `"siglip2"`) | yes (NEW) | NO | **BLOCKER** |
| `use_dual_head` field in base.py | yes | NO | **BLOCKER** |
| `use_siglip2_head` field in base.py | yes | NO | **BLOCKER** |
| `lr_head_multiplier` field in base.py | yes | NO | **BLOCKER** |
| torch.hub C-RADIOv4 loading path | yes (NEW) | NO | **ADD** |
| 3-stage classifier head | yes | NO | medium |
| SigLIP2 experiments in experiments.py | yes | NO | pending |
| Grid variants (DoRA/Poly/r32) | yes | NO | pending |
| MonoSoup phase | yes (NEW) | NO | **ADD** |
| Per-backbone calibration before ensemble | yes (NEW) | NO | **ADD** |
| `get_nearest_supported_resolution()` | yes (NEW) | NO | **ADD** |
| Hard-example mining loop | yes (NEW) | NO | **ADD** |
| `aspect_preserve` / `image_width` fields | yes | NO | low prio |

---

## PHASE 0 — VERIFICATION GATE (30 min, no GPU training)

**Do this BEFORE any code changes or GPU time. This is the most important phase.**

### 0a. C-RADIOv4 Adaptor Smoke Test

```bash
python -c "
from transformers import AutoConfig, AutoModel
import torch

# === METHOD 1: HuggingFace with adaptor_names ===
print('=== HF Adaptor Loading ===')
try:
    cfg = AutoConfig.from_pretrained('nvidia/C-RADIOv4-H', trust_remote_code=True)
    cfg.adaptor_names = ['siglip2-g', 'dino_v3']  # CONFIRMED keys from NVlabs README
    m = AutoModel.from_pretrained('nvidia/C-RADIOv4-H', trust_remote_code=True, config=cfg)
    print('  Type:', type(m))
    # Check adaptor dict
    for path in [m, getattr(m, 'model', None)]:
        if path and hasattr(path, 'adaptors'):
            print('  Adaptor keys:', list(path.adaptors.keys()))
    # Dummy forward
    x = torch.randn(1, 3, 512, 512)
    out = m(x)
    print('  Output type:', type(out))
    if isinstance(out, dict):
        for k, v in out.items():
            print(f'    {k}: summary={v.summary.shape}')
    elif isinstance(out, tuple):
        print(f'    summary={out[0].shape}, spatial={out[1].shape}')
    print('  HF ADAPTOR LOADING: SUCCESS')
except Exception as e:
    print(f'  HF ADAPTOR LOADING: FAILED — {e}')

# === METHOD 2: torch.hub ===
print()
print('=== TorchHub Adaptor Loading ===')
try:
    radio = torch.hub.load('NVlabs/RADIO', 'radio_model',
                            version='c-radio_v4-h',
                            adaptor_names=['siglip2-g'],
                            skip_validation=True)
    radio.eval()
    x = torch.randn(1, 3, 512, 512)
    out = radio(x)
    print('  Output type:', type(out))
    if isinstance(out, dict):
        for k, v in out.items():
            print(f'    {k}: summary={v[0].shape if isinstance(v, tuple) else v.summary.shape}')
    print('  TORCH.HUB ADAPTOR LOADING: SUCCESS')
except Exception as e:
    print(f'  TORCH.HUB ADAPTOR LOADING: FAILED — {e}')
"
```

### 0b. Resolution Verification

```python
# After loading model (either HF or torch.hub):
if hasattr(model, 'get_nearest_supported_resolution'):
    nearest = model.get_nearest_supported_resolution(height=512, width=512)
    print(f'Nearest supported resolution for 512x512: {nearest}')
else:
    print('get_nearest_supported_resolution() not available on this model object')
```

### 0c. Block Count + Architecture

```python
# Verify 32 blocks for ViT-H:
vit = model.model if hasattr(model, 'model') else model
if hasattr(vit, 'blocks'):
    print(f'Block count: {len(vit.blocks)}')  # expect 32
```

### 0d. Dataset Image Dimensions

```bash
python -c "
from PIL import Image; import os
sizes = set()
for cls in ['roadwork', 'no_roadwork']:
    d = f'clean_dataset/{cls}'
    if os.path.isdir(d):
        for f in os.listdir(d)[:50]:
            img = Image.open(f'{d}/{f}')
            sizes.add(img.size)
print('Image dimensions found:', sorted(sizes))
# If 16:9 → aspect_preserve=True is valuable
# If already square → skip aspect_preserve
"
```

### 0e. SigLIP2 LoRA Target Verification

```python
# Verify target_modules="auto" resolves for SigLIP2:
from transformers import AutoModel
m = AutoModel.from_pretrained('google/siglip2-so400m-patch14-384')
linear_names = [n for n, mod in m.named_modules() if 'Linear' in type(mod).__name__]
print('SigLIP2 linear modules:', [n for n in linear_names if 'proj' in n or 'fc' in n][:20])
```

### Phase 0 Decision Rule

After running all tests:
- **HF adaptors work** → use HF path (cleaner PEFT integration with existing codebase)
- **HF adaptors fail** → use torch.hub path (robust fallback, documented by NVIDIA)
- **Both fail** → use blended 2560-dim summary via HF (always works, still strong)

**⚠️ HF adaptor loading is documented by NVIDIA but the README is internally inconsistent (one section shows HF adaptor usage, another says "Adaptors currently only supported with TorchHub"). Therefore HF adaptor loading must be treated as UNVERIFIED until the Phase 0 smoke test passes. TorchHub is the robust fallback for adaptor-head work.**

---

## PART A — C-RADIOv4 FIXES (Highest Impact, Do First)

These are verified against actual code. Every line reference is from live files.

---

### A1. SigLIP2-g Adaptor Head — THE #1 CHANGE (+2-3% accuracy)

**Problem**: `cradiov4.py:146` does `summary, _spatial = self.backbone(pixel_values)` → gets 2560-dim blended summary (SigLIP2 + DINOv3 + SAM3 mixed). For binary classification, this dilutes the text-aligned SigLIP2 signal with SAM3 segmentation noise.

**Fix**: Use per-teacher adaptor heads from C-RADIOv4 API.

**⚠️ ADAPTOR KEY NAMES — NOW CONFIRMED:**
The official NVlabs RADIO README confirms C-RADIOv4 adaptor keys are:
- **`"siglip2-g"`** (NOT `"siglip2"` — that was older RADIO versions)
- **`"dino_v3"`**
- **`"sam3"`**

Still run `print(list(model.adaptors.keys()))` in Phase 0 to double-confirm in your environment.

**What to change in `cradiov4.py`** — HF path:

```python
# In CRADIOv4Classifier.__init__():

# CORRECT: Pass adaptor_names via AutoConfig BEFORE loading
from transformers import AutoConfig, AutoModel

cfg = AutoConfig.from_pretrained(HF_REPO, trust_remote_code=True)
cfg.adaptor_names = ["siglip2-g", "dino_v3"]  # CONFIRMED from NVlabs README
self.backbone = AutoModel.from_pretrained(
    HF_REPO,
    trust_remote_code=True,
    config=cfg,
    torch_dtype=torch.bfloat16 if bf16 else torch.float32,
)

# In forward():
output = self.backbone(pixel_values)
# If output is dict (adaptor mode):
siglip2_feat = output["siglip2-g"].summary
dinov3_feat = output["dino_v3"].summary
pooled = torch.cat([siglip2_feat, dinov3_feat], dim=-1).float()
```

**What to change in `cradiov4.py`** — torch.hub fallback path (if HF adaptors fail in Phase 0):

```python
# In CRADIOv4Classifier.__init__() — torch.hub branch:
import torch

self.backbone = torch.hub.load(
    'NVlabs/RADIO', 'radio_model',
    version='c-radio_v4-h',
    adaptor_names=['siglip2-g'],
    skip_validation=True,  # needed on rented GPUs
)
self.backbone.eval()

# PEFT wrapping for torch.hub model (substring matching works):
from peft import LoraConfig, get_peft_model
lora_cfg = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["qkv", "proj", "fc1", "fc2"],  # substring matches model.blocks.X.attn.qkv etc.
    lora_dropout=0.1, bias="none",
    init_lora_weights="pissa_niter_16",
)
self.backbone = get_peft_model(self.backbone, lora_cfg)
self.backbone.print_trainable_parameters()

# Forward with torch.hub:
output = self.backbone(pixel_values)
siglip2_summary, siglip2_features = output['siglip2-g']
```

**⚠️ AUTO-DETECT summary_dim — NEVER hardcode dimensions:**

Adaptor output dimensions are estimates only — must be discovered at runtime:
- Default blended summary (no adaptors): ~2560-dim (confirmed live)
- SigLIP2-g adaptor summary: ~1152-dim (ESTIMATE — from SigLIP2-g teacher, verify in Phase 0)
- DINOv3 adaptor summary: ~1536-dim (ESTIMATE — from DINOv3-7B teacher, verify in Phase 0)
- Dual-head concat: ~2688-dim (ESTIMATE — auto-detect required)

```python
# In __init__(), after loading backbone:
with torch.no_grad():
    dummy = torch.zeros(1, 3, 512, 512)  # use training resolution
    out = self.backbone(dummy)
    if self.use_dual_head:
        d1 = out["siglip2-g"].summary.shape[-1]
        d2 = out["dino_v3"].summary.shape[-1]
        summary_dim = d1 + d2
    elif self.use_siglip2_head:
        summary_dim = out["siglip2-g"].summary.shape[-1]
    else:
        summary_dim = out[0].shape[-1] if isinstance(out, tuple) else out.shape[-1]
print(f"C-RADIOv4 summary_dim: {summary_dim} (auto-detected)")
```

**Resolution**: Use `get_nearest_supported_resolution()` when available:
```python
# In build_cradiov4(), after loading model:
if hasattr(model.backbone, 'get_nearest_supported_resolution'):
    h, w = model.backbone.get_nearest_supported_resolution(
        height=config.image_size, width=config.image_size
    )
    print(f"Nearest supported resolution: {h}x{w}")
```

**New config fields needed in `base.py`**:
```python
use_dual_head: bool = False      # Use SigLIP2-g + DINOv3 adaptor heads (C-RADIOv4 only)
use_siglip2_head: bool = False   # Use SigLIP2-g adaptor head only
```

**Expected gain**: +2-3% accuracy, +0.04-0.07 MCC
**Confidence**: HIGH (documented API, confirmed key names)
**Risk**: Adaptor loading path needs Phase 0 runtime verification first

---

### A2. Classification Head Upgrade — 3-Stage Bottleneck (+0.1-0.3%)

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

**Expected gain**: +0.1-0.3% (for binary classification, head architecture matters less than for multi-class — the original +0.5-1% estimate was overstated)
**Confidence**: HIGH for correctness, MEDIUM for impact size

---

### A3. PiSSA Instead of EVA for C-RADIOv4 (Saves time + Safer for fused QKV)

**Problem**: `experiments.py:283` has `init_lora_weights="eva"` for `cradiov4h_apex`. C-RADIOv4 has fused `attn.qkv: Linear(1280, 3840)` — EVA's activation SVD decomposes the input space without separating Q/K/V streams, which is semantically misaligned. PiSSA does weight-space SVD directly (60 seconds, no data dependency).

**Method preference** (not a proven theorem):
- **EVA preferred for DINOv3** — DINOv3 has separate q_proj/k_proj/v_proj, so EVA's activation-based SVD is semantically clean. EVA shows larger gradient norms → faster convergence. Justified for apex runs (~10-15 min overhead).
- **PiSSA preferred for C-RADIOv4** — fused QKV makes EVA's activation SVD mix Q/K/V directions. PiSSA's weight-space SVD avoids this. Also much faster (60s).
- **PiSSA for ALL grid searches** — 60s init vs 10-15 min makes grids much cheaper.

**Fix in `experiments.py`**:
```python
# In EXPERIMENTS["cradiov4h_apex"]:
init_lora_weights="pissa_niter_16",  # was "eva"
```

**Grid experiments already correct** — they use `pissa_niter_16`.

**Expected gain**: Saves GPU hours, slightly better init for fused QKV
**Confidence**: HIGH (verified code path in adapters.py:261-262)

---

### A4. RSLoRA Scaling Fix — BOTH C-RADIOv4 AND DINOv3

**Problem**: RSLoRA changes scaling from `alpha/r` to `alpha/sqrt(r)`.

**VERIFIED from PEFT 0.18.1 source code** (`peft/tuners/lora/layer.py:200`):
```python
# RSLoRA:  self.scaling[adapter_name] = lora_alpha / math.sqrt(r)
# Standard: self.scaling[adapter_name] = lora_alpha / r
```

**C-RADIOv4 apex** (`r=16, alpha=32, use_rslora=True`):
- Standard LoRA: `32/16 = 2.0`
- RSLoRA: `32/sqrt(16) = 32/4 = 8.0` (4x larger)

**DINOv3 apex** (`r=64, alpha=128, use_rslora=True`):
- Standard LoRA: `128/64 = 2.0`
- RSLoRA: `128/sqrt(64) = 128/8 = 16.0` (8x larger)

**⚠️ The DINOv3 case is WORSE than C-RADIOv4.** Combined with `lr_peft=1e-4`, the effective LR on LoRA weight updates is `1e-4 × 16.0 = 1.6e-3`. This is a strong risk factor for the gradient norm spikes observed at epochs 3 and 5 in previous training logs. (Note: the scaling arithmetic is a heuristic indicator of risk, not a mathematically decisive proof of the exact failure cause.)

RSLoRA was designed for high-rank (r>=64) to prevent gradient collapse — but scaling=16.0 with a high LR on a small dataset can overshoot instead of stabilize.

**Fix — disable RSLoRA by default for BOTH backbones:**

```python
# DEFAULT for cradiov4h_apex:
use_rslora=False,   # was True → scaling was 8.0, now 2.0
lora_alpha=32,

# DEFAULT for dinov3h_apex:
use_rslora=False,   # was True → scaling was 16.0, now 2.0
lora_alpha=128,     # standard scaling = 128/64 = 2.0
```

**Grid variants to test RSLoRA as ablation:**
```python
# C-RADIOv4: RSLoRA with reduced alpha to match ~2.0 scaling
EXPERIMENTS["cradiov4h_apex_rslora_a8_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_rslora_a8_lr_1e4",
    use_rslora=True,
    lora_alpha=8,   # RSLoRA: 8/sqrt(16) = 2.0
)

# DINOv3: RSLoRA with reduced alpha
EXPERIMENTS["dinov3h_apex_rslora_a64"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_rslora_a64",
    use_rslora=True,
    lora_alpha=64,  # RSLoRA: 64/sqrt(64) = 8.0
    epochs_peft=10, epochs_partial=0,
    soup_strategy="none", mixing_mode="none", use_heavy_aug=False,
)
```

**Expected gain**: Prevents instability, may improve convergence
**Confidence**: HIGH (verified from PEFT source code)

---

### A5. Aspect-Preserving Resize for Dashcam (+0.5-1.5%)

**Problem**: `cradiov4.py:176-178` forces 512x512 center crop. Dashcam images are 16:9 — center crop loses left/right road shoulder context where roadwork cones/barriers typically appear.

**Current code** (`cradiov4.py:176-178`):
```python
processor.do_resize = True
processor.size = {"shortest_edge": config.image_size}
processor.crop_size = {"height": config.image_size, "width": config.image_size}
```

**Fix**: C-RADIOv4 uses CPE (Conditional Positional Encoding), trained on non-square inputs. Supports any resolution from 256-2048 in 16px increments.

```python
# In build_cradiov4():
if getattr(config, 'aspect_preserve', False):
    h = config.image_size  # 512
    w = getattr(config, 'image_width', round(h * 16 / 9 / 16) * 16)  # 896
    # Use get_nearest_supported_resolution() if available
    if hasattr(model.backbone, 'get_nearest_supported_resolution'):
        h, w = model.backbone.get_nearest_supported_resolution(height=h, width=w)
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

**⚠️ VRAM IMPACT**: Token count increases from 32x32=1024 to ~56x32=1792. With FlashAttention/SDPA (PyTorch 2.10+), attention is O(N) memory not O(N^2) — so VRAM increase is ~75% for activations, not 3x.

**⚠️ VERIFY FIRST**: Check in Phase 0 (step 0d) if your dataset actually contains 16:9 dashcam images or if they're already cropped/square.

**Expected gain**: +0.5-1.5% on dashcam-source images (IF images are actually 16:9)
**Confidence**: MEDIUM-HIGH (real benefit, but depends on actual image dimensions)
**Priority**: Do AFTER basic C-RADIOv4 runs work. It's an optimization, not a prerequisite.

---

### A6. PolyLoss Grid Variant (Free A/B Test)

**Problem**: `cradiov4h_apex` uses `loss_type="focal"`. Your `losses.py:28-76` already has PolyLoss implemented. ICAART 2026 found PolyLoss > FocalLoss for ViT on balanced binary tasks. Your 80:20 split is mild imbalance — Focal's gamma=2.0 may be overkill.

The 2026 MonoSoup paper (arXiv 2602.09689) also notes that checkpoint diversity from varied loss functions is one of the strongest soup diversity generators. PolyLoss vs Focal will produce different decision boundaries → better greedy soup candidate pool.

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
**Cost**: 3 GPU hours

---

### A7. DoRA Grid Variant for C-RADIOv4 (+0.5-1%)

**Problem**: DoRA separates weight magnitude from direction. C-RADIOv4's multi-teacher weights push in opposing directions (SigLIP2 vs DINOv3). DoRA's magnitude recalibration helps here. At r=16, DoRA overhead is ~8%.

Note from arXiv 2603.17782: at high rank + all-linear, DoRA and LoRA perform nearly identically (83.14% vs 83.16%). DoRA's advantage is mainly under capacity constraints (low rank, few target modules). So this is a grid experiment, not a clear default winner.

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

## PART B — DINOv3 CHANGES (Already Configured, Key Fixes)

---

### B1. DINOv3 RSLoRA Fix — CRITICAL

**This is the single biggest free win in the plan.**

Current `dinov3h_apex` in experiments.py:
```python
use_rslora=True,      # ← scaling = 128/sqrt(64) = 16.0
lora_alpha=128,
lora_r=64,
```

**Fix**: Disable RSLoRA by default. Standard scaling = 128/64 = 2.0 is healthy.
```python
use_rslora=False,     # ← scaling = 128/64 = 2.0 (was 16.0)
lora_alpha=128,
lora_r=64,
```

r=64 is a strong candidate for small datasets — arXiv 2603.17782 shows r=64 all-linear = 83.16% vs r=16 = 80.40% on ~2K images. But this does NOT mean r=64 is universally best across all backbones. Keep r=32 as a backup ablation. The rank advantage interacts with RSLoRA, alpha, target modules, backbone size, and dataset size.

### B2. DINOv3 Head — Consider Same 3-Stage Fix

**Current** (`dinov3.py:87-94`): `head_dim → 256 → 2` with mid-LN.
- With `cls_mean` pooling: `head_dim = 1280*2 = 2560 → 256 → 2` (10x compression, same problem as C-RADIOv4)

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

### B3. DINOv3 early_stopping=20

**Current code** (`experiments.py:138`): `early_stopping=20`

Keep 20. Stage 2 runs 20 epochs with LLRD. Deep blocks with `llrd_decay=0.92` at 6 blocks deep get `lr * 0.92^6 = 0.6x` of base LR — these take longer to converge. 12 is too aggressive for Stage 2.

**No action needed** — current value of 20 is correct.

---

## PART C — NEW CONFIG FIELDS IN base.py

All new fields needed for the changes above:

```python
# In TrainConfig dataclass (base.py):

# C-RADIOv4 adaptor head control
use_dual_head: bool = field(
    default=False,
    metadata={"doc": "Use SigLIP2-g + DINOv3 dual adaptor heads (C-RADIOv4 only). "
              "Dim is auto-detected at init — never hardcoded. "
              "Requires adaptor_names in model config at load time."}
)

use_siglip2_head: bool = field(
    default=False,
    metadata={"doc": "Use SigLIP2-g adaptor head only (C-RADIOv4 only). "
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
    init_lora_weights="pissa_niter_16",   # CHANGED: was "eva" — saves time, safer for fused QKV
    # --- Resolution + Adaptor ---
    image_size=512,
    gradient_checkpointing=True,
    use_dual_head=True,                   # NEW: SigLIP2-g + DINOv3 dual head (auto-detect dim)
    # aspect_preserve=True,               # NEW: enable AFTER Phase 0 verifies image dimensions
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

### E1. C-RADIOv4 LR Grid (4 runs — NOW includes 2e-5)
```python
# NEW: Lower LR point — prudent probe for distilled multi-teacher model
EXPERIMENTS["cradiov4h_apex_lr_2e5"] = replace(
    EXPERIMENTS["cradiov4h_apex"],
    run_name="cradiov4h_apex_lr_2e5",
    lr_peft=2e-5,
    epochs_peft=10, epochs_partial=0,
    save_top_k=2, early_stopping=0, soup_strategy="none",
    init_lora_weights="pissa_niter_16",
    mixing_mode="none", use_heavy_aug=False, crop_scale_min=0.75,
    val_model_split=0.10,
)
```
Already exists: `cradiov4h_apex_lr_5e5`, `_lr_1e4`, `_lr_2e4`. These use `pissa_niter_16` ✅

### E2. PolyLoss Grid Variant
```python
EXPERIMENTS["cradiov4h_apex_poly_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_poly_lr_1e4",
    loss_type="poly",
    poly_epsilon=2.0,
    label_smoothing=0.01,
)
```

### E3. DoRA Grid Variant
```python
EXPERIMENTS["cradiov4h_apex_dora_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_dora_lr_1e4",
    adapter_method="dora",
)
```

### E4. RSLoRA Scaling Variants (ablation only — not defaults)
```python
# C-RADIOv4: RSLoRA with reduced alpha to match ~2.0 scaling
EXPERIMENTS["cradiov4h_apex_rslora_a8_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_rslora_a8_lr_1e4",
    use_rslora=True,
    lora_alpha=8,   # RSLoRA: 8/sqrt(16) = 2.0
)

# No RSLoRA, conservative scaling=1.0
EXPERIMENTS["cradiov4h_apex_norslora_a16_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_norslora_a16_lr_1e4",
    use_rslora=False,
    lora_alpha=16,   # standard: 16/16 = 1.0
)
```

### E5. r=32 Grid Variant (C-RADIOv4 — stronger candidate than r=16)
```python
EXPERIMENTS["cradiov4h_apex_r32"] = replace(
    EXPERIMENTS["cradiov4h_apex"],
    run_name="cradiov4h_apex_r32",
    lora_r=32,
    lora_alpha=64,
    epochs_peft=10, epochs_partial=0,
    save_top_k=2, early_stopping=0, soup_strategy="none",
    init_lora_weights="pissa_niter_16",dino
    mixing_mode="none", use_heavy_aug=False,
)
```

### E6. DINOv3 RSLoRA ablation
```python
EXPERIMENTS["dinov3h_apex_rslora_a64"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_rslora_a64",
    use_rslora=True,
    lora_alpha=64,  # RSLoRA: 64/sqrt(64) = 8.0 (vs default standard 2.0)
    epochs_peft=10, epochs_partial=0,
    save_top_k=2, early_stopping=0, soup_strategy="none",
    init_lora_weights="pissa_niter_16",
    mixing_mode="none", use_heavy_aug=False,
)
```

---

## PART F — SigLIP2 STANDALONE (Already In Codebase!)

Your codebase already has `siglip2.py` with `SigLIP2Classifier` and `GatedActivation`. The backbone preset `SIGLIP2_SO400M` exists in `backbones.py`. But there are **NO SigLIP2 experiments** in `experiments.py`.

SigLIP2 is the **cleaner, simpler third branch** — not the main heroic backbone. Valuable for:
- ensemble diversity (text-aligned features orthogonal to DINOv3/C-RADIOv4)
- calibration-friendly component (simpler architecture, more stable logits)

### F1. Add SigLIP2 Apex Experiment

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
    loss_type="poly",           # PolyLoss for soup diversity
    poly_epsilon=2.0,
    label_smoothing=0.01,
    epochs_peft=60,
    lr_peft=5e-5,
    batch_size=8,
    grad_accum=4,
    warmup_ratio=0.05,
    weight_decay=0.10,
    lr_scheduler="cosine",
    grad_clip=1.0,
    epochs_partial=12,
    unfreeze_last_n=4,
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
        epochs_peft=10, epochs_partial=0,
        save_top_k=2, early_stopping=0, soup_strategy="none",
        mixing_mode="none", use_heavy_aug=False,
    )
```

**Why SigLIP2 standalone matters**: For the final 3-model ensemble (DINOv3 + C-RADIOv4 + SigLIP2), each model makes different errors. SigLIP2 is text-aligned (semantic), DINOv3 is structural (spatial), C-RADIOv4 blends both. Three orthogonal error patterns → strongest ensemble.

---

## PART G — ENSEMBLE + CALIBRATION STRATEGY (Final Stage)

### G1. Two-Level Soup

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
    --experiments cradiov4h_apex_lr_2e5 cradiov4h_apex_lr_5e5 cradiov4h_apex_lr_1e4 \
                  cradiov4h_apex_lr_2e4 cradiov4h_apex_poly_lr_1e4 cradiov4h_apex_dora_lr_1e4 \
    --strategy greedy \
    --val-split val_model
# Expected: +0.5-0.7% over single best grid run
```

### G2. MonoSoup — Post-Hoc Single-Checkpoint Improvement (NEW — arXiv 2602.09689)

**Source**: "Model soups need only one ingredient" (Feb 2026)

MonoSoup is a data-free, hyperparameter-free, post-hoc method that edits a SINGLE checkpoint using SVD-based reweighting. It matches or exceeds multi-model soup methods while using only one fine-tuned checkpoint.

**Algorithm**:
1. Compute weight update per layer: `W = W_finetuned - W_pretrained`
2. SVD decomposition: `W = U Sigma V^T`
3. Partition into high-energy (task-specific) and low-energy (OOD-preserving) components using entropy-based effective rank
4. Compute reweighting coefficients from spectral decay ratio and alignment measure
5. Apply: `W_edited = lambda_high * W_high + lambda_low * W_low`
6. Construct final model: `theta_final = theta_pretrained + W_edited`

**Apply to**:
- Best DINOv3 checkpoint → compare vs uniform soup
- Best C-RADIOv4 checkpoint → compare vs uniform soup
- Best SigLIP2 checkpoint → compare vs uniform soup
- Keep only if MCC or calibrated AUROC improves

**Expected**: Comparable to uniform soup with ZERO extra checkpoints.
**Cost**: Negligible (SVD on CPU, ~10 min per model).

**Important**: Do BOTH MonoSoup AND classical soup — not one or the other. Compare:
1. Raw best checkpoint
2. MonoSoup on raw best
3. Uniform soup (top-8 checkpoints)
4. Greedy soup (across grid)
5. Pick winner by val_model MCC

### G3. Per-Backbone Calibration — MANDATORY before ensemble (NEW)

**Why this is critical**: Each backbone produces logits on different scales due to different pretraining objectives:
- DINOv3: self-supervised → may be underconfident
- C-RADIOv4: multi-teacher distilled → may be overconfident (Angular Dispersion loss)
- SigLIP2: text-aligned contrastive → different confidence distribution

Without per-model calibration, simple logit averaging is dominated by whichever backbone has larger logit magnitudes.

Strongly recommended practice supported by ensemble calibration research (GETS, ICLR 2025). The GETS paper is GNN-focused, but the principle — that ensembling models with different logit scales requires per-model calibration — is sound for any multi-backbone ensemble.

**Steps**:
```python
# In ensemble.py — add this BEFORE logit averaging:

# 1. Temperature-scale DINOv3 on val_calib → save T_dino
# 2. Temperature-scale C-RADIOv4 on val_calib → save T_radio
# 3. Temperature-scale SigLIP2 on val_calib → save T_siglip
# 4. Ensemble: avg(logits_dino/T_dino, logits_radio/T_radio, logits_siglip/T_siglip)
# 5. Optional: post-ensemble calibration (your existing "enhanced" method)

from scipy.optimize import minimize_scalar

def find_temperature(logits, labels):
    """Find optimal temperature T for a single model on val_calib."""
    def nll(T):
        scaled = logits / T
        probs = torch.softmax(scaled, dim=-1)
        return -torch.log(probs[range(len(labels)), labels]).mean().item()
    result = minimize_scalar(nll, bounds=(0.1, 10.0), method='bounded')
    return result.x
```

### G4. Ensemble — 2-Model and 3-Model

```bash
# 2-model ensemble: DINOv3 + C-RADIOv4
python -m roadwork_classifier.infer.ensemble \
    --models runs/dinov3h_apex/best runs/cradiov4h_apex/best \
    --weights 0.5 0.5 \
    --test-dir clean_dataset \
    --calibrate-per-backbone

# 3-model ensemble: DINOv3 + C-RADIOv4 + SigLIP2
python -m roadwork_classifier.infer.ensemble \
    --models runs/dinov3h_apex/best runs/cradiov4h_apex/best runs/siglip2_apex/best \
    --weights 0.33 0.33 0.33 \
    --test-dir clean_dataset \
    --calibrate-per-backbone \
    --optimize-weights  # Nelder-Mead on val_calib split
```

Note: Initial weights are just starting points for optimization. `--optimize-weights` searches for MCC-maximizing weights on val_calib. Never ship pre-specified weights — always optimize empirically.

### G5. Split Discipline (ENFORCED)

**Critical for reaching real 99%:**
- `val_model` (10%) = epoch eval, early stopping, checkpoint selection, model soup ingredient selection
- `val_calib` (5%) = calibration fitting, threshold sweep, ensemble weight optimization, per-backbone temperature scaling
- `test` (10%) = final reporting ONLY — never touched during development
- **NEVER** use val_model for calibration or vice versa — this is how you get 98% on val and 95% on test

---

## PART H — WHAT TO SKIP (Claims That Are Wrong or Low-Value)

| Suggestion | Verdict | Reason |
|---|---|---|
| Add `norm1`/`norm2` to LoRA targets | **WRONG** | LayerNorm is not nn.Linear. PEFT LoRA can't target it. Would crash or silently no-op. |
| Sigmoid activation in head | **WRONG** | Sigmoid saturates gradients in MLP. GELU is correct. SigLIP2's contrastive loss != head activation. |
| `label_smoothing=0.1` | **WRONG** | When using CutMix, keep label_smoothing at 0.0 or 0.01 — CutMix already provides soft labels, adding high smoothing = triple regularization. Test empirically rather than assert from any single paper. |
| `ema_decay=0.9995` for C-RADIO | **MARGINAL** | Difference from 0.999 is negligible at batch 32. Not worth the complexity. |
| FlashAttention-3 forced | **UNNECESSARY** | PyTorch 2.10+ auto-selects best attention backend via SDPA. Manual override can break on non-H100. |
| Molmo/Qwen VL as encoder | **WRONG** | VLM encoders, not standalone classifiers. Weaker than SigLIP2-g at classification. |
| Temperature scaling | **ALREADY DONE** | Your `calibration_method="enhanced"` already includes temperature scaling. Per-backbone calibration is the new addition. |
| "HF is broken, torch.hub only" | **TOO STRONG** | HF adaptor loading is documented by NVIDIA. The README is internally inconsistent, but HF may work. Phase 0 decides. |
| "r=64 is definitely best" | **TOO STRONG** | Supported by arXiv 2603.17782 for one DINOv3-like setup, but rank interacts with RSLoRA, alpha, target modules, backbone size, dataset size. Keep as strong candidate + ablate r=32. |
| "Per-backbone calibration is 2026 standard" | **TOO STRONG** | Strong recommendation supported by GETS (ICLR 2025), but GETS is about GNNs. The logic is sound; the "standard" label is overstated. |

---

## EXECUTION ORDER

### Phase 0: Verification (30 min, no GPU training)
1. Run C-RADIOv4 adaptor smoke test (HF + torch.hub)
2. Record: which path works, adaptor keys, summary dims, block count
3. Run `get_nearest_supported_resolution(512, 512)`
4. Check dataset image dimensions (16:9 or square?)
5. Verify SigLIP2 LoRA target resolution
6. **DECISION**: HF adaptors vs torch.hub vs blended summary

### Phase 1: Code Changes (2-3 hours)
1. Add new fields to `base.py` (Part C)
2. Update `cradiov4.py` — adaptor head + 3-stage classifier + resolution helper (A1 + A2 + A5)
3. Update `build_cradiov4()` — aspect-preserve option
4. Update `trainer_factory.py` — head LR separation (A8)
5. Update `experiments.py`:
   - Fix `cradiov4h_apex`: `use_rslora=False`, `init_lora_weights="pissa_niter_16"` (A3, A4)
   - Fix `dinov3h_apex`: `use_rslora=False` (B1)
   - Add grid variants (E1-E6)
   - Add SigLIP2 experiments (Part F)
6. Smoke test: `python -m roadwork_classifier.train.run train --experiment dinov3_minimal`

### Phase 2: DINOv3 Training (~27 GPU hrs)
1. Run LR grid: `dinov3h_apex_lr_5e5`, `_lr_1e4`, `_lr_2e4` (~3 hrs each)
2. Optionally run RSLoRA ablation: `dinov3h_apex_rslora_a64` (~3 hrs)
3. Pick best LR → update `dinov3h_apex`
4. Run full `dinov3h_apex` (Stage 1: 80 epochs + Stage 2: 20 epochs, ~18 hrs)
5. Apply uniform soup to top-8 checkpoints

### Phase 3: C-RADIOv4 Training (~27 GPU hrs)
1. Run LR grid: `cradiov4h_apex_lr_2e5/5e5/1e4/2e4` + poly + dora + r32 variants (~3 hrs each)
2. Pick best LR + loss + adapter → update `cradiov4h_apex`
3. Run full `cradiov4h_apex` (~16 hrs)
4. Apply uniform soup

### Phase 4: SigLIP2 Training (~18 GPU hrs)
1. Run LR grid: `siglip2_apex_lr_3e5/5e5/1e4` (~2 hrs each)
2. Pick best LR → run full `siglip2_apex` (~12 hrs)
3. Apply uniform soup

### Phase 5: MonoSoup Trial (~30 min, no GPU training)
1. Apply MonoSoup to best DINOv3 checkpoint
2. Apply MonoSoup to best C-RADIOv4 checkpoint
3. Apply MonoSoup to best SigLIP2 checkpoint
4. Compare: raw best vs MonoSoup vs uniform soup vs greedy soup
5. Pick winner by val_model MCC

### Phase 6: Per-Backbone Calibration + Ensemble (~1 hr)
1. Temperature-scale each backbone on `val_calib`
2. 2-model ensemble (DINOv3 + C-RADIOv4) with calibrated logits
3. 3-model ensemble (DINOv3 + C-RADIOv4 + SigLIP2) with calibrated logits
4. Optimize ensemble weights on `val_calib` split (Nelder-Mead)
5. Apply enhanced calibration (Venn-ABERS + Beta + Platt + ATS-CP)
6. Report final MCC/Accuracy/AUROC on held-out `test` split

### Phase 7: Hard-Example Mining + Label Audit (1-2 days)
**This is where 98% → 99% lives.**

1. Collect persistent FP/FN from val across all models
2. Cluster by visual pattern:
   - "clean road with poles/signs" misclassified as roadwork
   - "subtle roadwork" (no cones, just paint markings) missed
   - Edge cases: construction equipment parked but no active work
3. Check label quality — relabel if wrong
4. Create hard-example bucket
5. Oversample or targeted-augment hard bucket in next training round
6. Re-train best config with cleaned/augmented data
7. Re-evaluate: did the hard-tail error rate drop?

### Phase 8: Multi-Resolution Inference + TTA (production only)
C-RADIOv4 is explicitly built for resolution robustness (128-2048px).

1. Evaluate best C-RADIOv4 checkpoint at:
   - 512x512 (canonical)
   - Aspect-preserved (e.g., 512x896 for 16:9)
   - 768x768 (higher res)
2. Horizontal flip TTA
3. Two-resolution logit averaging for best backbone
4. ViTDet window mode for faster high-res inference (C-RADIOv4 supports `vitdet_window_size`)
5. Keep only if accuracy is unchanged or improved

### Phase 9: Optional — Metadata Late Fusion
After vision-only models are stable, add lightweight metadata fusion:
- Camera domain, road type, description presence
- Calibration-aware late fusion with visual logits
- Small MLP or logistic regression on [visual_logits, metadata_features]
- Helps especially on ambiguous minority samples near decision boundary

### Phase 10: Optional — ZOD Negative Mining (45GB download)
If still below 98% after ensemble, the remaining gap may be edge-case negatives.
```bash
python -m roadwork_classifier.tools.prepare_dataset zod \
    --max-negatives 3000 --output clean_dataset_zod
```

### Phase 11: Optional — 3-Seed Soup for Extra Stability
```python
for seed in [42, 123, 777]:
    EXPERIMENTS[f"dinov3h_apex_seed{seed}"] = replace(
        EXPERIMENTS["dinov3h_apex"],
        run_name=f"dinov3h_apex_seed{seed}",
        seed=seed,
    )
```

---

## EXPECTED PERFORMANCE TRAJECTORY

| Stage | Model | Expected MCC | Expected Accuracy |
|---|---|---|---|
| Current best | dinov3h_max (224px) | 0.822 | 94.25% |
| After Phase 2 | dinov3h_apex (518px, LoRA r64, RSLoRA fix) | 0.87-0.90 | 96-97% |
| After Phase 3 | cradiov4h_apex (dual head, 512px) | 0.84-0.88 | 95-97% |
| After Phase 4 | siglip2_apex (384px, DoRA r4) | 0.78-0.84 | 92-95% (ensemble diversity) |
| After Phase 5 | + MonoSoup on each | +0.005-0.01 | marginal individual gain |
| After Phase 6 | 2-model calibrated ensemble | 0.91-0.94 | 97-98.5% |
| After Phase 6 | 3-model calibrated ensemble | 0.93-0.96 | 98-99% |
| After Phase 7 | + hard-example mining | **0.94-0.97** | **98-99%** |
| After Phase 8 | + multi-res TTA | **0.95-0.97** | **98.5-99%** |

---

## TOTAL GPU TIME ESTIMATE

| Phase | Hours |
|---|---|
| DINOv3 LR grid + RSLoRA ablation | 12 |
| DINOv3 full apex | 18 |
| C-RADIOv4 LR grid (7 variants) | 21 |
| C-RADIOv4 full apex | 16 |
| SigLIP2 LR grid | 6 |
| SigLIP2 full apex | 12 |
| MonoSoup + ensemble + calibration | 2 |
| Hard-example re-train (Phase 7) | 18 |
| **Total** | **~105 GPU hrs** |

On A100 80GB: ~4-5 days sequential, ~2-3 days with parallel grid runs.
On RTX 4090 24GB: Use `dinov3h_apex_384` fallback, ~6-8 days.

---

## FILES TO MODIFY

| File | Changes |
|---|---|
| `config/base.py` | Add 5 new fields: use_dual_head, use_siglip2_head, aspect_preserve, image_width, lr_head_multiplier |
| `model/cradiov4.py` | Adaptor head loading (HF + torch.hub branches), 3-stage classifier, get_nearest_supported_resolution(), aspect-preserve in build_cradiov4() |
| `model/dinov3.py` | Optional 3-stage classifier for cls_mean (after baseline validated) |
| `config/experiments.py` | Fix cradiov4h_apex (rslora, pissa) + fix dinov3h_apex (rslora) + add 8 new grid variants + SigLIP2 experiments |
| `train/trainer_factory.py` | Head LR separation for non-LLRD Stage 1 |
| `model/soup.py` | Add MonoSoup implementation |
| `infer/ensemble.py` | Per-backbone temperature scaling before logit averaging |

---

## THINGS THAT NEED VERIFICATION BEFORE CODING (Phase 0 checklist)

1. **C-RADIOv4 adaptor API**: Load with `AutoConfig.adaptor_names=["siglip2-g","dino_v3"]` + `AutoModel.from_pretrained()`. Check if `.adaptors` dict is populated. If not, try `torch.hub.load('NVlabs/RADIO', 'radio_model', version='c-radio_v4-h', adaptor_names=['siglip2-g'])`.
2. **Adaptor key names**: LIKELY `"siglip2-g"` and `"dino_v3"` (confirmed from NVlabs README). Still verify at runtime: `print(list(model.adaptors.keys()))`.
3. **Adaptor output dims**: Run dummy forward, print `.summary.shape` for each adaptor. Don't assume — may differ from estimates.
4. **Adaptor access path**: Is it `model.adaptors[key]` or `model.model.adaptors[key]`? Depends on wrapping.
5. **Dataset image dimensions**: Are they 16:9 dashcam or already cropped/square?
6. **SigLIP2 LoRA targets**: Does `"auto"` resolve correctly for SiglipVisionModel?
7. **Block count**: `len(model.model.blocks)` — expect 32 for ViT-H.
8. **Supported resolution**: `model.get_nearest_supported_resolution(512, 512)`.

---

## WHAT'S DIFFERENT FROM WHAT THE OTHER AGENTS SAID

| Agent Claim | My Verdict |
|---|---|
| "RSLoRA gives 8x smaller contribution at r=16" (improvement11.md) | **WRONG** — VERIFIED from PEFT source: RSLoRA = `alpha/sqrt(r)` = 8.0 (4x LARGER than standard 2.0). But improvement12.md is correct that this OVER-AMPLIFIES at r=16 → disable RSLoRA. |
| "EVA will crash on C-RADIOv4" (improvement9.md) | **PARTIALLY WRONG** — EVA won't crash (shapes work), but activation SVD is semantically misaligned for fused QKV. PiSSA is the preferred default. |
| "Use torch.hub.load for C-RADIOv4" (improvement10/11) | **FALLBACK** — Try HF with `AutoConfig.adaptor_names` first. Switch to torch.hub if HF doesn't expose adaptors in Phase 0 verification. |
| "Adaptor keys are 'siglip2-g'" (improvement12.md) | **CONFIRMED** — NVlabs README explicitly lists `"siglip2-g"`, `"dino_v3"`, `"sam3"` for C-RADIOv4. |
| "Head bottleneck fix gives +0.5-1%" (original plan) | **OVERSTATED** — For binary classification, head matters less. Realistic: +0.1-0.3%. |
| "Dual-head dim = 2432" (original plan) | **UNVERIFIED** — DINOv3 adaptor may output 1536 from DINOv3-7B teacher. Auto-detect, never hardcode. |
| "Aspect-preserve VRAM is 3x (O(N^2))" (improvement12.md) | **WRONG** — With FlashAttention/SDPA, attention is O(N) memory. Real increase ~75% for activations. |
| "r=64 definitely best" (from arXiv 2603.17782) | **STRONG CANDIDATE** — Paper supports it for one DINOv3 setup. Keep as primary for DINOv3, but not a universal law. r=32 backup. |
| "Per-backbone calibration is 2026 standard" | **STRONG RECOMMENDATION** — Supported by GETS (ICLR 2025) but that's GNNs. The logic is sound for any multi-backbone ensemble. |
| "MonoSoup replaces soup" | **NO** — MonoSoup is an ADDITION to classical soup, not a replacement. Do both, compare. |
| "The missing 1-3% is a backbone problem" | **WRONG** — It's a pipeline rigor problem. Verify paths, fix scaling, calibrate, mine hard examples. |
