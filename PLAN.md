# Roadwork Classifier: Path to 97-99% NATIX Accuracy

## Current State (dinov3h_max, checkpoint-3520, epoch 20)

| Metric | Value | Notes |
|--------|-------|-------|
| MCC | 0.8218 | Best checkpoint, threshold-swept |
| Accuracy | 94.25% | On val_model (5% split) |
| AUROC | 0.9703 | Backbone discriminates near-perfectly |
| NATIX MCC | 0.7901 | At fixed 0.50 threshold |
| Config | 224px, full FT, ASL, no soup/mixing/heavy-aug | All features disabled |

**Key insight**: AUROC 0.97 means the backbone already *knows* the answer. The problem is architecture + calibration gaps hiding latent accuracy.

---

## What Every Previous Analysis Got Wrong

| Claim | Why It's Wrong | Correct Answer |
|-------|---------------|----------------|
| `load_in_4bit=True` (QLoRA) | Field does NOT exist in TrainConfig | Use regular LoRA (still cheap with PEFT) |
| "Fix threshold to optimize NATIX" | `compute_metrics` already optimizes MCC (line 57 of metrics.py) | No fix needed |
| DoRA r16 | 2x slower than LoRA at r64 for same accuracy (arxiv 2603.17782) | LoRA r64 all-linear |
| `adapter_method="concat"` for metadata | adapter_method is for PEFT only, not metadata fusion | Metadata fusion not implemented |
| Greedy soup | Uniform > greedy on same-run checkpoints (arxiv 2603.02181) | `soup_strategy="uniform"` |
| `label_smoothing=0.03` + CutMix | Triple regularization kills capacity (NOBLE paper 2603.06492) | `label_smoothing=0.01` with CutMix |
| `ema_decay=0.9995` at batch 32 | Too-slow EMA (NeurIPS 2023 scaling formula) | `ema_decay=0.999` |
| `epochs_partial=20, lr=3e-5` | Overfits on 313 val images in ~5 epochs | `epochs_partial=12, lr=8e-6` |

---

## The 4-Step Plan

### Step 0: Free Gains (No GPU, Today)

**Check if existing checkpoints have weights:**
```bash
ls -la runs/dinov3h_max/checkpoint-3520/
# Look for model.safetensors or pytorch_model.bin
```

If weights exist, run uniform soup on checkpoints 3520 + 4224 + 4400 + 4576 + 4752:
```python
from roadwork_classifier.model.soup import uniform_soup_full, load_full_checkpoint
# Average all 5 checkpoints and evaluate
```

**Expected gain: +0.5-1% MCC if checkpoints exist.**

---

### Step 1: `dinov3h_apex` (Primary Run)

**The research-optimal configuration based on March 2026 papers.**

```bash
python -m roadwork_classifier.train.run --experiment dinov3h_apex
```

| Setting | Value | Evidence |
|---------|-------|----------|
| Backbone | DINOv3 ViT-H/16+ (840M) | Same as before |
| PEFT | LoRA r=64, all-linear, RSLoRA | arxiv 2603.17782: +6pp over r8 |
| Resolution | 518px (native) | 5.4x more tokens than 224px |
| Loss | ASL gamma_neg=2.0, label_smoothing=0.01 | NOBLE paper correction |
| Augmentation | CutMix + heavy aug | MediAug 2025: +2% |
| EMA | decay=0.999 | Scaled to effective batch 32 |
| Soup | Uniform, save_top_k=8 | arxiv 2603.02181 |
| Calibration | Enhanced (Venn-ABERS ensemble) | |
| Stage 1 | 80 epochs LoRA, lr=1e-4 | |
| Stage 2 | 12 epochs full FT, lr=8e-6 | Conservative to avoid overfit |
| Test split | 10% held out | For honest reporting |

**GPU requirement**: ~24-32GB VRAM (A100/A6000). If OOM, use `dinov3h_apex_448` (384px fallback).

**Expected: MCC ~0.88-0.92, NATIX accuracy ~96-97%**

---

### Step 2: `cradiov4h_apex` (Complementary Backbone)

```bash
python -m roadwork_classifier.train.run --experiment cradiov4h_apex
```

C-RADIOv4-H = SigLIP2 + DINOv3 + SAM3 distilled into one ViT (NVIDIA, Jan 2026).
Complementary to DINOv3: language-aligned features + dense prediction.
Same LoRA r64 all-linear strategy, 432px native resolution.

**GPU requirement**: ~24-32GB VRAM.

**Expected: MCC ~0.87-0.91, NATIX accuracy ~96-97%**

---

### Step 3: Ensemble (Free After Both Runs)

```python
from roadwork_classifier.infer.ensemble import EnsembleClassifier

ensemble = EnsembleClassifier([
    "runs/dinov3h_apex",
    "runs/cradiov4h_apex",
])

# Predict
result = ensemble.predict("image.jpg", use_tta="auto")

# Evaluate on test set
metrics = ensemble.evaluate(test_images, test_labels)
```

Or via CLI:
```bash
python -m roadwork_classifier.infer.ensemble \
    --run-dirs runs/dinov3h_apex runs/cradiov4h_apex \
    --images test_images/*.jpg \
    --tta auto
```

Two complementary backbones with orthogonal errors → ensemble reduces both FP and FN.

**Expected: MCC ~0.93-0.95, NATIX accuracy ~98-99%**

---

## Realistic Milestones

| Stage | What | NATIX Accuracy | MCC | GPU Cost |
|-------|------|---------------|-----|----------|
| Current | dinov3h_max (224px, full FT) | ~94% | 0.822 | Done |
| Step 0 | Soup existing checkpoints | ~94.5-95% | ~0.835 | Free |
| Step 1 | dinov3h_apex (518px, LoRA r64) | ~96-97% | ~0.88-0.92 | 1 run |
| Step 2 | cradiov4h_apex (432px, LoRA r64) | ~96-97% | ~0.87-0.91 | 1 run |
| Step 3 | Ensemble (DINOv3 + C-RADIOv4) | **~98-99%** | **~0.93-0.95** | Free |

---

## VRAM Fallback Options

If 518px doesn't fit on your GPU:

| Experiment | Resolution | VRAM Needed | Expected MCC |
|------------|-----------|-------------|-------------|
| `dinov3h_apex` | 518px | ~32GB | 0.88-0.92 |
| `dinov3h_apex_448` | 384px | ~20GB | 0.86-0.90 |
| `dinov3h_max_518` | 518px (full FT) | ~48GB | 0.87-0.91 |

---

## Key Config Differences: Old vs New

```
                        dinov3h_max (old)     dinov3h_apex (new)
──────────────────────────────────────────────────────────────────
Resolution              224px                 518px
Adapter                 none (full FT)        LoRA r=64 all-linear
Target modules          n/a                   all-linear
RSLoRA                  n/a                   True
CutMix                  none                  cutmix
Heavy aug               False                 True
Label smoothing         0.03                  0.01
EMA decay               0.9995                0.999
Soup                    none                  uniform (k=8)
Stage 2                 none                  12 epochs, lr=8e-6
Test split              0.0                   0.10
Epochs                  40                    80+12=93
Effective batch         32                    32
```

---

## Files Changed

1. `roadwork_classifier/config/experiments.py` — Added `dinov3h_apex`, `cradiov4h_apex`, `dinov3h_apex_448`
2. `roadwork_classifier/model/soup.py` — Added `uniform_soup_full`, `greedy_soup_full`, `load_full_checkpoint` for non-PEFT runs
3. `roadwork_classifier/infer/ensemble.py` — NEW: `EnsembleClassifier` for multi-backbone ensemble
4. `roadwork_classifier/infer/__init__.py` — Exported `EnsembleClassifier`
