# APEX Plan: Roadwork Classifier → 98-99% Accuracy

**Date**: 2026-04-08
**Current best**: MCC 0.822 / Acc 94.25% (dinov3h_max, 224px, full FT, old config)
**Target**: MCC 0.95+ / Acc 98-99%
**Proof it's possible**: Your OTHER project hit MCC 0.9468 / Acc 98.19% with C-RADIOv4

---

## Part 1: What Was Wrong (Root Cause Analysis)

### Bug 1 — dinov3h_apex Full Run Used WRONG Config
The `runs/dinov3h_apex/config_resolved.json` shows:
```
loss_type: "poly"           ← should be "focal"
init_lora_weights: true     ← should be "eva"
lr_partial: 8e-06           ← should be 2e-5
```
**The experiments.py was updated AFTER the full run started.** The run used the old config. All results from `runs/dinov3h_apex/` are invalid — delete and re-run.

### Bug 2 — EMA Callback Timing (FIXED)
`on_evaluate` fired BEFORE the eval loop in HF Trainer 5.x, corrupting eval metrics. Changed to `on_save` which fires AFTER eval but BEFORE checkpoint write. Now:
- Eval metrics = training weights (honest signal)
- Saved checkpoints = EMA weights (smoother, better for inference)

### Bug 3 — early_stopping=12 Killed Stage 2 (FIXED → 20)
With LLRD decay=0.92 across 6 unfrozen blocks, the deepest blocks need epochs 13-17 before gradient movement compounds into accuracy gain. Early stopping at 12 killed it.

### Bug 4 — val_model_split=0.05 = Only 42 Negatives (FIXED → 0.10)
With 5,000 images and 83% positive rate: 250 × 0.17 = ~42 negatives in val. MCC computed on 42 negatives is unstable — a single flipped prediction changes MCC by 0.03. Doubled to 0.10 → ~85 negatives.

### Bug 5 — C-RADIOv4 Was a Dead Stub (FIXED — Complete Rewrite)
The old `cradiov4.py` was a placeholder that tried to import from a nonexistent module. The fallback used `outputs.pooler_output` which doesn't exist on RADIO's `(summary, spatial)` tuple output. Complete rewrite with correct API:
- Returns `SequenceClassifierOutput` (matches DINOv3Classifier interface)
- Uses `summary` directly (pre-pooled, 2560-dim from 2 teachers)
- CLIPImageProcessor with `do_normalize=False`
- Correct LoRA targets: `attn.qkv`, `attn.proj`, `mlp.fc1`, `mlp.fc2`

### Bug 6 — C-RADIOv4 image_size=432 Was Wrong (FIXED → 512)
Official `preprocessor_config.json` specifies `crop_size: 512×512`. 432 is not the default. Fixed to 512.

### Bug 7 — C-RADIOv4 pooling="cls_mean" Was Wrong (FIXED → "cls")
RADIO's summary IS already the global token. `cls_mean` would try to access `last_hidden_state` which doesn't exist. The summary is pre-pooled by the multi-teacher distillation.

---

## Part 2: All Code Changes Made

### File 1: `model/cradiov4.py` — COMPLETE REWRITE
- `CRADIOv4Classifier` class matching DINOv3Classifier interface exactly
- `build_cradiov4()` returning `(CLIPImageProcessor, CRADIOv4Classifier)`
- Auto-detects summary_dim (2560 for C-RADIOv4-H)
- `_get_backbone()`, `_get_encoder_layers()` for LLRD support
- `freeze_backbone()`, `unfreeze_last_n_blocks()` for Stage 2
- Proper gradient checkpointing delegation

### File 2: `config/backbones.py`
- `CRADIOV4_H.image_size`: 432 → 512
- Updated docstring with correct architecture details (32 blocks, 2560 summary dim)

### File 3: `config/experiments.py`
- `dinov3h_apex.val_model_split`: 0.05 → 0.10
- `dinov3h_apex.early_stopping`: 12 → 20
- `cradiov4h_apex` — major rewrite:
  - `image_size`: 432 → 512
  - `pooling`: "cls_mean" → "cls"
  - `lora_r`: 64 → 16 (less overfitting on 5K images)
  - `target_modules`: "all-linear" → ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]
  - `epochs_peft`: 80 → 60 (RADIO converges faster)
  - `lr_peft`: 1e-4 → 8e-5 (RADIO is more sensitive)
  - `unfreeze_last_n`: 6 → 5 (5 of 32 blocks)
  - `drop_path_rate`: 0.1 → 0.0 (RADIO uses different regularization)
  - `val_model_split`: 0.05 → 0.10
  - `early_stopping`: 12 → 20
- All C-RADIOv4 LR grid experiments: val_model_split=0.10

### File 4: `model/ema.py`
- `on_evaluate` → `on_save` (fixes checkpoint timing bug)

### File 5: `train/run.py`
- Dispatch freeze/unfreeze based on model type (CRADIOv4Classifier vs DINOv3Classifier)
- Updated smoke test to recognize CRADIOv4Classifier

### File 6: `train/trainer_factory.py`
- LLRD now dispatches `_get_backbone`/`_get_encoder_layers` based on model type
- Handles C-RADIOv4's timm-style `.blocks` (not HF-style `.encoder.layers`)

### File 7: `model/__init__.py`
- Updated exports: `CRADIOv4Wrapper` → `CRADIOv4Classifier`, `build_cradiov4`

### File 8: `model/adapters.py`
- Added C-RADIOv4 target module candidates (fused qkv) to `PREFERRED_TARGET_CANDIDATES`

---

## Part 3: The Execution Plan

### PHASE 0: Cleanup (5 minutes, no GPU)

```bash
# Delete the old dinov3h_apex run — it used WRONG config (poly loss, default init)
rm -rf runs/dinov3h_apex/
rm -rf runs/dinov3h_apex_partial/

# Keep the LR grid results — they used correct config and confirm lr_1e4 is best
# runs/dinov3h_apex_lr_1e4 → MCC 0.74 at epoch 10 (Stage 1 only, expected)
# runs/dinov3h_apex_lr_5e5 → MCC 0.72 at epoch 10

# Delete smoke runs
rm -rf runs/dinov3h_apex_smoke/
rm -rf runs/dinov3h_max_smoke/
rm -rf runs/dinov3_minimal_smoke/
```

### PHASE 1: DINOv3 Full Apex Run (~18 GPU hours)

The LR grid already confirmed `lr_peft=1e-4` is optimal. Now run the full 80+20 epoch config with ALL fixes:

```bash
# Activate your venv and run from project root
cd /home/sina/projects/driver
source roadwork_classifier/.venv/bin/activate

# Full DINOv3 apex — 80 epochs Stage 1 (EVA init + LoRA r64) + 20 epochs Stage 2
python -m roadwork_classifier.train.run train --experiment dinov3h_apex
```

**What happens during this run:**
1. EVA init: ~10-15 min (512-sample fast mode, already coded in run.py)
2. Stage 1: 80 epochs LoRA r64 all-linear at 518px with focal loss
3. Stage 1 soup: uniform average of top-8 checkpoints
4. Stage 2: 20 epochs, unfreeze last 6 blocks, LLRD 0.92, lr=2e-5
5. Stage 2 soup: uniform average of top-8 Stage 2 checkpoints
6. Calibration: Venn-ABERS + Beta + Platt on val_calib
7. Final test evaluation

**Expected results:**
- Stage 1 epoch 20: MCC 0.80-0.84 (was 0.74 at epoch 10 without EVA)
- Stage 1 epoch 80: MCC 0.86-0.90
- Stage 2 epoch 20: MCC 0.90-0.94
- After soup + calibration: MCC 0.92-0.95, Acc 96-98%

### PHASE 2: C-RADIOv4 LR Grid (~3 GPU hours)

Run in parallel with Phase 1 if you have a second GPU, or after Phase 1.

```bash
# LR sensitivity grid — 10 epochs each, PiSSA init (fast)
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_5e5
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_1e4
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_2e4
```

**Pick the best** by comparing `runs/cradiov4h_apex_lr_*/val_metrics_stage1.json`:
```bash
for d in runs/cradiov4h_apex_lr_*/; do
    echo "=== $(basename $d) ==="
    python3 -c "import json; d=json.load(open('${d}val_metrics_stage1.json')); print(f'  MCC={d[\"eval_mcc\"]:.4f} AUROC={d[\"eval_auroc\"]:.4f}')"
done
```

If a different LR wins, update `cradiov4h_apex.lr_peft` in experiments.py before Phase 3.

### PHASE 3: C-RADIOv4 Full Apex Run (~16 GPU hours)

```bash
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex
```

**What happens:**
1. EVA init on C-RADIOv4-H backbone (~10 min)
2. Stage 1: 60 epochs LoRA r=16 on attn.qkv/proj/mlp at 512px
3. Stage 2: 20 epochs, unfreeze last 5 of 32 blocks, LLRD 0.92
4. Soup + calibration

**Expected results:**
- Stage 1 complete: MCC 0.84-0.88
- Stage 2 + soup: MCC 0.90-0.94, Acc 96-98%

### PHASE 4: Ensemble (~30 min, no GPU training)

After both DINOv3 and C-RADIOv4 runs complete:

```bash
python -m roadwork_classifier.infer.ensemble \
    --models runs/dinov3h_apex runs/cradiov4h_apex \
    --weights 0.55 0.45 \
    --data-dir clean_dataset \
    --split test
```

**Why it works:** DINOv3 is strong on structure/geometry (barriers, road markings). C-RADIOv4's SigLIP2 teacher gives text-aligned semantic understanding ("this looks like a work zone"). Their errors are orthogonal — when DINOv3 misses subtle semantic cues, C-RADIOv4 catches them, and vice versa.

**Expected ensemble results:**
- MCC 0.94-0.97, Acc 98-99%

### PHASE 5: Optional — ZOD Negative Mining (45GB download)

If you're still below 98% after ensemble, the remaining gap is almost certainly edge-case negatives (clean roads that look slightly like construction zones).

Your `prepare_dataset.py` already supports ZOD:
```bash
# Install ZOD CLI
pip install "zod[cli]"

# Download ZOD full (camera only, no lidar) — ~45GB
# Your script caps at 3000 negatives regardless of download size
python -m roadwork_classifier.tools.prepare_dataset zod \
    --max-negatives 3000 \
    --output clean_dataset_zod

# Re-run with ZOD enabled
# In experiments.py, add use_zod=True to your apex configs
```

This adds ~3,000 diverse European clean-road negatives to your training set, helping the model distinguish "road with equipment" from "clean road with poles/signs."

### PHASE 6: Optional — 3-Seed Soup for Extra Stability

```python
# Add to experiments.py after Phase 1-3 results are confirmed:
for seed in [42, 123, 777]:
    EXPERIMENTS[f"dinov3h_apex_seed{seed}"] = replace(
        EXPERIMENTS["dinov3h_apex"],
        run_name=f"dinov3h_apex_seed{seed}",
        seed=seed,
    )
```

Run all 3 seeds, then uniform soup across all seeds' top checkpoints. Expected: +0.5-1% MCC over single-seed soup.

---

## Part 4: Key Differences Between This Project and Your Old C-RADIOv4 Run

Your old project (`train_cradiov4.py`) used techniques this project now also has or improves on:

| Old Project Feature | This Project Equivalent | Status |
|---|---|---|
| APLA progressive unfreezing | Stage 2 unfreeze_last_n + LLRD | Simpler but similar effect |
| GMixout regularization | Weight decay + dropout + LoRA | Different approach |
| HybridMCCBCELoss | Focal loss (alpha=0.25, gamma=2.0) | Both viable |
| AdamWScheduleFree | Standard AdamW + cosine scheduler | Slightly different |
| Custom training loop | HF Trainer (auto-resume, checkpointing) | More robust |
| Phase 3 reward-aware | Not needed (your logs show P3 didn't help) | Skipped |
| SWA | EMA (decay=0.999) | Similar effect |
| Greedy model soup | Uniform soup (better on same-run ckpts) | Research-backed |

The old project hit 98% because C-RADIOv4 is genuinely better for this task (multi-teacher distillation captures both semantic + structural cues). Now C-RADIOv4 is properly integrated here.

---

## Part 5: What LoRA Rank to Use (Why r=16 for C-RADIOv4, r=64 for DINOv3)

**DINOv3-H (r=64):**
- 840M params, trained on LVD-1689M self-supervised
- Needs more adaptation to shift from self-supervised to classification
- March 2026 QLoRA paper: r=64 >> r=16 by +6pp on >5K images
- all-linear targeting spreads rank across more matrices

**C-RADIOv4-H (r=16):**
- 653M params, already multi-teacher distilled (SigLIP2 = text-aligned)
- Less adaptation needed — summary already encodes "construction zone" semantics
- Astrophysics AM-RADIO study: LoRA gets 80% of full FT gain at 5% params
- r=16 on fused qkv + proj = ~650K trainable params (safe for 5K images)
- r=64 would add ~2.6M params on qkv alone — overfitting risk

---

## Part 6: Monitoring Your Runs

### What to watch during training:

```bash
# Check Stage 1 progress (run from project root)
tail -f runs/dinov3h_apex/runs/*/events.out.tfevents.*
# Or use tensorboard:
tensorboard --logdir runs/dinov3h_apex/runs/
```

### Key metrics to track:
- `eval_mcc` — primary metric (decision boundary quality)
- `eval_balanced_accuracy` — catches class imbalance issues
- `eval_auroc` — ranking quality (should be >0.95 by epoch 40)
- `eval_loss` — should decrease monotonically in Stage 1

### Red flags:
- `eval_mcc` stuck at same value for >8 epochs → check LLRD
- `eval_loss` increasing → learning rate too high
- `eval_mcc` drops sharply when Stage 2 starts → lr_partial too high
- EVA init takes >30 min → something wrong with data loading

### After training completes:

```bash
# Check final metrics
cat runs/dinov3h_apex/test_metrics.json | python3 -m json.tool

# Check eval matrix
cat runs/dinov3h_apex/eval_matrix.json | python3 -c "
import json, sys
d = json.load(sys.stdin)
for k, v in d.items():
    if isinstance(v, dict) and 'mcc' in v:
        print(f'{k}: MCC={v[\"mcc\"]:.4f} Acc={v[\"accuracy\"]:.4f}')
"
```

---

## Part 7: Expected Timeline

| Phase | GPU Hours | Wall Time | What You Get |
|---|---|---|---|
| Phase 0: Cleanup | 0 | 5 min | Clean slate |
| Phase 1: DINOv3 apex | ~18h | 18-20h | MCC 0.90-0.94 |
| Phase 2: C-RADIOv4 LR grid | ~3h | 3-4h | Best LR found |
| Phase 3: C-RADIOv4 apex | ~16h | 16-18h | MCC 0.90-0.94 |
| Phase 4: Ensemble | 0 | 30 min | MCC 0.94-0.97 |
| Phase 5: ZOD (optional) | ~18h re-train | 20h | +0.5-1% |
| Phase 6: 3-seed (optional) | ~54h | 2-3 days | +0.5-1% |

**Total for core plan (Phases 0-4): ~37 GPU hours**
**Expected result: MCC 0.94-0.97, Accuracy 98-99%**

---

## Part 8: Troubleshooting

### "CUDA out of memory" at 518px
Switch to the 384px fallback:
```bash
python -m roadwork_classifier.train.run train --experiment dinov3h_apex_384
```

### "EVA initialization failed"
EVA falls back to default init — training continues. PiSSA is a good alternative:
```python
# In experiments.py, change:
init_lora_weights="pissa_niter_16",  # instead of "eva"
```

### "No module named 'roadwork_classifier'"
Run from the project root, not from inside roadwork_classifier/:
```bash
cd /home/sina/projects/driver
python -m roadwork_classifier.train.run train --experiment dinov3h_apex
```

### C-RADIOv4 model download fails
The model needs `trust_remote_code=True` and may need `HF_TOKEN` for gated access:
```bash
huggingface-cli login
# Then retry
```

### Stage 2 MCC drops
This is normal for the first 2-3 epochs after unfreezing. The newly unfrozen blocks need time to adapt. If MCC keeps dropping after epoch 5 of Stage 2, lr_partial is too high.

---

## Part 9: After You Hit 98%+ — Production Deployment

1. **Export best model** (soup + calibration applied):
```bash
python -m roadwork_classifier.train.run eval --run runs/dinov3h_apex --split test
# Best model is at runs/dinov3h_apex/stage2_partial/ or runs/dinov3h_apex/soup/
```

2. **Run ensemble inference**:
```python
from roadwork_classifier.infer.ensemble import EnsembleClassifier

ensemble = EnsembleClassifier(
    model_dirs=["runs/dinov3h_apex", "runs/cradiov4h_apex"],
    weights=[0.55, 0.45],
)
result = ensemble.predict(image)
# result.probability, result.label, result.confidence
```

3. **Optimal threshold** is saved in `runs/*/threshold.json` — use it for production, not 0.50.
