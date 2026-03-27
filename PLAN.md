# Roadwork Classifier: Complete Execution Guide

## Current State

| Metric | dinov3h_max (best) | What It Means |
|--------|-------------------|---------------|
| MCC | 0.8218 | Threshold-swept, honest measure |
| Accuracy | 94.25% | On val_model (5% split, no test holdout) |
| AUROC | 0.9703 | Backbone separates classes near-perfectly |
| NATIX Acc (0.50) | 93.61% | At fixed 0.50 threshold |
| NATIX MCC | 0.7901 | Sub-optimal due to fixed threshold |
| Config | 224px, full FT, no soup/mixing/heavy-aug | Every upgrade disabled |

**Bottom line**: AUROC 0.97 = the backbone *knows* the answer. Architecture gaps hide the accuracy.

---

## What Changed (Latest Fixes)

### Files Modified

| File | What Changed |
|------|-------------|
| `config/experiments.py` | Added `dinov3h_apex`, `cradiov4h_apex`, `dinov3h_apex_384`, `dinov3h_apex_448`. Fixed early_stopping=12. Fixed naming bug. |
| `train/metrics.py` | Added `natix_accuracy_opt`, `natix_mcc_opt`, `natix_reward_opt` at MCC-optimal threshold (not just hardcoded 0.50) |
| `model/soup.py` | Added `uniform_soup_full()`, `greedy_soup_full()`, `load_full_checkpoint()` for non-PEFT model averaging |
| `infer/ensemble.py` | NEW: `EnsembleClassifier` for multi-backbone weighted probability averaging |
| `infer/__init__.py` | Exported `EnsembleClassifier` |

### Correction Log (What Other Agents Got Wrong)

| Claim | Truth | Source |
|-------|-------|--------|
| `load_in_4bit=True` for QLoRA | Field DOES NOT EXIST in TrainConfig | Verified: `grep load_in_4bit` returns nothing |
| "Fix threshold to optimize NATIX not balanced_acc" | Threshold ALREADY sweeps on MCC (metrics.py:52-60) | Verified: no `balanced_accs` argmax exists |
| `adapter_method="concat"` for metadata fusion | adapter_method only accepts lora/dora/delora/none | Verified: base.py ADAPTER_METHODS set |
| "Model weights exist in checkpoints" | Only rng_state.pth + trainer_state.json | Verified: `ls checkpoint-3520/` |
| DoRA r64 >> LoRA r64 | Same accuracy (83.14% vs 83.16%), DoRA 2x slower | arxiv 2603.17782 |
| Greedy soup is best | Uniform > greedy on same-run checkpoints | arxiv 2603.02181 |

---

## Complete Step-by-Step Execution

### STEP 0: Smoke Test (5 minutes, no GPU needed)

Verify the package imports cleanly on your GPU machine:

```bash
cd /path/to/driver

# Test imports
python3 -c "
from roadwork_classifier.config.experiments import get_experiment
cfg = get_experiment('dinov3h_apex')
print(f'OK: {cfg.run_name}, img={cfg.image_size}, r={cfg.lora_r}, targets={cfg.target_modules}')
print(f'Batch: {cfg.batch_size}x{cfg.grad_accum}={cfg.effective_batch_size()}')
print(f'Epochs: {cfg.epochs_peft}+{cfg.epochs_partial}={cfg.total_epochs()}')
"
```

Expected output:
```
OK: dinov3h_apex, img=518, r=64, targets=all-linear
Batch: 4x8=32
Epochs: 80+12=93
```

### STEP 1: Prepare Dataset (10 minutes)

```bash
# Download and clean the NATIX dataset (fixes 55 known mislabels)
python3 -m roadwork_classifier.tools.prepare_dataset natix

# Verify clean_dataset exists
ls clean_dataset/
# Should show class subdirectories with images
```

If `clean_dataset/` already exists from the previous run, skip this step.

### STEP 2: Run `dinov3h_apex` (Primary Training Run)

```bash
python3 -m roadwork_classifier.train.run --experiment dinov3h_apex
```

**What to expect during training:**

| Epoch Range | Expected MCC | Expected NATIX_opt | What's Happening |
|-------------|-------------|-------------------|-----------------|
| 1-5 | 0.55-0.72 | 85-90% | LoRA warming up, head converging |
| 5-15 | 0.72-0.85 | 90-94% | Main learning phase |
| 15-30 | 0.85-0.90 | 94-96% | Fine-grained discrimination |
| 30-50 | 0.88-0.92 | 95-97% | Plateau zone, soup ingredients accumulating |
| Early stop | ~epoch 40-60 | Best MCC saved | Patience=12 kicks in |

**What to watch in the first 5 epochs:**

1. **Loss should decrease** — if loss is NaN or not decreasing, lr is too high. Try `lr_peft=5e-5`.
2. **MCC should be > 0.50 by epoch 3** — if stuck near 0, something is broken.
3. **`natix_accuracy_opt` should be higher than `natix_accuracy`** — this proves the swept threshold is working.
4. **grad_norm** — if consistently > 3.0, reduce `lr_peft` to `5e-5`.

**After Stage 1 finishes:**
- LoRA adapters merge into backbone weights
- Stage 2 starts: 12 epochs of full FT at lr=8e-6 with LLRD
- Uniform soup averages top 8 checkpoints
- Enhanced calibration fits on val_calib split
- Final model + calibrator + threshold saved to `runs/dinov3h_apex/`

**GPU VRAM guide:**

| Your GPU | VRAM | Which Experiment | Command |
|----------|------|-----------------|---------|
| A100 / A6000 | 48GB+ | `dinov3h_apex` (518px) | As above |
| RTX 4090 | 24GB | `dinov3h_apex_384` (384px) | `--experiment dinov3h_apex_384` |
| RTX 3090 | 24GB | `dinov3h_apex_384` (384px) | `--experiment dinov3h_apex_384` |
| 2x GPUs | Any | Run apex + cradiov4 in parallel | See Step 3 |

**If you get CUDA OOM:**
```bash
# Fallback to 384px (fits 24GB)
python3 -m roadwork_classifier.train.run --experiment dinov3h_apex_384

# Or try 448px (fits ~32GB)
python3 -m roadwork_classifier.train.run --experiment dinov3h_apex_448
```

### STEP 3: Run `cradiov4h_apex` (Complementary Backbone)

Run this AFTER Step 2 finishes (or in parallel on a second GPU):

```bash
python3 -m roadwork_classifier.train.run --experiment cradiov4h_apex
```

C-RADIOv4-H is a different backbone (NVIDIA, Jan 2026):
- Distills SigLIP2 + DINOv3 + SAM3 into one 631M-param ViT
- Language-aligned features (semantic) + dense segmentation features (spatial)
- Its errors on ambiguous images will be DIFFERENT from DINOv3's errors
- That difference is what makes the ensemble powerful

Same LoRA r64 all-linear strategy, 432px native resolution.

### STEP 4: Ensemble (Free, No GPU)

After both runs finish:

```python
from roadwork_classifier.infer.ensemble import EnsembleClassifier

# Load both trained models
ensemble = EnsembleClassifier([
    "runs/dinov3h_apex",       # or runs/dinov3h_apex_384 if you used fallback
    "runs/cradiov4h_apex",
])

# Single image prediction
result = ensemble.predict("some_image.jpg", use_tta="auto")
print(f"Label: {result['label_name']}")
print(f"Prob:  {result['prob_ensemble_calibrated']:.3f}")
print(f"Agreement: {result['agreement']:.0%}")

# Evaluate on test set (if you have labeled test images)
# test_images = ["img1.jpg", "img2.jpg", ...]
# test_labels = [0, 1, ...]
# metrics = ensemble.evaluate(test_images, test_labels)
# print(f"Ensemble MCC:  {metrics['ensemble']['mcc']:.4f}")
# print(f"Ensemble AUROC: {metrics['ensemble']['auroc']:.4f}")
```

CLI version:
```bash
python3 -m roadwork_classifier.infer.ensemble \
    --run-dirs runs/dinov3h_apex runs/cradiov4h_apex \
    --images path/to/test/*.jpg \
    --tta auto
```

---

## Expected Milestones

| Stage | Architecture | NATIX Accuracy | MCC | GPU Cost |
|-------|-------------|---------------|-----|----------|
| Done | dinov3h_max (224px, full FT) | 93.6% | 0.822 | Done |
| Step 2 | dinov3h_apex (518px, LoRA r64) | 95.5-97% | 0.88-0.92 | ~10-14h A6000 |
| Step 3 | cradiov4h_apex (432px, LoRA r64) | 95-96.5% | 0.87-0.91 | ~10-14h A6000 |
| Step 4 | Ensemble (DINOv3 + C-RADIOv4) | **97.5-99%** | **0.93-0.95** | Free |

---

## The 11 Upgrades That Stack (Old vs New)

```
                        dinov3h_max (old)     dinov3h_apex (new)       Why
───────────────────────────────────────────────────────────────────────────────
 1. Resolution          224px                 518px                    5.4x tokens
 2. Adapter             none (full FT)        LoRA r=64 all-linear    +6pp (2603.17782)
 3. Target modules      n/a                   all-linear              +3pp vs attention-only
 4. RSLoRA              n/a                   True                    Stable at r=64
 5. CutMix              none                  cutmix                  +2% (MediAug 2025)
 6. Heavy aug           off                   on                      +1% (domain robust)
 7. Label smoothing     0.03                  0.01                    Avoid triple-reg (NOBLE)
 8. EMA decay           0.9995                0.999                   Scaled to batch=32
 9. Soup                none                  uniform k=8             +0.3-0.8% free
10. Stage 2             none                  12ep lr=8e-6 LLRD       Unlocks backbone
11. Test split          0.0                   0.10                    Honest numbers
```

---

## Dashboard: New Metrics to Watch

After the metrics.py fix, your training logs now show TWO sets of NATIX metrics:

| Metric | What It Shows | Use For |
|--------|--------------|---------|
| `natix_accuracy` | NATIX acc at fixed 0.50 threshold | Baseline reference only |
| `natix_mcc` | NATIX MCC at fixed 0.50 | Baseline reference only |
| `natix_accuracy_opt` | NATIX acc at MCC-swept threshold | **Compare across runs** |
| `natix_mcc_opt` | NATIX MCC at MCC-swept threshold | **Compare across runs** |
| `natix_reward_opt` | NATIX reward at MCC-swept threshold | **What you'd actually submit** |

The `_opt` metrics show your real deployable performance. The old `natix_accuracy` (93.6%) was underestimating because 0.50 is rarely the optimal threshold for imbalanced data.

---

## Available Experiments (Full Registry)

```
EXPERIMENT              IMG   ADAPTER  RANK  TARGETS       SOUP      EMA     ES  EPOCHS   BATCH
─────────────────────────────────────────────────────────────────────────────────────────────────
dinov3h_apex            518   lora      64   all-linear    uniform   0.999   12  80+12     32
cradiov4h_apex          432   lora      64   all-linear    uniform   0.999   12  80+12     36
dinov3h_apex_384        384   lora      64   all-linear    uniform   0.999   12  80+12     32
dinov3h_apex_448        448   lora      64   all-linear    uniform   0.999   12  80+12     36
dinov3h_max             224   none       8   auto          none      0.9995  20  40+0      32
dinov3h_max_dora        224   dora      16   auto          greedy    0.999   20  60+20     32
dinov3h_final           224   dora      16   auto          greedy    0.9995  10  60+20     32
dinov3h_simple_ft       224   none       8   auto          none      0.9995  10  30+0      32
dinov3_minimal          224   lora       8   auto          none      0.9995  10  2+0        4
```

**Use `dinov3h_apex` unless your GPU can't handle 518px, then use `dinov3h_apex_384`.**

---

## Troubleshooting

### CUDA OOM
```bash
# Reduce resolution
python3 -m roadwork_classifier.train.run --experiment dinov3h_apex_384
```

### Loss not decreasing after 3 epochs
The LR may be too high for LoRA r=64 with RSLoRA. Edit experiments.py:
```python
lr_peft=5e-5,  # was 1e-4
```

### MCC stuck below 0.70 after 10 epochs
Check that `clean_dataset/` has the corrected labels (55 mislabels fixed by prepare_dataset).

### Stage 2 MCC drops below Stage 1 best
Stage 2 lr=8e-6 is conservative but can still overfit. If MCC drops, the Stage 1 best checkpoint is already saved — soup will use Stage 1 checkpoints.

### C-RADIOv4-H model not found on HuggingFace
The model ID is `nvidia/C-RADIOv4-H`. If it requires gated access, apply on the HuggingFace page first, then:
```bash
huggingface-cli login
```
