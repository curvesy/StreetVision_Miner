# Complete GPU Training Guide — Roadwork Classifier

Everything you need, from zero to trained models. Nothing skipped.

---

## Prerequisites

- A rented GPU with **48GB+ VRAM** (A100 80GB, H100, A6000 48GB)
  - 24GB (4090/3090) works too — use `dinov3h_apex_384` instead of `dinov3h_apex`
- Ubuntu 22.04 or 24.04 (most rental providers use this)
- CUDA 12.4 or 12.6 pre-installed (check with `nvidia-smi`)
- Python 3.10+ (3.12 or 3.13 recommended)
- Your HuggingFace account token (for downloading the NATIX dataset)
- Git configured with access to `https://github.com/Si-36/drive_new/`

---

## Step 0: Check the GPU

```bash
# First thing after SSH into the machine
nvidia-smi
```

Note two things from the output:
1. **GPU name** — tells you which experiment to run:
   - A100/H100/A6000 (48GB+) → `dinov3h_apex` at 518px
   - 4090/3090 (24GB) → `dinov3h_apex_384` at 384px
2. **CUDA Version** (top right corner) — tells you which PyTorch to install:
   - `CUDA Version: 12.6` → use `cu126`
   - `CUDA Version: 12.4` → use `cu124`
   - `CUDA Version: 12.1` → use `cu121`

Also check Python:
```bash
python3 --version
# Need 3.10+. If not installed:
# sudo apt update && sudo apt install -y python3.12 python3.12-venv python3.12-dev
```

---

## Step 1: Clone the Repo

```bash
cd ~
git clone https://github.com/Si-36/drive_new.git
cd drive_new
```

Verify the code is up to date:
```bash
git log --oneline -5
# Should see the latest commits
```

---

## Step 2: Create Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate

# Upgrade pip first (old pip can't handle modern pyproject.toml)
pip install --upgrade pip setuptools wheel
```

---

## Step 3: Install PyTorch (MUST match your CUDA)

Pick ONE of these based on `nvidia-smi` CUDA version:

```bash
# CUDA 12.6 (most common on new rentals):
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126

# CUDA 12.4:
# pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu124

# CUDA 12.1:
# pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu121
```

Verify CUDA works:
```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB')"
```

Expected output like:
```
CUDA: True, GPU: NVIDIA A100-SXM4-80GB, VRAM: 80.0GB
```

**If CUDA is False** — wrong PyTorch version for your CUDA. Uninstall and reinstall:
```bash
pip uninstall torch torchvision -y
# Then try a different --index-url above
```

---

## Step 4: Install All Dependencies

```bash
# Install the package in editable mode (reads pyproject.toml)
pip install -e roadwork_classifier/

# Then install exact pinned versions for reproducibility
pip install -r roadwork_classifier/requirements.txt
```

This installs all 19 dependencies: transformers, peft, datasets, accelerate, timm, scikit-learn, albumentations, venn-abers, betacal, safetensors, cleanlab, tensorboard, loguru, etc.

Verify everything:
```bash
python -c "
import transformers, peft, datasets, accelerate, timm, sklearn, albumentations
print(f'transformers={transformers.__version__}')
print(f'peft={peft.__version__}')
print(f'datasets={datasets.__version__}')
print(f'accelerate={accelerate.__version__}')
print(f'timm={timm.__version__}')
print(f'sklearn={sklearn.__version__}')
print(f'albumentations={albumentations.__version__}')
print('All imports OK')
"
```

---

## Step 5: HuggingFace Login + Download Dataset

```bash
# Login to HuggingFace (paste your token when prompted)
pip install huggingface-hub
huggingface-cli login

# Download and prepare the NATIX dataset
python -m roadwork_classifier.tools.prepare_dataset natix
```

This downloads from HuggingFace, applies label corrections, and creates the `clean_dataset/` directory.

Verify:
```bash
echo "=== Train ==="
ls clean_dataset/train/positive_cases/ | wc -l
ls clean_dataset/train/negative_cases/ | wc -l
echo "=== Test ==="
ls clean_dataset/test/positive_cases/ | wc -l
ls clean_dataset/test/negative_cases/ | wc -l
```

You should see roughly:
- Train: ~8000 positive + ~2000 negative
- Test: ~800 positive + ~200 negative

---

## Step 6: Verify Everything Loads

```bash
# Test the training import
python -c "from roadwork_classifier.train.run import main; print('Training import OK')"

# Test experiment configs load
python -c "
from roadwork_classifier.config.experiments import get_experiment, list_experiments
print(f'Available experiments: {list_experiments()}')
print()
cfg = get_experiment('dinov3h_apex')
print(f'dinov3h_apex config:')
print(f'  Backbone: {cfg.model_name}')
print(f'  Resolution: {cfg.image_size}px')
print(f'  LoRA: r={cfg.lora_r}, alpha={cfg.lora_alpha}, targets={cfg.target_modules}')
print(f'  Batch: {cfg.batch_size} x {cfg.grad_accum} = {cfg.batch_size * cfg.grad_accum} effective')
print(f'  Loss: {cfg.loss_type}, alpha={cfg.focal_alpha}, gamma={cfg.focal_gamma}')
print(f'  Epochs: {cfg.epochs_peft} PEFT + {cfg.epochs_partial} partial FT')
print(f'  EMA: {cfg.use_ema}, decay={cfg.ema_decay}')
print(f'  Soup: {cfg.soup_strategy}, k={cfg.save_top_k}')
print(f'  Calibration: {cfg.use_calibration}, method={cfg.calibration_method}')
"

# Test CLI entry points
roadwork-train --help
```

---

## Step 7: Smoke Test (~5 minutes)

Run a tiny 2-epoch test to verify the whole pipeline works end-to-end:

```bash
python -m roadwork_classifier.train.run smoke --experiment dinov3_minimal
```

What this tests:
- Dataset loading and transforms
- Model creation (DINOv3-H+ backbone + LoRA)
- Forward/backward pass
- Metrics computation
- Checkpoint saving

Expected: `"Smoke test passed!"` after ~5 minutes.

**If it fails:**
- `CUDA out of memory` → Your GPU is too small. Try closing other processes: `nvidia-smi` to check
- `ModuleNotFoundError` → Dependencies missing. Re-run `pip install -e roadwork_classifier/`
- `FileNotFoundError: clean_dataset` → Step 5 didn't complete. Re-run `prepare_dataset`

---

## Step 8: LR Grid Search (~3 GPU hours total)

The learning rate is the single most important hyperparameter for LoRA. We test 3 values in 10-epoch quick runs:

```bash
# Run all 3 (each ~1 hour on A100)
python -m roadwork_classifier.train.run train --experiment dinov3h_apex_lr_5e5
python -m roadwork_classifier.train.run train --experiment dinov3h_apex_lr_1e4
python -m roadwork_classifier.train.run train --experiment dinov3h_apex_lr_2e4
```

After all 3 finish, compare:
```bash
echo "========================================="
echo "  DINOv3 LR Grid Results (pick best MCC)"
echo "========================================="
for d in runs/dinov3h_apex_lr_*; do
  echo ""
  echo "--- $(basename $d) ---"
  python -c "
import json, sys
try:
    m = json.load(open('$d/val_metrics_stage1.json'))
    print(f'  MCC:      {m.get(\"eval_mcc\", 0):.4f}')
    print(f'  AUROC:    {m.get(\"eval_auroc\", 0):.4f}')
    print(f'  Accuracy: {m.get(\"eval_accuracy\", 0):.4f}')
    print(f'  F1:       {m.get(\"eval_f1\", 0):.4f}')
    print(f'  Threshold:{m.get(\"eval_best_threshold\", 0):.2f}')
except Exception as e:
    print(f'  (not finished: {e})')
" 
done
```

### Decision: Pick the winning LR

Look at the MCC column. The highest MCC wins.

- If `lr_1e4` wins (most likely) → no changes needed, `dinov3h_apex` already uses 1e-4
- If `lr_5e5` wins → edit the config:
  ```bash
  # Open the file
  nano roadwork_classifier/config/experiments.py
  # Find line: lr_peft=1e-4,  (inside dinov3h_apex, around line 98)
  # Change to: lr_peft=5e-5,
  # Save: Ctrl+X, Y, Enter
  ```
- If `lr_2e4` wins → same edit, change to `lr_peft=2e-4,`

### Optional: Rank comparison (adds ~3 more GPU hours)

If you have time, also test if r=16 is better than r=64 for your dataset:
```bash
python -m roadwork_classifier.train.run train --experiment dinov3h_apex_r16_lr_5e5
python -m roadwork_classifier.train.run train --experiment dinov3h_apex_r16_lr_1e4
python -m roadwork_classifier.train.run train --experiment dinov3h_apex_r16_lr_2e4
```

Compare the best r16 result vs the best r64 result. If r16 is better:
```bash
nano roadwork_classifier/config/experiments.py
# Find dinov3h_apex section, change:
#   lora_r=64,      → lora_r=16,
#   lora_alpha=128,  → lora_alpha=32,
```

---

## Step 9: Full DINOv3 APEX Run (~10-18 GPU hours)

This is the main event — 80 epochs LoRA + 20 epochs partial fine-tune:

```bash
# 48GB+ GPU:
python -m roadwork_classifier.train.run train --experiment dinov3h_apex

# 24GB GPU (fallback):
# python -m roadwork_classifier.train.run train --experiment dinov3h_apex_384
```

### What happens automatically (in order):

| Phase | What | Duration |
|-------|------|----------|
| EVA init | Data-driven SVD on 512 samples to initialize LoRA weights | ~10-15 min |
| Stage 1 | 80 epochs LoRA r64 all-linear @ 518px, focal loss, CutMix, EMA | ~8-12 hrs |
| Merge | LoRA adapters merged into backbone weights | ~1 min |
| Stage 2 | 20 epochs partial FT (last 6 blocks unfrozen), LLRD decay=0.92 | ~3-5 hrs |
| Soup | Uniform average of top-8 Stage 2 checkpoints | ~2 min |
| Calibration | Venn-ABERS + Beta + Platt ensemble on val_calib split | ~1 min |
| Test eval | Final metrics on 10% held-out test set | ~2 min |

### What to watch (first 5 epochs):

```bash
# In another terminal, watch training logs:
tail -f runs/dinov3h_apex/training.log 2>/dev/null

# Or watch TensorBoard:
tensorboard --logdir runs/dinov3h_apex --port 6006 --bind_all
# Then open http://your-gpu-ip:6006 in browser
```

Good signs:
- Loss decreasing steadily
- `eval_mcc` > 0.50 by epoch 3
- `eval_mcc` > 0.70 by epoch 10
- `natix_accuracy_opt` > `natix_accuracy` (means threshold sweep is helping)
- `grad_norm` < 3.0 (if consistently > 3.0, LR is too high)

### If it crashes:

- **CUDA OOM** → Use the 384px fallback:
  ```bash
  python -m roadwork_classifier.train.run train --experiment dinov3h_apex_384
  ```
- **Interrupted / SSH disconnects** → Just re-run the same command. Sentinel files (`stage1_complete.json`, `stage2_complete.json`) auto-skip completed stages.
- **NaN loss** → LR too high. Edit `lr_peft` to a lower value and restart.

### Tip: Use tmux or screen so training survives SSH disconnect

```bash
# Before starting training:
tmux new -s train

# Inside tmux, run the training command
python -m roadwork_classifier.train.run train --experiment dinov3h_apex

# Detach: Ctrl+B then D
# Reconnect later: tmux attach -t train
```

---

## Step 10: Check DINOv3 Results

After the full run completes:

```bash
echo "==============================="
echo "  DINOv3 APEX — Final Results"
echo "==============================="

echo ""
echo "--- Stage 1 (LoRA) ---"
python -c "
import json
m = json.load(open('runs/dinov3h_apex/val_metrics_stage1.json'))
for k, v in sorted(m.items()):
    if isinstance(v, float): print(f'  {k}: {v:.4f}')
    else: print(f'  {k}: {v}')
"

echo ""
echo "--- Test Set (final model) ---"
python -c "
import json
m = json.load(open('runs/dinov3h_apex/test_metrics.json'))
for k, v in sorted(m.items()):
    if isinstance(v, float): print(f'  {k}: {v:.4f}')
    else: print(f'  {k}: {v}')
"

echo ""
echo "--- Eval Matrix (raw/calibrated x TTA) ---"
python -c "
import json
em = json.load(open('runs/dinov3h_apex/eval_matrix.json'))
for variant, metrics in em.items():
    if isinstance(metrics, dict) and 'mcc' in metrics:
        print(f'  {variant}: MCC={metrics[\"mcc\"]:.4f} Acc={metrics[\"accuracy\"]:.4f} AUROC={metrics[\"auroc\"]:.4f}')
"
```

### Decision point:

- **MCC > 0.90 + Accuracy > 97%** → You might be done! Skip to Step 13.
- **MCC 0.80-0.90** → Run C-RADIOv4 for ensemble boost (Step 11).
- **MCC < 0.80** → Something is off. Check the eval_matrix for calibrated variants — they might be better.

---

## Step 11: C-RADIOv4 APEX (Optional, ~13-17 GPU hours)

Only needed if DINOv3 alone didn't hit 97%+, or if you want the ensemble for 98-99%.

### LR Grid first (~3 hours):

```bash
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_5e5
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_1e4
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_2e4
```

Compare and pick best LR:
```bash
echo "========================================="
echo "  C-RADIOv4 LR Grid Results"
echo "========================================="
for d in runs/cradiov4h_apex_lr_*; do
  echo ""
  echo "--- $(basename $d) ---"
  python -c "
import json
try:
    m = json.load(open('$d/val_metrics_stage1.json'))
    print(f'  MCC:      {m.get(\"eval_mcc\", 0):.4f}')
    print(f'  AUROC:    {m.get(\"eval_auroc\", 0):.4f}')
    print(f'  Accuracy: {m.get(\"eval_accuracy\", 0):.4f}')
except: print('  (not finished)')
"
done
```

If the winning LR is not 1e-4, edit `cradiov4h_apex` in `experiments.py` same way as Step 8.

### Full run (~10-14 hours):

```bash
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex
```

Same monitoring and crash recovery as Step 9.

---

## Step 12: Ensemble (CPU only, instant)

Combine both models for maximum accuracy:

```bash
python -m roadwork_classifier.infer.ensemble \
  --run-dirs runs/dinov3h_apex runs/cradiov4h_apex \
  --images clean_dataset/test/positive_cases/*.jpg clean_dataset/test/negative_cases/*.jpg \
  --output runs/ensemble_results.json
```

Check ensemble results:
```bash
python -c "
import json
r = json.load(open('runs/ensemble_results.json'))
print('=== Ensemble Results ===')
for k, v in r.items():
    if isinstance(v, float): print(f'  {k}: {v:.4f}')
"
```

The ensemble should beat both individual models by 1-3% on accuracy and MCC.

---

## Step 13: Save Everything Back

### Option A: Copy everything to your local machine

```bash
# FROM YOUR LOCAL MACHINE (not the GPU):
scp -r user@gpu-ip:~/drive_new/runs/ ./runs_from_gpu/
```

### Option B: Push metrics to git (smaller, just the JSON results)

```bash
# ON THE GPU MACHINE:
cd ~/drive_new

# Only add the small metric files, NOT the huge model weights
git add \
  runs/*/val_metrics_stage1.json \
  runs/*/val_metrics_stage2.json \
  runs/*/test_metrics.json \
  runs/*/eval_matrix.json \
  runs/*/config_resolved.json \
  runs/*/threshold.json \
  runs/*/versions.json \
  runs/ensemble_results.json \
  2>/dev/null

git commit -m "Training results from GPU"
git push
```

### Option C: Save model weights to HuggingFace Hub

```bash
python -c "
from huggingface_hub import HfApi
api = HfApi()

# Upload the best model
api.upload_folder(
    folder_path='runs/dinov3h_apex/stage2_partial',
    repo_id='Si-36/roadwork-dinov3h-apex',
    repo_type='model',
    create_pr=False,
)
print('Uploaded!')
"
```

---

## Quick Reference: All Commands in Order

```bash
# === SETUP (15 min) ===
nvidia-smi                                          # Check GPU + CUDA version
git clone https://github.com/Si-36/drive_new.git && cd drive_new
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
pip install -e roadwork_classifier/
pip install -r roadwork_classifier/requirements.txt
huggingface-cli login
python -m roadwork_classifier.tools.prepare_dataset natix

# === VERIFY (2 min) ===
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory/1e9)"
python -c "from roadwork_classifier.train.run import main; print('OK')"
python -m roadwork_classifier.train.run smoke --experiment dinov3_minimal

# === TRAIN (use tmux!) ===
tmux new -s train

# LR grid (~3 hrs)
python -m roadwork_classifier.train.run train --experiment dinov3h_apex_lr_5e5
python -m roadwork_classifier.train.run train --experiment dinov3h_apex_lr_1e4
python -m roadwork_classifier.train.run train --experiment dinov3h_apex_lr_2e4

# Full DINOv3 (~10-18 hrs) — edit lr_peft first if grid winner != 1e-4
python -m roadwork_classifier.train.run train --experiment dinov3h_apex

# C-RADIOv4 (optional, ~13-17 hrs)
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_5e5
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_1e4
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_2e4
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex

# Ensemble
python -m roadwork_classifier.infer.ensemble \
  --run-dirs runs/dinov3h_apex runs/cradiov4h_apex \
  --images clean_dataset/test/positive_cases/*.jpg clean_dataset/test/negative_cases/*.jpg \
  --output runs/ensemble_results.json
```

---

## Time Budget

| Phase | GPU Hours | Can Skip? |
|-------|-----------|-----------|
| Setup + smoke test | 0.3h | No |
| DINOv3 LR grid (3 runs x 10 epochs) | ~3h | No |
| DINOv3 full APEX (80 + 20 epochs) | ~10-18h | No |
| Rank comparison r16 (optional) | ~3h | Yes |
| C-RADIOv4 LR grid | ~3h | Yes, if DINOv3 hits 97%+ |
| C-RADIOv4 full APEX | ~10-14h | Yes, if DINOv3 hits 97%+ |
| Ensemble | 0h (CPU) | Only if both models trained |
| **Minimum (DINOv3 only)** | **~13-21h** | |
| **Full (both + ensemble)** | **~26-38h** | |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `CUDA out of memory` | Use `dinov3h_apex_384` (384px) or `dinov3h_apex_384` |
| `ModuleNotFoundError` | Run `pip install -e roadwork_classifier/` again |
| `FileNotFoundError: clean_dataset` | Run `python -m roadwork_classifier.tools.prepare_dataset natix` |
| NaN loss | LR too high — lower `lr_peft` in experiments.py |
| Training interrupted | Just re-run the same command — auto-resumes |
| SSH disconnects | Use `tmux` (Step 9) |
| `torch.cuda.is_available()` = False | Wrong PyTorch for your CUDA version — reinstall |
| `OutOfMemoryError` during EVA init | Add `init_lora_weights="pissa_niter_16"` to apex config (uses less RAM) |
| Grad norm > 5.0 consistently | LR too high, or data issue. Check augmentation. |
| MCC stuck at 0 | Label issue — verify `clean_dataset/` has both positive and negative |
