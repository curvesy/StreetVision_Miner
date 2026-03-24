# Roadwork Classifier — Complete Runbook

## Part 1: Local Smoke Test (your machine, no GPU needed)

```bash
cd ~/projects/driver

# 1. Verify syntax + imports work
python3 -c "
from roadwork_classifier.config.experiments import EXPERIMENTS, get_experiment
for name in sorted(EXPERIMENTS):
    c = get_experiment(name)
    print(f'  {name}: adapter={c.adapter_method}, epochs={c.epochs_peft}+{c.epochs_partial}, llrd={c.use_llrd}')
print('All experiments OK')
"

# 2. Smoke test (uses HF dataset, 1 epoch, CPU — verifies the full pipeline)
python3 -m roadwork_classifier.train.run smoke --experiment dinov3_minimal
```

If smoke test passes: push code, then go to GPU.
If it fails: fix whatever it says and retry.

```bash
# 3. Push code to GitHub
git add -A
git commit -m "Final pipeline: LLRD, NATIX metrics, cross-val cleanlab, bug fixes"
git push origin main
```

---

## Part 2: GPU Setup (from scratch)

### 2a. Rent GPU

**Recommended:** A100 80GB or H100 (DINOv3-H+ is 840M params, Stage 2 full FT needs ~40GB)

Providers: RunPod, Lambda, Vast.ai, or any with CUDA 12+ and PyTorch 2.10+.

### 2b. SSH in and clone

```bash
# SSH into the GPU machine
ssh user@your-gpu-ip

# Clone repo
git clone https://github.com/Si-36/drive_new.git driver
cd driver
```

### 2c. Python environment

```bash
# Create venv (use Python 3.11 or 3.13 — match your local)
python3 -m venv .venv
source .venv/bin/activate

# Install all deps
pip install --upgrade pip
pip install -r roadwork_classifier/requirements.txt

# Verify CUDA
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0)}')"
```

### 2d. HuggingFace login (needed for natix-network-org/roadwork dataset)

```bash
pip install huggingface_hub
huggingface-cli login
# Paste your HF token when prompted (get it from https://huggingface.co/settings/tokens)
```

### 2e. Prepare datasets

```bash
# NATIX dataset: download from HF → sort → split into train/test
python3 -m roadwork_classifier.tools.prepare_dataset natix

# Verify structure
find clean_dataset -type d
# Should show:
#   clean_dataset/train/positive_cases/
#   clean_dataset/train/negative_cases/
#   clean_dataset/test/positive_cases/
#   clean_dataset/test/negative_cases/
find clean_dataset -name "*.jpeg" | wc -l

# ZOD supplementary negatives (2000 clean road frames → helps reach 99%)
# Requires: pip install zod[cli]
python3 -m roadwork_classifier.tools.prepare_dataset zod

# Verify ZOD
find clean_dataset_zod -type d
find clean_dataset_zod -name "*.jpeg" | wc -l
```

---

## Part 3: Training Runs

### Run 1: Smoke test on GPU (verify everything works with CUDA)

```bash
python3 -m roadwork_classifier.train.run smoke --experiment dinov3_minimal
```

Expected: Completes in ~2 minutes, prints metrics, no crashes.

### Run 2: Main training — dinov3h_final (LoRA → merge → full FT)

```bash
python3 -m roadwork_classifier.train.run train --experiment dinov3h_final
```

**What happens:**
- **Stage 1 (LoRA):** 60 epochs, ~1.3M trainable params, backbone frozen, lr=1e-4
- **Stage 2 (Full FT):** 20 epochs, ~840M params, LLRD optimizer (decay=0.85), lr=2e-5
- EMA enabled, saves to `runs/dinov3h_final/`

**Expected time:** ~2-4 hours on A100 80GB

**Expected accuracy:**
- Stage 1: 93-95%
- Stage 2: 96-98%
- With calibration+TTA: targeting 99%

### Run 3: Full FT comparison (optional, to compare approaches)

```bash
python3 -m roadwork_classifier.train.run train --experiment dinov3h_full_ft
```

No LoRA, just straight full fine-tune from the start. 40 epochs at lr=2e-5.

### Run 4: HF dataset fallback (if clean_dataset isn't ready)

```bash
python3 -m roadwork_classifier.train.run train --experiment dinov3h_final_hf
```

Same as dinov3h_final but uses HF dataset directly (noisier, expect ~3% lower accuracy).

---

## Part 4: Evaluation

### Evaluate the trained model

```bash
# Eval on test split (default)
python3 -m roadwork_classifier.train.run eval --run runs/dinov3h_final

# Eval on specific split
python3 -m roadwork_classifier.train.run eval --run runs/dinov3h_final --split val_model
```

**Key metrics to look for:**
- `natix_accuracy` — accuracy at threshold=0.50 (NATIX scoring)
- `natix_mcc` — MCC at threshold=0.50
- `natix_reward_approx` — approximate NATIX reward `(0.5*MCC + 0.5*acc)^3`

---

## Part 5: Error Analysis + Cleanlab

```bash
# Run on TRAINING data (where label noise lives)
python3 -m roadwork_classifier.tools.find_errors --run runs/dinov3h_final --split train

# Outputs:
#   runs/dinov3h_final/error_analysis.json    — per-sample errors + confidence
#   runs/dinov3h_final/cleanlab_issues.json   — cross-validated label issues
```

Cleanlab uses 5-fold cross-validated CLS embeddings (not in-sample model predictions), so results are unbiased. The `issue_indices` list is ranked by confidence — top entries are most likely mislabeled.

---

## Part 6: Using the Trained Model for NATIX

After training, the model artifacts are in:
- `runs/dinov3h_final/stage2_partial/full_model.pt` — merged full model (Stage 2)
- `runs/dinov3h_final/config_resolved.json` — exact config used
- `runs/dinov3h_final/eval_matrix.json` — full evaluation results

---

## Quick Reference

| Experiment | What it does | When to use |
|---|---|---|
| `dinov3_minimal` | 2 epochs, HF data, no bells | Smoke test / sanity check |
| `dinov3h_final` | LoRA→merge→full FT, clean data, LLRD, EMA | **Primary run** |
| `dinov3h_full_ft` | Pure full FT, no LoRA at all | Compare approaches |
| `dinov3h_final_518` | Same as final but 518px | Ceiling shot (needs more VRAM) |
| `dinov3h_final_hf` | Same as final but HF dataset | When clean_dataset not available |

## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` | Reduce `batch_size` to 8 or 4, increase `grad_accum` proportionally |
| `No module named 'roadwork_classifier'` | Run from the `driver/` directory, not a subdirectory |
| `dataset not found` | Run `huggingface-cli login` with valid token |
| `clean_dataset not found` | Run `python3 -m roadwork_classifier.tools.prepare_dataset natix` |
| `torch.compile` crash in Stage 2 | Already disabled in config (`torch_compile=False`) |
| `cleanlab not installed` | `pip install cleanlab>=2.7.0` |
