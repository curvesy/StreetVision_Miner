Here’s a **single, complete spec** you can hand to your code agent. It’s updated to 2026 best practices and tailored to your *current* reality: **Natix HF roadwork dataset (~8.4k, some SDXL) + optional ZOD later**, one binary classifier aiming for **99% accuracy**.

No code, just **what to build, how to structure it, and which modern techniques to use.**

***

## 1. Overall goal and constraints

- Task: **binary image classification** — `roadwork` vs `not`.
- Data (right now):
  - `natix-network-org/roadwork` on HuggingFace (~8400 images, some SDXL). [huggingface](https://huggingface.co/natix-network-org/roadwork)
  - Optional: ZOD-derived roadwork images, locally downloaded (dashcam, labeled).
- Hardware: modern GPU (A100/H100/A6000 class).
- Target: **maximize accuracy** (and MCC later) on a **held-out Natix test split**, pushing toward 99% with realistic techniques.

Core idea: a **DINOv3-L/16 backbone** fine‑tuned with a **strong but manageable training recipe**, plus **TTA and weight averaging** at the end. [arxiv](https://arxiv.org/pdf/2508.21041.pdf)

***

## 2. Repository structure (2026-clean)

Tell your agent to organize the project like this:

```text
roadwork_classifier/
  config.py

  data/
    __init__.py
    natix.py          # load+split HF dataset, optional ZOD merge
    transforms.py     # augmentations for train/val
    mixup.py          # MixUp / CutMix collator

  model/
    backbone.py       # DINOv3 load + freeze/unfreeze + grad checkpointing
    loss.py           # FocalLoss
    ema.py            # EMA callback or wrapper
    soup.py           # model soup utilities

  train/
    metrics.py        # accuracy + threshold sweep + per-source slices
    trainer.py        # FocalTrainer (extends HF Trainer)
    run_dinov3.py     # orchestrates Phase 1 + Phase 2, saves run dir

  infer/
    tta.py            # ClassificationTTA (your multi-scale + flip helper)
    predict.py        # load run, TTA, apply threshold, return results

  runs/
    ...               # training outputs (one subdir per experiment)
```

Each file has a very clear responsibility. No god scripts.

***

## 3. Config: single source of truth

`config.py` should define a **TrainConfig** dataclass, nothing hardcoded elsewhere:

Key fields (your agent fills exact names):

- `model_name`: `"facebook/dinov3-vitl16-pretrain-lvd1689m"` (or equivalent L/16). [ai.meta](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/)
- `image_size`: `384` (starting point; 448 if VRAM allows).
- `batch_size`: `16` (with grad accumulation to reach 32 effective).
- `grad_accum`: `2`.
- `epochs_phase1`: `10–15` (linear probe).
- `epochs_phase2`: `40–50` (full FT).
- `lr_phase1`: `1e-3`.
- `lr_phase2`: `2e-5` (or `3e-5` if training is very stable).
- `weight_decay`: `0.05` (common for ViT fine-tuning). [arxiv](https://arxiv.org/html/2508.21041v3)
- `focal_gamma`: `2.0`.
- `warmup_ratio`: `0.05`.
- `use_ema`: `True`, `ema_decay ≈ 0.999`.
- `save_top_k`: `5` (for model soup).
- `early_stopping_patience_phase1`: `5`.
- `early_stopping_patience_phase2`: `8`.
- `output_root`: `"runs/"`.
- `run_name`: e.g., `"dinov3l_natix_384"`.
- `use_zod`: `False` for now (True later when you integrate ZOD).

The rest of the code should read everything from this config.

***

## 4. Data module: Natix now, ZOD later

### 4.1 `data/natix.py`

Responsibilities:

1. **Load Natix HF dataset**:

   - Use `datasets.load_dataset("natix-network-org/roadwork")` (or equivalent HF id). [huggingface](https://huggingface.co/natix-network-org/roadwork)
   - Ensure you have consistent splits: train/val/test. If HF only gives train, agent creates splits with stratified split (e.g., 80/10/10) and **saves the indices** so runs are reproducible.

2. **Optional ZOD integration:**

   - When `use_zod=True` in config:
     - Load local ZOD images via `load_dataset("imagefolder", data_dir="zod_clean")`.
     - Match label schema to Natix (`0/1`).
     - Merge with Natix at the **train** level first (Natix val/test remain Natix-only for now).
     - Keep `source` metadata: `"natix"` vs `"zod"`.

3. **Return a `DatasetDict`**:

   - Contains splits: `train`, `val`, `test`.
   - Each sample has:
     - `image` (PIL or array).
     - `label` (0 or 1).
     - `source` (string: `"natix"`, `"natix_sdxl"`, `"zod"`, etc. if possible).
     - Later you can extend with `gps` or `synthetic_flag` but not required now.

### 4.2 `data/transforms.py`

Responsibilities:

- `build_train_transform(processor, size)`
- `build_eval_transform(processor, size)`

Train transform (2026 recipe for ViTs, adapted from current literature): [arxiv](http://arxiv.org/pdf/2405.14115.pdf)

- `RandomResizedCrop(size, scale=(0.7, 1.0))`.
- `RandomHorizontalFlip(p=0.5)`.
- `RandomRotation(degrees=10)`.
- `ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05)`.
- `GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))`.
- `RandomGrayscale(p=0.03)`.
- `ToTensor()`.
- `Normalize(mean=processor.image_mean, std=processor.image_std)`.

Eval transform:

- `Resize(size)`.
- Optional `CenterCrop(size)` if original aspect ratios vary a lot.
- `ToTensor()`.
- `Normalize(...)`.

These must be purely deterministic for val/test; TTA will handle view diversity.

### 4.3 `data/mixup.py`

Responsibilities:

- Implement a **collator** that:
  - Takes a list of `{"pixel_values": tensor, "label": int}`.
  - With some probability (e.g., `p=0.5`), applies **CutMix or MixUp** across the batch:
    - Literature suggests CutMix variants are safer for ViTs due to positional embedding variance. [arxiv](https://arxiv.org/pdf/2207.00234.pdf)
  - Outputs:
    - `pixel_values`: batch tensor `[B, C, H, W]`.
    - `labels`: either hard labels or soft labels (for loss that can handle them).

Agent can follow this rule:

- Use **CutMix** as primary (strong evidence for ViTs). [arxiv](http://arxiv.org/pdf/2405.14115.pdf)
- If they prefer simplicity, classic MixUp is fine too.

***

## 5. Model module: DINOv3 and training tricks

### 5.1 `model/backbone.py`

Responsibilities:

- `load_dinov3_classifier(config)`:
  - Use `AutoImageProcessor` and `AutoModelForImageClassification` with `config.model_name`. [huggingface](https://huggingface.co/docs/transformers/main/model_doc/dinov3)
  - Set `num_labels=2`, `id2label`, `label2id`.
  - Return `(processor, model)`.

- `freeze_backbone(model)`:
  - `requires_grad=False` for all params except classification head.

- `unfreeze_all(model)`:
  - `requires_grad=True` for all params.

- `enable_gradient_checkpointing(model)`:
  - Call `model.gradient_checkpointing_enable()` if needed (for VRAM savings; DINOv3-L/16 at 384 might need it on 24–48GB GPUs).

### 5.2 `model/loss.py`

Responsibilities:

- Implement `FocalLoss(gamma=config.focal_gamma)`:
  - As described earlier.
  - `forward(logits, labels) → scalar loss`.

### 5.3 `model/ema.py`

Responsibilities:

- Implement an **EMA manager** either as:
  - A `TrainerCallback`.
  - Or a separate wrapper that:
    - On each step, updates shadow weights with `ema = decay * ema + (1-decay) * current`.
    - At the end of training, can copy EMA weights into the model.

Modern “EMA soups” papers show combining EMA with soups yields robust minima and better generalization. [emergentmind](https://www.emergentmind.com/topics/model-soups-ema)

### 5.4 `model/soup.py`

Responsibilities:

- Implement **model soup** utilities following latest guidance: [arxiv](https://arxiv.org/pdf/2401.17790.pdf)
  - **Uniform soup** over last `k` checkpoints (same LR schedule, same run).
  - Optionally a **greedy soup**: start with best checkpoint, then iteratively add others only if they improve validation accuracy.
- Save soup state dict as a new HF-compatible model folder under `runs/<run_name>_soup/`.

Key: use EMA-smoothed checkpoints where possible as ingredients. [emergentmind](https://www.emergentmind.com/topics/model-soups-ema)

***

## 6. Training module: HF Trainer with focal loss and metrics

### 6.1 `train/metrics.py`

Responsibilities:

- `compute_metrics(eval_pred)`:
  - Inputs: `eval_pred` from HF Trainer.
  - Convert logits to `probs` (`softmax`).
  - Sweep thresholds `[0.1, 0.9]` at some step.
  - Compute:
    - Accuracy per threshold.
    - Pick best threshold `t*`.
  - Return:
    - `{"accuracy": best_acc, "best_threshold": t*, "precision": ..., "recall": ..., "f1": ...}`.

- `compute_slice_metrics(probs, labels, sources)`:
  - For analysis, not for HF Trainer:
    - Compute accuracy per `source` (natix vs natix_sdxl vs zod if present).
    - This can be run in a post-eval step and logged to console or JSON.

### 6.2 `train/trainer.py`

Responsibilities:

- `FocalTrainer(Trainer)`:
  - Override `compute_loss`:
    - Pop `labels`.
    - Pass remaining `inputs` to model.
    - Use `FocalLoss` on `outputs.logits` vs `labels`.

- Optionally integrate EMA via a callback:
  - `EMACallback` to track shadow weights and apply them at end.

### 6.3 `train/run_dinov3.py` (main orchestrator)

Responsibilities:

Implement the **entire training flow** as:

1. Parse simple CLI:
   - `python -m train.run_dinov3 train` → train from scratch.
   - `python -m train.run_dinov3 eval --run <run_dir>` → re-eval existing run.

2. When `train`:

   - **Phase 1 — Linear Probe**:
     - Load dataset (Natix only for now).
     - Load model + processor (DINOv3-L/16).
     - Attach train/val transforms.
     - Freeze backbone.
     - Configure `TrainingArguments`:
       - LR = `config.lr_phase1`.
       - Epochs = `config.epochs_phase1`.
       - `bf16=True`, `torch.compile=True` (with caution; follow PyTorch 2.9 best practices for `torch.compile`). [digitalocean](https://www.digitalocean.com/community/tutorials/practical-guide-to-advanced-pytorch)
       - Cosine schedule + warmup.
       - Mixed precision.
     - Attach `FocalTrainer`, `EMACallback` (if enabled), `EarlyStoppingCallback`.
     - Train.
     - Apply EMA weights to model.
     - Save as `runs/<run_name>_phase1/`.

   - **Phase 2 — Full Fine-tuning**:
     - Unfreeze all layers.
     - Optionally enable gradient checkpointing if VRAM constrained.
     - Same dataset, transformations, collator.
     - LR = `config.lr_phase2`.
     - Epochs = `config.epochs_phase2`.
     - Use `FocalTrainer`, `EMACallback`, `EarlyStoppingCallback`.
     - Resume from Phase 1 checkpoint.
     - Train.
     - Apply EMA weights.
     - Evaluate on val set:
       - Call `trainer.evaluate()` with `compute_metrics`.
       - Extract `best_threshold` from returned metrics.
       - Save as `threshold.json` inside `runs/<run_name>/`.
     - Save final HF model to `runs/<run_name>/`.

   - **Model Soup**:
     - List last `config.save_top_k` checkpoints in `runs/<run_name>/`.
     - Apply uniform or greedy soup (per model/soup.py).
     - Save to `runs/<run_name>_soup/`.
     - Copy `threshold.json` from base run to soup run.

   - **Final evaluation (optional)**:
     - Load soup model.
     - Re-evaluate on test set (with fixed `best_threshold`) and log final metrics.

***

## 7. Inference module: TTA + clear API

### 7.1 `infer/tta.py`

Responsibilities:

- Bring over your existing **ClassificationTTA** design:
  - Config with `scales`, `hflip`, optional `vflip`, `max_views`, `reduction ("mean" or "gmean")`.
  - `predict(model, images) → {"logits": ..., "probs": ..., "num_views": ...}`.

2025–2026 surveys confirm that multi-view TTA (flips, rotations, multi-scale) improves classification accuracy by ~1–2% on average across architectures. [arxiv](https://arxiv.org/abs/2406.08593)

You can keep it simple:
- Scales: `[0.8, 1.0, 1.2]`.
- `hflip=True`, `vflip=False`.
- `reduction="gmean"` for binary tasks (better calibration under imbalance).

### 7.2 `infer/predict.py`

Responsibilities:

Expose a **library function** and a CLI:

- `predict(image, run_dir, use_tta=True)`:
  - `run_dir`: typically `runs/<run_name>_soup/` (HF folder).
  - Load HF processor + model from `run_dir`.
  - Load `threshold.json` (`best_threshold`).
  - Preprocess `image` using **eval transform**.
  - If `use_tta`:
    - Pass batch `[image_tensor]` to `ClassificationTTA`.
    - Use `meta["probs"][:, 1]` as `p(roadwork)`.
  - Else:
    - Direct `model` forward → softmax.
  - Compute `pred_label = 1 if p > best_threshold else 0`.
  - Return structured dict (label, probability, threshold, num_views).

- CLI:
  - `python -m infer.predict --run-dir runs/dinov3l_natix_384_soup --images img1.jpg img2.jpg`.

This can later be wrapped by your mining/agent system, but right now it just needs to be a clean, testable Python API.

***

## 8. How this incorporates “latest 2026” research

- **Backbone**: DINOv3-L/16 chosen because Meta’s 2025 results show it **matches or beats SigLIP2/CLIP** on downstream classification after fine-tuning while keeping compute manageable. [encord](https://encord.com/blog/dinov3-explained-scaling-self-supervised-vision-tr/)
- **Fine-tuning strategy**: Two-phase (linear probe → full FT) is validated as efficient and robust for DINOv3 and similar SSL backbones. [ui.adsabs.harvard](https://ui.adsabs.harvard.edu/abs/2025arXiv250821041B/abstract)
- **Augmentation**: Strong augmentations with CutMix/MixUp are still state-of-the-art for ViT-based models; several 2024–2025 works show CutMix variants as particularly good for transformers. [arxiv](https://arxiv.org/pdf/2207.00234.pdf)
- **TTA**: Multi-view TTA continues to provide consistent 1–2% gains in classification, and newer works explore adaptive TTA; your fixed-view TTA is a solid, simpler variant. [nature](https://www.nature.com/articles/s41598-020-61808-3)
- **Model soups + EMA**: 2024–2026 literature on model soups + EMA confirms that uniform/greedy soups over EMA-smoothed checkpoints often beat any single checkpoint without increasing inference cost. [arxiv](https://arxiv.org/pdf/2401.17790.pdf)
- **torch.compile**: PyTorch 2.x guidance recommends deliberate use of `torch.compile` with warmup and graph-break monitoring; your agent should enable it but respect best practices (warmup steps, monitoring logs). [digitalocean](https://www.digitalocean.com/community/tutorials/practical-guide-to-advanced-pytorch)

***

## 9. What to tell your agent, directly

You can literally paste (or paraphrase) this to your code agent:

> - Build a new repo `roadwork_classifier` with the folder structure and modules described above.
> - Use **DINOv3 ViT-L/16** as backbone, fine-tuned in two phases on **Natix HF roadwork dataset** initially.
> - Implement **strong ViT-style augmentations**, **CutMix/MixUp** via a collator, and **FocalLoss** for class imbalance.
> - Use **HF Trainer** extended with a focal-loss-based `FocalTrainer`, **EMA**, and **EarlyStopping**.
> - Implement **accuracy-driven threshold sweep** in `compute_metrics` and save the chosen threshold as `threshold.json`.
> - After Phase 2, build a **model soup** over the last few checkpoints and save a HF-compatible soup model under `runs/<run_name>_soup/`.
> - Implement **TTA-based inference** as a separate module that can load any run directory and apply multi-scale + flip views to improve robustness.
> - Configure everything via `config.py` and do not hardcode hyperparameters in multiple locations.
> - Initially, only Natix HF + its splits are used; ZOD integration and hard-negative mining are later extensions, so code them as optional flags but keep the core pipeline working with Natix alone.
> - Use the latest stable PyTorch 2.x, Transformers (with official DINOv3 support), and HF Datasets; enable `bf16` and `torch.compile` where stable.

Once they implement this, you’ll have a **modern, modular 2026 classifier stack** ready for later integration with mining, agents, and additional data sources.