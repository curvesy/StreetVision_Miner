"""
Experiment registry for reproducible configurations.

This module defines named experiment configurations that can be easily
referenced and reproduced. Each experiment is a TrainConfig instance with
specific hyperparameters for comparing different approaches.

The registry pattern allows:
    - Named experiment references (e.g., "dinov3_lora_baseline")
    - Easy reproduction of published results
    - Systematic ablation studies
    - Experiment tracking integration

Example:
    >>> from roadwork_classifier.config import get_experiment
    >>> config = get_experiment("dinov3_lora_baseline")
    >>>
    >>> # List all available experiments
    >>> from roadwork_classifier.config.experiments import list_experiments
    >>> print(list_experiments())

Adding New Experiments:
    To add a new experiment, add an entry to the EXPERIMENTS dictionary:

    EXPERIMENTS["my_experiment"] = replace(
        DINOV3_L16,
        run_name="my_experiment",
        lora_r=16,
        # ... other overrides
    )
"""

from __future__ import annotations

from dataclasses import replace

from .backbones import CRADIOV4_H, DINOV3_H16, SIGLIP2_SO400M
from .base import TrainConfig

# =============================================================================
# EXPERIMENT REGISTRY
# =============================================================================

EXPERIMENTS: dict[str, TrainConfig] = {}

# -----------------------------------------------------------------------------
# 1. BASELINE: Simple full fine-tune (no LoRA, no complex loss)
#    Proves DINOv3-H+ backbone before adding complexity. Target: 95-96%.
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_simple_ft"] = replace(
    DINOV3_H16,
    run_name="dinov3h_simple_ft",
    local_data_dir="clean_dataset",
    # Full FT from epoch 1 — like old ViT but with DINOv3-H
    adapter_method="none",
    epochs_smoke=0,  # skip smoke — full 840M FT for 1 epoch risks OOM
    # Head
    pooling="cls_mean",
    head_dropout=0.1,
    drop_path_rate=0.0,
    # Loss — Focal (ASL is multi-label, wrong for binary single-label)
    loss_type="focal",
    focal_alpha=0.25,
    focal_gamma=2.0,
    label_smoothing=0.0,
    # Training — simple, proven
    epochs_peft=30,
    lr_peft=2e-5,
    batch_size=16,
    grad_accum=2,  # effective batch = 32
    warmup_ratio=0.05,
    weight_decay=0.05,
    lr_scheduler="cosine",
    grad_clip=1.0,
    # No Stage 2 (this IS full FT from epoch 1)
    epochs_partial=0,
    unfreeze_last_n=0,
    # LLRD to prevent catastrophic forgetting on 840M params
    use_llrd=True,
    llrd_decay=0.95,
    # Pipeline
    use_ema=True,
    ema_decay=0.9995,
    use_calibration=True,
    calibration_method="enhanced",
    soup_strategy="none",
    tta_eval="light",
    tta_infer="auto",
    # Augmentation — mild only
    use_heavy_aug=False,
    crop_scale_min=0.7,
    use_coarse_dropout=False,
    use_blur=True,
    mixing_mode="none",
    # Data — set use_zod=True when ZOD negatives are prepared
    use_zod=False,
    zod_data_dir="zod_negatives",
    # Infrastructure
    torch_compile=False,
    gradient_checkpointing=False,
    bf16=True,
)

# -----------------------------------------------------------------------------
# 2. PRIMARY: DoRA Stage 1 → merge → full FT Stage 2 (all root causes fixed)
#    Target: 97-98.5%.
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_final"] = replace(
    DINOV3_H16,
    run_name="dinov3h_final",
    local_data_dir="clean_dataset",
    # DoRA — better than LoRA at same param count for domain shift
    adapter_method="dora",
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="auto",
    use_rslora=True,
    # Head
    pooling="cls_mean",
    head_dropout=0.15,
    drop_path_rate=0.1,
    # Loss — Focal (ASL is multi-label, wrong for binary single-label)
    loss_type="focal",
    focal_alpha=0.25,
    focal_gamma=2.0,
    label_smoothing=0.0,
    # Stage 1: DoRA adapter (60 epochs)
    epochs_peft=60,
    lr_peft=1e-4,
    batch_size=32,
    grad_accum=1,
    warmup_ratio=0.05,
    weight_decay=0.05,
    lr_scheduler="cosine",
    grad_clip=1.0,
    # Stage 2: Full FT after merge (20 epochs) with LLRD
    epochs_partial=20,
    unfreeze_last_n=-1,
    lr_partial=3e-5,
    use_llrd=True,
    llrd_decay=0.90,
    # Pipeline
    use_ema=True,
    ema_decay=0.9995,
    use_calibration=True,
    calibration_method="enhanced",
    soup_strategy="greedy",
    save_top_k=5,
    tta_eval="light",
    tta_infer="auto",
    # Augmentation — mild (enable heavy after 97%+ confirmed)
    use_heavy_aug=False,
    crop_scale_min=0.7,
    use_coarse_dropout=False,
    use_blur=True,
    mixing_mode="none",
    # Data — set use_zod=True when ZOD negatives are prepared
    use_zod=False,
    zod_data_dir="zod_negatives",
    # Infrastructure
    torch_compile=False,
    gradient_checkpointing=False,
    bf16=True,
)

# -----------------------------------------------------------------------------
# 2. COMPARISON: Pure full fine-tune (no LoRA, like vit-continuos.py
#    but with DINOv3-H+ backbone)
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_full_ft"] = replace(
    EXPERIMENTS["dinov3h_final"],
    run_name="dinov3h_full_ft",
    adapter_method="none",
    lr_peft=2e-5,
    warmup_ratio=0.10,
    epochs_peft=40,
    epochs_partial=0,
    soup_strategy="none",
)

# -----------------------------------------------------------------------------
# 3. 518px native resolution — ceiling shot
#    Run AFTER dinov3h_final works at 224px
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_final_518"] = replace(
    EXPERIMENTS["dinov3h_final"],
    run_name="dinov3h_final_518",
    image_size=518,
    batch_size=4,
    grad_accum=8,
)

# -----------------------------------------------------------------------------
# 4. HF dataset fallback (when clean_dataset not available)
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_final_hf"] = replace(
    EXPERIMENTS["dinov3h_final"],
    run_name="dinov3h_final_hf",
    local_data_dir=None,
    soup_strategy="greedy",
    save_top_k=5,
)

# -----------------------------------------------------------------------------
# 5. Quick debug (2 epochs, no bells)
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3_minimal"] = replace(
    DINOV3_H16,
    run_name="dinov3_minimal",
    adapter_method="lora",
    lora_r=8,
    lora_alpha=16,
    target_modules="auto",
    epochs_peft=2,
    epochs_partial=0,
    batch_size=4,
    grad_accum=1,
    use_ema=False,
    use_calibration=False,
    soup_strategy="none",
    torch_compile=False,
    local_data_dir=None,
)

# -----------------------------------------------------------------------------
# 6. MAX DATA: Full FT on ALL HF data, LLRD, validator augmentations
#    Primary competition experiment. Target: 97-99%.
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_max"] = replace(
    DINOV3_H16,
    run_name="dinov3h_max",
    local_data_dir="clean_dataset",  # Use prepare_dataset CLI (fixes 55 mislabels)
    # Max data — no test holdout
    val_model_split=0.05,
    val_calib_split=0.05,
    test_split=0.0,  # Train on 90% of ALL data
    # Full FT with LLRD
    adapter_method="none",
    use_llrd=True,
    llrd_decay=0.90,
    # Head
    pooling="cls_mean",
    head_dropout=0.2,
    drop_path_rate=0.0,
    # Loss — Focal (ASL is multi-label, wrong for binary single-label)
    loss_type="focal",
    focal_alpha=0.25,
    focal_gamma=2.0,
    label_smoothing=0.0,
    # Training
    epochs_peft=40,
    lr_peft=5e-5,  # was 2e-5; LLRD gives deepest layers ~1.5e-6 (safe)
    batch_size=16,
    grad_accum=2,  # effective batch = 32
    warmup_ratio=0.05,
    weight_decay=0.05,
    lr_scheduler="cosine",
    grad_clip=1.0,
    # No Stage 2 (already full FT)
    epochs_partial=0,
    unfreeze_last_n=0,
    # Pipeline
    use_ema=True,
    ema_decay=0.9995,
    use_calibration=True,
    calibration_method="enhanced",  # NOT domain_aware
    soup_strategy="none",
    tta_eval="light",
    tta_infer="auto",
    # Augmentation — includes validator augmentations (Rotate+VFlip in transforms.py)
    use_heavy_aug=False,
    crop_scale_min=0.65,
    use_coarse_dropout=False,
    use_blur=True,
    mixing_mode="none",
    # No ZOD yet
    use_zod=False,
    # Infrastructure
    torch_compile=False,
    gradient_checkpointing=False,
    bf16=True,
    early_stopping=20,  # ASL changes loss landscape; needs ~15 epochs to restructure
)

# -----------------------------------------------------------------------------
# 7. MAX DATA + DoRA: Phase 2 fallback if full FT isn't enough
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_max_dora"] = replace(
    EXPERIMENTS["dinov3h_max"],
    run_name="dinov3h_max_dora",
    adapter_method="dora",
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="auto",
    use_rslora=True,
    lr_peft=1e-4,
    epochs_peft=60,
    # Stage 2: full FT after merge
    epochs_partial=20,
    unfreeze_last_n=-1,
    lr_partial=3e-5,
    # PolyLoss — handles CutMix soft labels natively (ASL crashes on soft labels)
    loss_type="poly",
    label_smoothing=0.02,
    # Stochastic depth increase for Stage 2 (LipDropPath 2025)
    drop_path_rate=0.2,
    # EMA slightly more responsive for backbone updates
    ema_decay=0.999,
    # More aggressive crop + heavy aug for Stage 2
    crop_scale_min=0.60,
    use_heavy_aug=True,
    # CutMix for binary classification (+0.46%, Satellite ViT 2025)
    mixing_mode="cutmix",
    # Greedy soup for Stage 1 checkpoints
    soup_strategy="greedy",
    save_top_k=5,
)

# -----------------------------------------------------------------------------
# 8. MAX DATA + 518px native resolution: Phase 3
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_max_518"] = replace(
    EXPERIMENTS["dinov3h_max"],
    run_name="dinov3h_max_518",
    image_size=518,
    batch_size=4,
    grad_accum=8,  # effective batch = 32
    gradient_checkpointing=True,  # Needed for 518px VRAM
)


# -----------------------------------------------------------------------------
# 9. APEX: Research-optimal run (2026 SOTA)
#    LoRA r64 all-linear (arxiv 2603.17782: r64 >> r16 by +6pp)
#    518px native (DINOv3 pretrained at 518)
#    CutMix + heavy aug + label_smoothing=0.01 (NOBLE paper 2603.06492)
#    Uniform soup (arxiv 2603.02181: uniform > greedy on same-run ckpts)
#    EMA decay=0.999 (scaled to effective batch 32)
#    Target: 96-98% NATIX accuracy
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_apex"] = replace(
    DINOV3_H16,
    run_name="dinov3h_apex",
    local_data_dir="clean_dataset",
    # --- PEFT: LoRA r64 all-linear + EVA init ---
    # arxiv 2603.17782: QLoRA r64 all-linear = 83.16% on 2160 images
    # DoRA r64 = 83.14% but 2x slower. LoRA wins at high rank.
    # "all-linear" = +3pp over q_proj only
    # EVA init: data-driven SVD aligns adapters with roadwork features immediately
    adapter_method="lora",
    lora_r=64,
    lora_alpha=128,  # 2x rank (standard)
    lora_dropout=0.05,
    target_modules="all-linear",  # ALL linear layers, not just attention
    use_rslora=True,  # Essential at r>=16, critical at r=64
    init_lora_weights="eva",  # Data-driven SVD init (~80sec overhead, faster convergence)
    # --- Resolution: DINOv3 native 518px ---
    # 1050 tokens vs 196 at 224px = 5.4x more spatial information
    # Roadwork cones/barriers/workers become clearly visible
    image_size=518,
    gradient_checkpointing=True,  # Mandatory at 518px ViT-H
    # --- Head ---
    pooling="cls_mean",  # CLS + mean patch tokens (2x hidden_size)
    head_dropout=0.15,
    drop_path_rate=0.1,  # Stochastic depth (active in Stage 2)
    # --- Loss: Focal (MIDOG 2025 winner) ---
    # Focal (α=0.25, γ=2.0): penalizes hard FN examples 4-8× more than easy ones.
    # MIDOG 2025 1st place used focal on DINOv3-H+. PolyLoss has high floor (~0.60-0.65)
    # with label_smoothing, focal directly attacks the FN problem.
    loss_type="focal",
    focal_alpha=0.25,  # MIDOG 2025 winner value
    focal_gamma=2.0,  # Hard-example focus without collapse
    label_smoothing=0.0,  # Focal handles its own weighting, no smoothing needed
    # --- Stage 1: LoRA adapter training (80 epochs, PEFT is cheap) ---
    epochs_peft=80,
    lr_peft=1e-4,  # MIDOG 2025: 1e-4 for LoRA adapters
    batch_size=4,  # 518px ViT-H needs small batch
    grad_accum=8,  # effective batch = 32
    warmup_ratio=0.10,  # MIDOG 2025: 10% warmup (was 5%)
    weight_decay=0.10,  # MIDOG 2025: 0.10 (was 0.05) — stronger regularization
    lr_scheduler="cosine",
    grad_clip=1.0,
    # --- Stage 2: Full FT after LoRA merge ---
    # With r64 all-linear + 80 PEFT epochs, adapters already encode domain shift.
    # Stage 2 polishes — needs corrected LLRD so deep blocks actually train.
    epochs_partial=15,  # was 12 — slightly longer for LLRD to settle
    unfreeze_last_n=6,  # was -1 — fewer blocks, all actually learn (doc fix)
    lr_partial=2e-5,  # was 8e-6 — deep blocks get 2e-5×0.92^18=4.1e-6 (43× more)
    use_llrd=True,
    llrd_decay=0.92,  # was 0.85 — less aggressive, deep blocks get real LR
    # --- Augmentation ---
    mixing_mode="cutmix",  # Soft label mixing (MediAug 2025: +2%)
    use_heavy_aug=True,  # MotionBlur, Shadow, CoarseDropout, Fog
    crop_scale_min=0.60,  # Aggressive crop
    use_coarse_dropout=True,
    use_blur=True,
    # --- Anti-overfitting pipeline ---
    # EMA: decay=0.999 scaled to effective batch 32 (NeurIPS 2023 formula)
    use_ema=True,
    ema_decay=0.999,  # NOT 0.9995 at batch 32
    # Soup: uniform > greedy on same-run checkpoints (arxiv 2603.02181)
    soup_strategy="uniform",
    save_top_k=8,  # More ingredients = more stable soup
    # --- Calibration + TTA ---
    use_calibration=True,
    calibration_method="enhanced",  # Venn-ABERS + Beta + Platt + ATS-CP
    tta_eval="light",  # orig + hflip during training eval
    tta_infer="auto",  # Full TTA only on uncertain samples
    # --- Data splits ---
    val_model_split=0.05,
    val_calib_split=0.05,
    test_split=0.10,  # 10% held out for honest reporting
    # --- Infrastructure ---
    torch_compile=False,
    bf16=True,
    early_stopping=12,
)

# -----------------------------------------------------------------------------
# 10. C-RADIOv4-H APEX: Complementary backbone for ensemble
#     C-RADIOv4 = SigLIP2 + DINOv3 + SAM3 distilled into one ViT (NVIDIA 2026)
#     Orthogonal errors to DINOv3 → strong ensemble
#     Same LoRA r64 all-linear strategy
#     Target: 96-97% standalone, 98-99% in ensemble with dinov3h_apex
# -----------------------------------------------------------------------------
EXPERIMENTS["cradiov4h_apex"] = replace(
    CRADIOV4_H,
    run_name="cradiov4h_apex",
    local_data_dir="clean_dataset",
    # --- PEFT: Same r64 all-linear + EVA strategy ---
    adapter_method="lora",
    lora_r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    target_modules="all-linear",
    use_rslora=True,
    init_lora_weights="eva",
    # --- Resolution: C-RADIOv4 native 432px ---
    image_size=432,
    gradient_checkpointing=True,
    # --- Head ---
    pooling="cls_mean",
    head_dropout=0.15,
    drop_path_rate=0.1,
    # --- Loss: Focal (consistent with dinov3h_apex) ---
    loss_type="focal",
    focal_alpha=0.25,
    focal_gamma=2.0,
    label_smoothing=0.0,
    # --- Stage 1: LoRA (80 epochs) ---
    epochs_peft=80,
    lr_peft=1e-4,
    batch_size=6,  # 432px fits slightly larger batch
    grad_accum=6,  # effective batch = 36
    warmup_ratio=0.10,  # MIDOG 2025: 10%
    weight_decay=0.10,  # MIDOG 2025: 0.10
    lr_scheduler="cosine",
    grad_clip=1.0,
    # --- Stage 2: Full FT after merge (corrected LLRD) ---
    epochs_partial=15,
    unfreeze_last_n=6,  # was -1
    lr_partial=2e-5,  # was 8e-6
    use_llrd=True,
    llrd_decay=0.92,  # was 0.85
    # --- Augmentation ---
    mixing_mode="cutmix",
    use_heavy_aug=True,
    crop_scale_min=0.60,
    use_coarse_dropout=True,
    use_blur=True,
    # --- Pipeline ---
    use_ema=True,
    ema_decay=0.999,
    soup_strategy="uniform",
    save_top_k=8,
    # --- Calibration + TTA ---
    use_calibration=True,
    calibration_method="enhanced",
    tta_eval="light",
    tta_infer="auto",
    # --- Data splits ---
    val_model_split=0.05,
    val_calib_split=0.05,
    test_split=0.10,
    # --- Infrastructure ---
    torch_compile=False,
    bf16=True,
    early_stopping=12,
)

# -----------------------------------------------------------------------------
# 11. APEX 384: VRAM fallback for 24GB GPUs (RTX 4090 / 3090)
#     Same as dinov3h_apex but at 384px native DINOv3 resolution
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# LR SENSITIVITY GRID — Run BEFORE committing to 80-epoch apex run
# Jan 2026 LoRA survey (arXiv:2601.22708): LR is the single most dominant
# LoRA hyperparameter — more important than rank, target modules, or init.
# Cost: ~3 GPU hours total. Saves 18 wasted hours if 1e-4 isn't optimal.
# Pick the LR with best val AUROC at epoch 10, then run full apex.
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_apex_lr_5e5"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_lr_5e5",
    lr_peft=5e-5,
    epochs_peft=10,
    epochs_partial=0,  # Stage 1 only — quick grid
    save_top_k=2,
    early_stopping=0,
    soup_strategy="none",
)

EXPERIMENTS["dinov3h_apex_lr_1e4"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_lr_1e4",
    lr_peft=1e-4,
    epochs_peft=10,
    epochs_partial=0,
    save_top_k=2,
    early_stopping=0,
    soup_strategy="none",
)

EXPERIMENTS["dinov3h_apex_lr_2e4"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_lr_2e4",
    lr_peft=2e-4,
    epochs_peft=10,
    epochs_partial=0,
    save_top_k=2,
    early_stopping=0,
    soup_strategy="none",
)

# Same grid for C-RADIOv4 (different backbone may prefer different LR)
EXPERIMENTS["cradiov4h_apex_lr_5e5"] = replace(
    EXPERIMENTS["cradiov4h_apex"],
    run_name="cradiov4h_apex_lr_5e5",
    lr_peft=5e-5,
    epochs_peft=10,
    epochs_partial=0,
    save_top_k=2,
    early_stopping=0,
    soup_strategy="none",
)

EXPERIMENTS["cradiov4h_apex_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex"],
    run_name="cradiov4h_apex_lr_1e4",
    lr_peft=1e-4,
    epochs_peft=10,
    epochs_partial=0,
    save_top_k=2,
    early_stopping=0,
    soup_strategy="none",
)

EXPERIMENTS["cradiov4h_apex_lr_2e4"] = replace(
    EXPERIMENTS["cradiov4h_apex"],
    run_name="cradiov4h_apex_lr_2e4",
    lr_peft=2e-4,
    epochs_peft=10,
    epochs_partial=0,
    save_top_k=2,
    early_stopping=0,
    soup_strategy="none",
)


EXPERIMENTS["dinov3h_apex_384"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_384",
    image_size=384,  # DINOv3 native 384px tier
    batch_size=8,
    grad_accum=4,  # effective batch = 32
)

# -----------------------------------------------------------------------------
# 12. APEX 448: Mid-tier VRAM fallback (~32GB GPUs)
#     448px is NOT a DINOv3 native resolution but interpolation works fine
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_apex_448"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_448",
    image_size=448,  # Non-native but good tradeoff
    batch_size=6,
    grad_accum=6,  # effective batch = 36
)


# -----------------------------------------------------------------------------
# SigLIP2-SO400M EXPERIMENTS
# -----------------------------------------------------------------------------

# Base preset for all SigLIP2 experiments (use replace() to derive variants)
_siglip2_base = replace(
    SIGLIP2_SO400M,
    # HEAD
    num_labels=2,
    pooling="cls",
    head_dropout=0.15,           # was 0.35 — kills gradient signal with only 0.13% trainable params
    label_smoothing=0.05,
    gradient_checkpointing=True,
    # STAGE 1: DoRA (frozen backbone)
    epochs_smoke=1,
    epochs_peft=40,              # overridden per-experiment
    lr_peft=1e-4,                # overridden per-experiment
    batch_size=32,               # was 16 — A6000 48GB handles this easily at 384px
    grad_accum=1,                # was 2 — batch=32 needs no accum (effective batch=32)
    warmup_ratio=0.08,           # overridden per-experiment
    weight_decay=0.05,
    lr_scheduler="constant",     # overridden per-experiment; trainer maps → constant_with_warmup
    grad_clip=1.0,
    adam_epsilon=1e-7,
    # STAGE 2: Partial unfreeze
    epochs_partial=20,
    unfreeze_last_n=6,           # overridden per-experiment (scaled to dataset size)
    lr_partial=2e-5,             # was 5e-6 — too low: deepest block got 9.84e-7 (< AdamW effective threshold)
    use_llrd=True,
    llrd_decay=0.90,             # was 0.85 — deepest block now gets 2e-5×0.90^10=6.97e-6 (actually trains)
    # LOSS
    loss_type="poly",
    poly_epsilon=2.0,
    # AUGMENTATION — conservative for MAP head spatial sensitivity
    mixing_mode="none",
    crop_scale_min=0.75,
    use_coarse_dropout=True,
    use_blur=True,
    use_heavy_aug=False,
    # EMA
    use_ema=True,
    ema_decay=0.9998,
    # SOUP — uniform > greedy for same-run PEFT checkpoints (arXiv:2603.02181)
    soup_strategy="uniform",     # was "greedy"
    save_top_k=8,                # was 5 — more ingredients for uniform soup
    # CALIBRATION
    use_calibration=True,
    calibration_method="enhanced",  # was "temperature" — Venn-ABERS+Beta+Platt at zero extra cost
    # TTA
    tta_eval="light",
    tta_infer="full",
    tta_hflip=True,
    # INFRASTRUCTURE
    bf16=True,
    torch_compile=False,         # DoRA + PEFT + SigLIP2 triggers inductor crash (PyTorch #148072)
    compile_mode="default",
    early_stopping=20,           # was 15 — scale with epoch count
    # DATA — wider val splits for stable AUROC at ~4,500 total images
    local_data_dir="clean_dataset",
    val_model_split=0.08,        # was 0.05 — 225 imgs too small, AUROC swings ±0.015
    val_calib_split=0.07,        # was 0.05 — enough for calibration fit
    test_split=0.10,
    seed=42,
    report_to="tensorboard",
)

# 13. SigLIP2 DoRA r=16, q+k — WHERE to attend (Adelaide 2026)
#     NormAL LoRA 2025: r* ≈ sqrt(N_train)/3 ≈ 20 for 3,600 samples → r=16
#     q+k modifies attention routing → directly affects MAP head pooling quality
EXPERIMENTS["siglip2_apex_qk"] = replace(
    _siglip2_base,
    run_name="siglip2_apex_qk",
    adapter_method="dora",
    lora_r=16,               # was 4 — too small for 3,600+ training images
    lora_alpha=16,           # = rank for DoRA (was 8 = 2x rank, wrong for DoRA)
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj"],
    use_rslora=True,         # was False — required at r>=16 to stabilize gradient scale
    epochs_peft=60,          # was 40 — r=16 needs room; early_stopping fires at ~45-55
    lr_peft=8e-5,            # was 1e-4 — slightly lower for r=16 stability
    lr_scheduler="cosine",   # was "constant" — cosine recovers 0.3-0.5% at 60 epochs
    warmup_ratio=0.06,       # was 0.08 — 6% of 60 epochs = ~4 epoch warmup
    unfreeze_last_n=10,      # was 6 — Adelaide 2026 scales with data: 10 blocks for 3.6K images
)

# 14. SigLIP2 DoRA r=16, o_proj+fc2 — WHAT to output (Amazon Science 2026)
#     Ablation against qk: different target modules + cls_mean + CutMix
#     Winner = primary model, loser = ensemble complement
EXPERIMENTS["siglip2_apex_oproj"] = replace(
    _siglip2_base,
    run_name="siglip2_apex_oproj",
    adapter_method="dora",
    lora_r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["out_proj", "fc2"],
    use_rslora=True,
    epochs_peft=60,
    lr_peft=8e-5,
    lr_scheduler="cosine",
    warmup_ratio=0.06,
    unfreeze_last_n=10,
    pooling="cls_mean",      # ablation: 2304-dim [MAP+mean(patches)] vs 1152-dim MAP
    mixing_mode="cutmix",    # test CutMix here — PolyLoss handles soft labels natively
)

# 15. SigLIP2 q+k + ZOD negatives (after apex confirms >95%)
EXPERIMENTS["siglip2_apex_zod"] = replace(
    EXPERIMENTS["siglip2_apex_qk"],
    run_name="siglip2_apex_zod",
    use_zod=True,
    epochs_peft=50,
)

# -----------------------------------------------------------------------------
# 16. SigLIP2 APEX: r64 all-linear for ensemble with dinov3h_apex
#     Same MIDOG 2025 strategy adapted for SigLIP2.
#     SigLIP2 errors are orthogonal to DINOv3 (contrastive vs self-supervised).
#     Ensemble: average logits BEFORE softmax → MCC 0.93+.
# -----------------------------------------------------------------------------
EXPERIMENTS["siglip2_apex"] = replace(
    _siglip2_base,
    run_name="siglip2_apex",
    # --- PEFT: LoRA r64 all-linear + EVA ---
    adapter_method="lora",
    lora_r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    target_modules="all-linear",
    use_rslora=True,
    init_lora_weights="eva",
    # --- Resolution: SigLIP2 native 384px ---
    image_size=384,
    gradient_checkpointing=True,
    # --- Head ---
    pooling="cls",  # SigLIP2 MAP head (pooler_output) — no CLS token
    head_dropout=0.15,
    drop_path_rate=0.1,
    # --- Loss: Focal ---
    loss_type="focal",
    focal_alpha=0.25,
    focal_gamma=2.0,
    label_smoothing=0.0,
    # --- Stage 1: LoRA (80 epochs) ---
    epochs_peft=80,
    lr_peft=1e-4,
    batch_size=8,  # 384px SigLIP2 fits larger batch than 518px DINOv3
    grad_accum=4,  # effective batch = 32
    warmup_ratio=0.10,
    weight_decay=0.10,
    lr_scheduler="cosine",
    grad_clip=1.0,
    # --- Stage 2: Partial unfreeze (corrected LLRD) ---
    epochs_partial=15,
    unfreeze_last_n=6,
    lr_partial=2e-5,
    use_llrd=True,
    llrd_decay=0.92,
    # --- Augmentation ---
    # SigLIP2 MAP head is spatial-sensitive: no VerticalFlip (handled in transforms.py)
    mixing_mode="cutmix",
    use_heavy_aug=True,
    crop_scale_min=0.60,
    use_coarse_dropout=True,
    use_blur=True,
    # --- Pipeline ---
    use_ema=True,
    ema_decay=0.999,
    soup_strategy="uniform",
    save_top_k=8,
    # --- Calibration + TTA ---
    use_calibration=True,
    calibration_method="enhanced",
    tta_eval="light",
    tta_infer="auto",
    # --- Data splits ---
    val_model_split=0.05,
    val_calib_split=0.05,
    test_split=0.10,
    # --- Infrastructure ---
    torch_compile=False,
    bf16=True,
    early_stopping=12,
)


# =============================================================================
# REGISTRY FUNCTIONS
# =============================================================================


def get_experiment(name: str) -> TrainConfig:
    """Get an experiment configuration by name.

    This is the primary entry point for retrieving experiment configs.
    The returned config is a copy, so modifications won't affect the
    registry.

    Args:
        name: Experiment identifier (e.g., 'dinov3_lora_baseline')

    Returns:
        TrainConfig instance for the experiment

    Raises:
        ValueError: If experiment name not found in registry

    Example:
        >>> from roadwork_classifier.config import get_experiment
        >>> config = get_experiment("dinov3_lora_baseline")
        >>> print(config.run_name)
        'dinov3_lora_baseline'
    """
    if name not in EXPERIMENTS:
        available = sorted(EXPERIMENTS.keys())
        raise ValueError(f"Unknown experiment: '{name}'\nAvailable experiments: {available}")

    # Return a copy so caller can modify without affecting registry
    return replace(EXPERIMENTS[name])


def list_experiments(
    filter_prefix: str | None = None,
    backbones: list[str] | None = None,
) -> list[str]:
    """List available experiment names.

    Args:
        filter_prefix: Only return experiments starting with this string
        backbones: Only return experiments using these backbones

    Returns:
        List of experiment names

    Example:
        >>> list_experiments()
        ['dinov3_lora_baseline', 'dinov3_lora_asl', ...]

        >>> list_experiments(filter_prefix="dinov3_lora")
        ['dinov3_lora_baseline', 'dinov3_lora_asl', 'dinov3_lora_cutmix']

        >>> list_experiments(backbones=["cradiov4"])
        ['cradiov4_full_ft', 'cradiov4_lora']
    """
    names = list(EXPERIMENTS.keys())

    if filter_prefix:
        names = [n for n in names if n.startswith(filter_prefix)]

    if backbones:
        filtered = []
        for name in names:
            config = EXPERIMENTS[name]
            if any(b in config.backbone_type for b in backbones):
                filtered.append(name)
        names = filtered

    return sorted(names)


def get_experiment_info(name: str) -> dict[str, str | int | float]:
    """Get detailed information about an experiment.

    Args:
        name: Experiment identifier

    Returns:
        Dictionary with experiment metadata

    Example:
        >>> info = get_experiment_info("dinov3_lora_baseline")
        >>> print(info["description"])
    """
    config = get_experiment(name)

    return {
        "name": name,
        "run_name": config.run_name,
        "backbone": config.model_name,
        "backbone_type": config.backbone_type,
        "adapter": config.adapter_method,
        "loss": config.loss_type,
        "image_size": config.image_size,
        "lora_r": config.lora_r if config.is_peft() else None,
        "epochs_peft": config.epochs_peft,
        "epochs_partial": config.epochs_partial,
        "total_epochs": config.total_epochs(),
        "use_ema": config.use_ema,
        "use_calibration": config.use_calibration,
        "soup_strategy": config.soup_strategy,
    }


def register_experiment(name: str, config: TrainConfig) -> None:
    """Register a new experiment configuration.

    Allows runtime addition of experiments. Useful for:
    - Dynamic experiment generation
    - Plugin systems
    - Notebook-based experimentation

    Args:
        name: Unique experiment identifier
        config: TrainConfig instance

    Raises:
        ValueError: If name already exists (use override=True to replace)

    Example:
        >>> from dataclasses import replace
        >>> my_config = replace(DINOV3_L16, run_name="my_exp", lora_r=32)
        >>> register_experiment("my_custom_exp", my_config)
    """
    if name in EXPERIMENTS:
        raise ValueError(f"Experiment '{name}' already exists. Use replace() to modify instead.")

    EXPERIMENTS[name] = config
