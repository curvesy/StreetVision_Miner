"""
Experiment registry for reproducible configurations.

Active experiments only. Legacy/archived configs: docs/experiments_archive.py

Training order:
    1. LR grid:  dinov3h_apex_lr_5e5, _lr_1e4, _lr_2e4  (~3 GPU hrs)
    2. Pick best LR → update dinov3h_apex lr_peft
    3. Full run:  dinov3h_apex                             (~18 GPU hrs)
    4. C-RADIO grid: cradiov4h_apex_lr_5e5/1e4/2e4        (~3 GPU hrs)
    5. Full run:  cradiov4h_apex                           (~16 GPU hrs)
    6. Ensemble + calibration

Example:
    >>> from roadwork_classifier.config import get_experiment
    >>> config = get_experiment("dinov3h_apex")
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
# 1. Quick debug (2 epochs, no bells) — smoke test before real runs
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
# 2. APEX: Research-optimal DINOv3-H+ run (2026 SOTA)
#    LoRA r64 all-linear (arxiv 2603.17782: r64 >> r16 by +6pp)
#    518px native (DINOv3 pretrained at 518)
#    CutMix + heavy aug + focal loss (MIDOG 2025 winner)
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
    use_rslora=False,  # Plan 001: standard scaling 128/64=2.0; RSLoRA over-amplifies this small-data run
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
    # alpha = weight on positive class (RetinaNet convention, losses.py line 148).
    # Dataset is ~80% positive (roadwork). alpha=0.25 DOWN-weights the majority
    # positive class and UP-weights the 20% minority negative class.
    # gamma=2.0 already focuses on hard examples (which are the FN/FP).
    loss_type="focal",
    focal_alpha=0.25,  # DOWN-weight majority positive (80%), UP-weight minority negative (20%)
    focal_gamma=2.0,  # Hard-example focus without collapse
    label_smoothing=0.0,  # Focal handles its own weighting, no smoothing needed
    # --- Stage 1: LoRA adapter training (80 epochs, PEFT is cheap) ---
    epochs_peft=80,
    lr_peft=1e-4,  # MIDOG 2025: 1e-4 for LoRA adapters
    batch_size=4,  # 518px ViT-H needs small batch
    grad_accum=8,  # effective batch = 32
    warmup_ratio=0.05,  # MIDOG 2025: 5% warmup — 4 epochs ramp, not 8
    weight_decay=0.10,  # MIDOG 2025: 0.10 (was 0.05) — stronger regularization
    lr_scheduler="cosine",
    grad_clip=1.0,
    # --- Stage 2: Full FT after LoRA merge ---
    # With r64 all-linear + 80 PEFT epochs, adapters already encode domain shift.
    # Stage 2 polishes — needs corrected LLRD so deep blocks actually train.
    epochs_partial=20,  # Cosine + LLRD needs room — deep blocks learn in epochs 5-15
    unfreeze_last_n=6,  # was -1 — fewer blocks, all actually learn
    lr_partial=2e-5,  # was 8e-6 — deep blocks get 2e-5*0.92^18=4.1e-6 (43x more)
    use_llrd=True,
    llrd_decay=0.92,  # was 0.85 — less aggressive, deep blocks get real LR
    # --- Augmentation ---
    mixing_mode="cutmix",  # Soft label mixing (MediAug 2025: +2%)
    use_heavy_aug=True,  # MotionBlur, Shadow, CoarseDropout, Fog
    crop_scale_min=0.72,  # Was 0.60 — dashcam cones/barriers are small, 40% crop loses them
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
    tta_eval="off",  # no TTA during training eval — avoids threshold mismatch with inference
    tta_infer="auto",  # Full TTA only on uncertain samples
    # --- Data splits (FIXED: 10% val for reliable MCC on small dataset) ---
    val_model_split=0.10,  # ~500 images → ~85 negatives (was 0.05 → only 42 negatives)
    val_calib_split=0.05,
    test_split=0.10,  # 10% held out for honest reporting
    # --- Infrastructure ---
    torch_compile=False,
    bf16=True,
    early_stopping=20,  # FIXED: was 12 — Stage 2 deep blocks need 13-17 epochs to activate
)

# -----------------------------------------------------------------------------
# 3. APEX 384: VRAM fallback for 24GB GPUs (RTX 4090 / 3090)
#    Same as dinov3h_apex but at 384px native DINOv3 resolution
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_apex_384"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_384",
    image_size=384,  # DINOv3 native 384px tier
    batch_size=8,
    grad_accum=4,  # effective batch = 32
)

# -----------------------------------------------------------------------------
# 4. LR SENSITIVITY GRID — Run BEFORE committing to 80-epoch apex run
#    Jan 2026 LoRA survey (arXiv:2601.22708): LR is the single most dominant
#    LoRA hyperparameter — more important than rank, target modules, or init.
#    Cost: ~3 GPU hours total. Saves 18 wasted hours if 1e-4 isn't optimal.
#    Pick the LR with best val AUROC at epoch 10, then run full apex.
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
    init_lora_weights="pissa_niter_16",  # 60s init, no data needed (EVA=7.5hrs)
    adam_beta2=0.95,
    mixing_mode="none",       # No CutMix at 10 epochs — slows convergence
    use_heavy_aug=False,      # No heavy aug at 10 epochs — same reason
    crop_scale_min=0.75,      # Less aggressive crop for short grid runs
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
    init_lora_weights="pissa_niter_16",
    adam_beta2=0.95,
    mixing_mode="none",
    use_heavy_aug=False,
    crop_scale_min=0.75,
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
    init_lora_weights="pissa_niter_16",
    adam_beta2=0.95,
    mixing_mode="none",
    use_heavy_aug=False,
    crop_scale_min=0.75,
)

# -----------------------------------------------------------------------------
# 4b. RANK COMPARISON: r=16 vs r=64 on your ~10K dataset
#     MIDOG 2025 winner used r=8. March 2026 QLoRA paper says r=64 for >5K.
#     With all-linear targeting, r=16 spreads across many matrices.
#     Run alongside LR grid to answer: does r=64 overfit your data?
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_apex_r16_lr_5e5"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_r16_lr_5e5",
    lora_r=16,
    lora_alpha=32,  # 2x rank (standard)
    lr_peft=5e-5,
    epochs_peft=10,
    epochs_partial=0,
    save_top_k=2,
    early_stopping=0,
    soup_strategy="none",
    init_lora_weights="pissa_niter_16",
    adam_beta2=0.95,
    mixing_mode="none",
    use_heavy_aug=False,
    crop_scale_min=0.75,
)

EXPERIMENTS["dinov3h_apex_r16_lr_1e4"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_r16_lr_1e4",
    lora_r=16,
    lora_alpha=32,
    lr_peft=1e-4,
    epochs_peft=10,
    epochs_partial=0,
    save_top_k=2,
    early_stopping=0,
    soup_strategy="none",
    init_lora_weights="pissa_niter_16",
    adam_beta2=0.95,
    mixing_mode="none",
    use_heavy_aug=False,
    crop_scale_min=0.75,
)

EXPERIMENTS["dinov3h_apex_r16_lr_2e4"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_r16_lr_2e4",
    lora_r=16,
    lora_alpha=32,
    lr_peft=2e-4,
    epochs_peft=10,
    epochs_partial=0,
    save_top_k=2,
    early_stopping=0,
    soup_strategy="none",
    init_lora_weights="pissa_niter_16",
    adam_beta2=0.95,
    mixing_mode="none",
    use_heavy_aug=False,
    crop_scale_min=0.75,
)

# -----------------------------------------------------------------------------
# 5. C-RADIOv4-H APEX: Complementary backbone for ensemble
#    C-RADIOv4 = SigLIP2 + DINOv3 + SAM3 distilled into one ViT (NVIDIA 2026)
#    Orthogonal errors to DINOv3 → strong ensemble
#    Same LoRA r64 all-linear strategy
#    Target: 96-97% standalone, 98-99% in ensemble with dinov3h_apex
# -----------------------------------------------------------------------------
EXPERIMENTS["cradiov4h_apex"] = replace(
    CRADIOV4_H,
    run_name="cradiov4h_apex",
    local_data_dir="clean_dataset",
    # --- PEFT: LoRA r=16 on RADIO-specific targets ---
    # C-RADIOv4-H has fused qkv (not separate q/k/v_proj).
    # r=16 is better than r=64 for 5K images — less overfitting risk.
    # Astrophysics AM-RADIO study: LoRA gets 80% of full FT gain at 5% params.
    adapter_method="lora",
    lora_r=16,
    lora_alpha=32,  # 2x rank (standard)
    lora_dropout=0.1,  # Higher dropout for small dataset
    target_modules=["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"],  # RADIO-specific fused targets
    use_rslora=False,
    init_lora_weights="eva",
    # --- Resolution: C-RADIOv4 official 512px ---
    # preprocessor_config.json: crop_size=512, preferred_resolution=512
    # Must be divisible by 16 (patch_size). 518 is INVALID for RADIO.
    image_size=512,
    gradient_checkpointing=True,
    cradio_feature_mode="dual",
    cradio_load_backend="torchhub",  # Verified on A6000: HF adaptor path errors, TorchHub works.
    lr_head_multiplier=3.0,
    # --- Head ---
    # RADIO summary is pre-pooled (multi-teacher aligned). No extra pooling needed.
    # pooling="cls" tells the model to use summary directly (not cls_mean).
    pooling="cls",
    head_dropout=0.15,
    drop_path_rate=0.0,  # C-RADIO uses different regularization, not stochastic depth
    # --- Loss: Focal (consistent with dinov3h_apex) ---
    loss_type="focal",
    focal_alpha=0.25,  # DOWN-weight majority positive (80%), UP-weight minority negative (20%)
    focal_gamma=2.0,
    label_smoothing=0.0,
    # --- Stage 1: LoRA (60 epochs — RADIO converges faster than DINOv3) ---
    epochs_peft=60,
    lr_peft=8e-5,  # Slightly lower than DINOv3 — RADIO is more sensitive
    batch_size=4,  # 512px ViT-H needs small batch
    grad_accum=8,  # effective batch = 32
    warmup_ratio=0.05,
    weight_decay=0.10,
    lr_scheduler="cosine",
    grad_clip=1.0,
    # --- Stage 2: Partial unfreeze (corrected LLRD for 32-block RADIO) ---
    # C-RADIOv4-H has 32 blocks (not 27 like DINOv3). 5 blocks is safe for 5K images.
    epochs_partial=25,
    unfreeze_last_n=5,  # 5 of 32 blocks — conservative for small dataset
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
    # --- Calibration + TTA ---
    use_calibration=True,
    calibration_method="enhanced",
    tta_eval="off",
    tta_infer="auto",
    # --- Data splits (FIXED: 10% val for reliable MCC on small dataset) ---
    val_model_split=0.10,  # ~500 images → ~85 negatives (was 0.05 → only 42 negatives)
    val_calib_split=0.05,
    test_split=0.10,
    # --- Infrastructure ---
    torch_compile=False,
    bf16=True,
    early_stopping=20,  # FIXED: was 12 — Stage 2 deep blocks need 13-17 epochs to activate
)

# -----------------------------------------------------------------------------
# 6. C-RADIOv4 LR SENSITIVITY GRID
#    Same rationale as DINOv3 grid — different backbone may prefer different LR
# -----------------------------------------------------------------------------
EXPERIMENTS["cradiov4h_apex_lr_5e5"] = replace(
    EXPERIMENTS["cradiov4h_apex"],
    run_name="cradiov4h_apex_lr_5e5",
    lr_peft=5e-5,
    epochs_peft=10,
    epochs_partial=0,
    save_top_k=2,
    early_stopping=0,
    soup_strategy="none",
    init_lora_weights="pissa_niter_16",
    adam_beta2=0.95,
    mixing_mode="none",
    use_heavy_aug=False,
    crop_scale_min=0.75,
    val_model_split=0.10,  # consistent with full run
)

EXPERIMENTS["cradiov4h_apex_lr_2e5"] = replace(
    EXPERIMENTS["cradiov4h_apex"],
    run_name="cradiov4h_apex_lr_2e5",
    lr_peft=2e-5,
    epochs_peft=10,
    epochs_partial=0,
    save_top_k=2,
    early_stopping=0,
    soup_strategy="none",
    init_lora_weights="pissa_niter_16",
    adam_beta2=0.95,
    mixing_mode="none",
    use_heavy_aug=False,
    crop_scale_min=0.75,
    val_model_split=0.10,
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
    init_lora_weights="pissa_niter_16",
    adam_beta2=0.95,
    mixing_mode="none",
    use_heavy_aug=False,
    crop_scale_min=0.75,
    val_model_split=0.10,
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
    init_lora_weights="pissa_niter_16",
    adam_beta2=0.95,
    mixing_mode="none",
    use_heavy_aug=False,
    crop_scale_min=0.75,
    val_model_split=0.10,
)

# -----------------------------------------------------------------------------
# 6b. C-RADIOv4 PROOF RUN
#     Strict local/GPU proof that PEFT is actually alive:
#       - dual TorchHub path
#       - no Stage 2
#       - no soup
#       - no heavy aug
#       - short run
# -----------------------------------------------------------------------------
EXPERIMENTS["cradiov4h_proof"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_5e5"],
    run_name="cradiov4h_proof",
    epochs_smoke=1,
    epochs_peft=2,
    epochs_partial=0,
    save_top_k=1,
    early_stopping=0,
    soup_strategy="none",
    use_ema=False,
    use_calibration=False,
    tta_eval="off",
    tta_infer="off",
    local_data_dir="clean_dataset",
)

EXPERIMENTS["cradiov4h_qkvproj_proof"] = replace(
    EXPERIMENTS["cradiov4h_proof"],
    run_name="cradiov4h_qkvproj_proof",
    target_modules=["attn.qkv", "attn.proj"],
)

EXPERIMENTS["cradiov4h_dora_qkvproj_r32_proof"] = replace(
    EXPERIMENTS["cradiov4h_proof"],
    run_name="cradiov4h_dora_qkvproj_r32_proof",
    adapter_method="dora",
    lora_r=32,
    lora_alpha=64,
    target_modules=["attn.qkv", "attn.proj"],
)

EXPERIMENTS["cradiov4h_lora_qkvproj_r32_proof"] = replace(
    EXPERIMENTS["cradiov4h_proof"],
    run_name="cradiov4h_lora_qkvproj_r32_proof",
    adapter_method="lora",
    lora_r=32,
    lora_alpha=64,
    target_modules=["attn.qkv", "attn.proj"],
)

EXPERIMENTS["cradiov4h_apex_lpft_wsd"] = replace(
    EXPERIMENTS["cradiov4h_apex"],
    run_name="cradiov4h_apex_lpft_wsd",
    epochs_lp=5,
    lr_lp=1e-3,
    lp_weight_decay=0.0,
    lr_scheduler="wsd",
    wsd_warmup_ratio=0.05,
    wsd_stable_ratio=0.80,
    wsd_decay_ratio=0.15,
    early_stopping=25,
    init_lora_weights="pissa_niter_16",
)

EXPERIMENTS["cradiov4h_apex_poly_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_poly_lr_1e4",
    loss_type="poly",
    poly_epsilon=2.0,
    label_smoothing=0.01,
)

EXPERIMENTS["cradiov4h_apex_dora_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_dora_lr_1e4",
    adapter_method="dora",
)

EXPERIMENTS["cradiov4h_apex_r32_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_r32_lr_1e4",
    lora_r=32,
    lora_alpha=64,
)

EXPERIMENTS["cradiov4h_apex_rslora_a8_lr_1e4"] = replace(
    EXPERIMENTS["cradiov4h_apex_lr_1e4"],
    run_name="cradiov4h_apex_rslora_a8_lr_1e4",
    use_rslora=True,
    lora_alpha=8,
)

EXPERIMENTS["dinov3h_apex_rslora_a64"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_rslora_a64",
    use_rslora=True,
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

EXPERIMENTS["siglip2_apex"] = replace(
    SIGLIP2_SO400M,
    run_name="siglip2_apex",
    local_data_dir="clean_dataset",
    adapter_method="dora",
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules="auto",
    use_rslora=False,
    init_lora_weights="pissa_niter_16",
    image_size=384,
    gradient_checkpointing=True,
    pooling="cls",
    head_dropout=0.15,
    loss_type="poly",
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
    tta_eval="off",
    tta_infer="auto",
    val_model_split=0.10,
    val_calib_split=0.05,
    test_split=0.10,
    torch_compile=False,
    bf16=True,
    early_stopping=20,
)

for _lr_val, _lr_name in [(3e-5, "3e5"), (5e-5, "5e5"), (1e-4, "1e4")]:
    EXPERIMENTS[f"siglip2_apex_lr_{_lr_name}"] = replace(
    EXPERIMENTS["siglip2_apex"],
        run_name=f"siglip2_apex_lr_{_lr_name}",
        lr_peft=_lr_val,
        epochs_peft=10,
        epochs_partial=0,
        save_top_k=2,
        early_stopping=0,
        soup_strategy="none",
        adam_beta2=0.95,
        mixing_mode="none",
        use_heavy_aug=False,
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
        name: Experiment identifier (e.g., 'dinov3h_apex')

    Returns:
        TrainConfig instance for the experiment

    Raises:
        ValueError: If experiment name not found in registry

    Example:
        >>> from roadwork_classifier.config import get_experiment
        >>> config = get_experiment("dinov3h_apex")
        >>> print(config.run_name)
        'dinov3h_apex'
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
        ['cradiov4h_apex', 'dinov3_minimal', 'dinov3h_apex', ...]

        >>> list_experiments(filter_prefix="dinov3h_apex")
        ['dinov3h_apex', 'dinov3h_apex_384', 'dinov3h_apex_lr_1e4', ...]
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
        >>> my_config = replace(DINOV3_H16, run_name="my_exp", lora_r=32)
        >>> register_experiment("my_custom_exp", my_config)
    """
    if name in EXPERIMENTS:
        raise ValueError(f"Experiment '{name}' already exists. Use replace() to modify instead.")

    EXPERIMENTS[name] = config
