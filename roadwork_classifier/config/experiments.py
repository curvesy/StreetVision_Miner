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

from dataclasses import replace
from typing import Final, Optional, Union

from .backbones import CRADIOV4_H, DINOV3_B16, DINOV3_H16, DINOV3_L16
from .base import TrainConfig

# =============================================================================
# BASELINE EXPERIMENTS
# =============================================================================

EXPERIMENTS: dict[str, TrainConfig] = {}
"""Registry of all named experiments."""

# DINOv3 LoRA Baseline (Recommended Starting Point)
EXPERIMENTS["dinov3_lora_baseline"] = replace(
    DINOV3_L16,
    run_name="dinov3_lora_baseline",
    adapter_method="lora",
    lora_r=8,
    lora_alpha=16,
    loss_type="focal",
    mixing_mode="none",
    soup_strategy="greedy",
)
"""Standard DINOv3 + LoRA baseline.

Configuration:
    - Backbone: DINOv3 ViT-L/16
    - Adapter: LoRA (r=8, alpha=16)
    - Loss: Focal loss
    - Augmentation: Standard (no CutMix/MixUp)
    - Soup: Greedy selection

Expected Results:
    - Accuracy: ~96-97%
    - Training time: ~2-3 hours (single A100)
    - VRAM: ~14GB

Use this as the starting point for all experiments.
"""

# DoRA Baseline (Weight-Decomposed LoRA)
EXPERIMENTS["dinov3_dora_baseline"] = replace(
    DINOV3_L16,
    run_name="dinov3_dora_baseline",
    adapter_method="dora",  # Weight-decomposed
    lora_r=8,
    lora_alpha=16,
    loss_type="focal",
)
"""DINOv3 + DoRA baseline.

DoRA decomposes weights into magnitude and direction, adapting
direction only. Often better for domain shift than standard LoRA.

See: https://arxiv.org/abs/2402.09353
"""

# DeLoRA Baseline (Frobenius-Norm Bounded)
EXPERIMENTS["dinov3_delora_baseline"] = replace(
    DINOV3_L16,
    run_name="dinov3_delora_baseline",
    adapter_method="delora",
    lora_r=8,
    lora_alpha=16,
    loss_type="focal",
)
"""DINOv3 + DeLoRA baseline.

DeLoRA provides Frobenius-norm bounded adaptation with theoretical
guarantees. Requires PEFT >= 0.14.

Note: DeLoRA uses a separate DeloraConfig class (not LoraConfig flag).
"""

# =============================================================================
# LOSS FUNCTION ABLATIONS
# =============================================================================

# ASL vs Focal Comparison
EXPERIMENTS["dinov3_lora_asl"] = replace(
    DINOV3_L16,
    run_name="dinov3_lora_asl",
    adapter_method="lora",
    loss_type="asl",  # Asymmetric Loss
)
"""DINOv3 + LoRA with Asymmetric Loss.

ASL often beats Focal for imbalanced binary classification by using
different gamma for positives vs negatives.

Configuration:
    - gamma_pos=1, gamma_neg=4 (default)
    - eps=0.1
"""

# Weighted Cross-Entropy
EXPERIMENTS["dinov3_lora_weighted_ce"] = replace(
    DINOV3_L16,
    run_name="dinov3_lora_weighted_ce",
    adapter_method="lora",
    loss_type="weighted_ce",  # Inverse frequency weighted
)
"""DINOv3 + LoRA with class-weighted CE.

Uses class weights [0.83, 0.17] (inverse of ~83/17 split).
Simpler than Focal but may miss hard examples.
"""

# =============================================================================
# DATA AUGMENTATION ABLATIONS
# =============================================================================

# CutMix
EXPERIMENTS["dinov3_lora_cutmix"] = replace(
    DINOV3_L16,
    run_name="dinov3_lora_cutmix",
    adapter_method="lora",
    mixing_mode="cutmix",
)
"""DINOv3 + LoRA with CutMix augmentation.

CutMix mixes images by cutting and pasting patches with soft labels
proportional to area. Good for scene classification.
"""

# MixUp
EXPERIMENTS["dinov3_lora_mixup"] = replace(
    DINOV3_L16,
    run_name="dinov3_lora_mixup",
    adapter_method="lora",
    mixing_mode="mixup",
)
"""DINOv3 + LoRA with MixUp augmentation.

MixUp linearly interpolates images and labels. Simple but effective.
"""

# CutMix + MixUp Combined
EXPERIMENTS["dinov3_lora_mixing_both"] = replace(
    DINOV3_L16,
    run_name="dinov3_lora_mixing_both",
    adapter_method="lora",
    mixing_mode="both",  # Randomly selects per batch
)
"""DINOv3 + LoRA with both CutMix and MixUp.

Randomly selects CutMix or MixUp for each batch.
Maximum augmentation, but verify it helps on val.
"""

# =============================================================================
# INITIALIZATION EXPERIMENTS
# =============================================================================

# EVA LoRA (Data-Driven SVD)
EXPERIMENTS["dinov3_eva_lora"] = replace(
    DINOV3_L16,
    run_name="dinov3_eva_lora",
    adapter_method="lora",
    init_lora_weights="eva",  # Data-driven initialization
)
"""DINOv3 + LoRA with EVA initialization.

EVA (Eigenvalue Allocation) performs SVD on activations from real data
to redistribute rank. Requires:
    - EvaConfig(rho=2.0, whiten=True, use_label_mask=False)
    - Vision-specific prepare functions
    - Call initialize_lora_eva_weights() before training

See: https://arxiv.org/abs/2410.07116
"""

# =============================================================================
# ADVANCED TRAINING STRATEGIES
# =============================================================================

# Partial Unfreeze (Stage 2)
EXPERIMENTS["dinov3_lora_partial"] = replace(
    DINOV3_L16,
    run_name="dinov3_lora_partial",
    adapter_method="lora",
    epochs_partial=20,  # Enable Stage 2
    unfreeze_last_n=4,
    lr_partial=2e-5,  # Lower LR for backbone
)
"""DINOv3 + LoRA with partial backbone unfreezing.

Stage 1: PEFT only (30 epochs)
Stage 2: Unfreeze last 4 blocks + continue (20 epochs)

Use when Stage 1 plateaus. 10x lower LR for backbone prevents
catastrophic forgetting.
"""

# Higher Rank LoRA
EXPERIMENTS["dinov3_lora_r16"] = replace(
    DINOV3_L16,
    run_name="dinov3_lora_r16",
    adapter_method="lora",
    lora_r=16,
    lora_alpha=32,  # Keep scaling factor = 2
)
"""DINOv3 + LoRA with rank 16 (vs default 8).

More adapter capacity, more parameters. May help if underfitting
but risk of overfitting on small dataset.
"""

# Layer-Aware LoRA (Higher rank for later layers)
EXPERIMENTS["dinov3_layer_aware"] = replace(
    DINOV3_L16,
    run_name="dinov3_layer_aware",
    adapter_method="lora",
    lora_r=8,
    # rank_pattern and alpha_pattern would be set dynamically
    # in the training script based on layer indices
)
"""DINOv3 with per-layer rank allocation.

Later layers are more task-specific, can benefit from higher rank.
Implementation applies higher r to layers 20-23.

Note: rank_pattern requires dynamic construction in training script.
"""

# =============================================================================
# C-RADIOv4 BASELINES
# =============================================================================

# C-RADIO Full Fine-Tune (Current Best)
EXPERIMENTS["cradiov4_full_ft"] = replace(
    CRADIOV4_H,
    run_name="cradiov4_full_ft",
    adapter_method="none",  # Full FT
    epochs_peft=30,
    lr_peft=1e-5,  # Lower LR for full FT
    lr_partial=1e-6,  # Even lower for partial unfreeze (if used)
    epochs_partial=0,  # No partial unfreeze for full FT baseline
)
"""C-RADIOv4-H full fine-tuning baseline.

Current best result: 97.0% accuracy
Use this to validate new approaches against.

Warning: Requires ~40-48GB VRAM for training.
"""

# C-RADIO + LoRA (PEFT Comparison)
EXPERIMENTS["cradiov4_lora"] = replace(
    CRADIOV4_H,
    run_name="cradiov4_lora",
    adapter_method="lora",
    lora_r=8,
    lora_alpha=16,
)
"""C-RADIOv4-H with LoRA.

Compare PEFT vs full FT on same backbone.
Expected: Slightly lower than 97% but much faster training.
"""

# =============================================================================
# COMPLETE PIPELINE EXPERIMENTS
# =============================================================================

# Everything Enabled (Push to 99%)
EXPERIMENTS["dinov3_lora_full_stack"] = replace(
    DINOV3_L16,
    run_name="dinov3_lora_full_stack",
    adapter_method="lora",
    # Calibration
    use_calibration=True,
    calibration_method="domain_aware",
    # EMA
    use_ema=True,
    ema_decay=0.9999,
    # Soup
    soup_strategy="greedy",
    save_top_k=5,
    # TTA
    tta_eval="light",
    tta_infer="auto",
)
"""DINOv3 + LoRA with full optimization stack.

Combines all techniques from the accuracy trajectory:
    - EMA smoothing
    - Greedy model soup
    - Domain-aware calibration
    - Uncertainty-triggered TTA

Target: 98.5-99.5% accuracy
"""

# ViT-H+/16 Baseline (840M — best single-GPU model)
EXPERIMENTS["dinov3h_lora_baseline"] = replace(
    DINOV3_H16,
    run_name="dinov3h_lora_baseline",
    adapter_method="lora",
    lora_r=8,
    lora_alpha=16,
    loss_type="focal",
    soup_strategy="greedy",
    save_top_k=5,
)
"""DINOv3 ViT-H+/16 + LoRA baseline.

840M params — strongest DINOv3 that fits on A6000 (48GB).
Expected: 97-98% accuracy.
"""

# ViT-H+/16 Full Stack (Push to 99%+)
EXPERIMENTS["dinov3h_lora_full_stack"] = replace(
    DINOV3_H16,
    run_name="dinov3h_lora_full_stack",
    adapter_method="lora",
    lora_r=8,
    lora_alpha=16,
    loss_type="focal",
    use_calibration=True,
    calibration_method="domain_aware",
    use_ema=True,
    ema_decay=0.9999,
    soup_strategy="greedy",
    save_top_k=5,
    tta_eval="light",
    tta_infer="auto",
)
"""DINOv3 ViT-H+/16 + LoRA with full optimization stack.

Everything enabled on the biggest model:
    - 840M backbone (distilled from 7B teacher)
    - EMA smoothing
    - Greedy model soup
    - Domain-aware calibration
    - Uncertainty-triggered TTA

Target: 99%+ accuracy on A6000.
"""

# ViT-H+/16 Maximum Push — Higher rank + partial unfreeze + calibration
EXPERIMENTS["dinov3h_max"] = replace(
    DINOV3_H16,
    run_name="dinov3h_max",
    adapter_method="lora",
    lora_r=32,
    lora_alpha=64,
    loss_type="focal",
    focal_gamma=3.0,
    # Stage 2: unfreeze last 4 blocks for fine-grained adaptation
    epochs_partial=15,
    unfreeze_last_n=4,
    lr_partial=5e-6,
    # Full stack
    use_calibration=True,
    calibration_method="domain_aware",
    use_ema=True,
    ema_decay=0.9999,
    soup_strategy="greedy",
    save_top_k=5,
    tta_eval="light",
    tta_infer="auto",
    # Stronger augmentation
    label_smoothing=0.05,
)
"""Maximum accuracy push on A6000.

Changes from full_stack:
    - LoRA r=32 (4x more adapter capacity: ~5.2M trainable params)
    - focal_gamma=3.0 (focus harder on FN/FP)
    - Stage 2: unfreeze last 4 backbone blocks for 15 extra epochs
    - Everything else enabled (EMA, soup, calibration, TTA)

Target: 99%+ with threshold at 0.50 (validator-compatible).
"""

# ViT-H+/16 at native 518px — full attention LoRA + Stage 2
EXPERIMENTS["dinov3h_pro"] = replace(
    DINOV3_H16,
    run_name="dinov3h_pro",
    image_size=518,
    adapter_method="lora",
    lora_r=16,
    lora_alpha=32,
    target_modules="auto",
    loss_type="focal",
    focal_gamma=2.0,
    lr_peft=2e-5,
    batch_size=4,
    grad_accum=8,
    warmup_ratio=0.1,
    epochs_peft=30,
    epochs_partial=15,
    unfreeze_last_n=4,
    lr_partial=2e-6,
    use_calibration=True,
    calibration_method="domain_aware",
    use_ema=True,
    ema_decay=0.9999,
    soup_strategy="greedy",
    save_top_k=5,
    tta_eval="light",
    tta_infer="auto",
    label_smoothing=0.05,
)

# ViT-H+/16 v2 — MIDOG 2025 winner verified settings + RSLoRA
EXPERIMENTS["dinov3h_v2"] = replace(
    DINOV3_H16,
    run_name="dinov3h_v2",
    adapter_method="lora",
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    use_rslora=True,
    pooling="cls_mean",
    head_dropout=0.2,
    loss_type="focal",
    focal_gamma=2.0,
    lr_peft=1e-4,
    batch_size=16,
    grad_accum=2,
    warmup_ratio=0.1,
    epochs_peft=60,
    epochs_partial=0,
    use_calibration=True,
    calibration_method="domain_aware",
    use_ema=True,
    ema_decay=0.9999,
    soup_strategy="none",
    tta_eval="light",
    tta_infer="auto",
    label_smoothing=0.03,
)

# Minimal (Fast Iteration)
EXPERIMENTS["dinov3_minimal"] = replace(
    DINOV3_B16,  # Smaller model
    run_name="dinov3_minimal",
    adapter_method="lora",
    epochs_peft=10,  # Fewer epochs
    use_ema=False,
    use_calibration=False,
    soup_strategy="none",
    torch_compile=False,  # Faster startup
)
"""Minimal configuration for rapid iteration.

Use for:
    - Debugging data pipeline
    - Hyperparameter search
    - Quick sanity checks

Not for final results.
"""

# =============================================================================
# SPECIALIZED EXPERIMENTS
# =============================================================================

# Synthetic-Heavy (Test Domain Robustness)
EXPERIMENTS["dinov3_synthetic_robust"] = replace(
    DINOV3_L16,
    run_name="dinov3_synthetic_robust",
    adapter_method="dora",  # Better for domain shift
    label_smoothing=0.1,  # More smoothing for noisy labels
    use_coarse_dropout=True,  # Stronger augmentation
)
"""Configuration optimized for robustness to synthetic data.

Uses DoRA (better for domain shift) and stronger augmentation.
Evaluates on real-only split to check generalization.
"""

# Hard Negative Focus
EXPERIMENTS["dinov3_hard_negative"] = replace(
    DINOV3_L16,
    run_name="dinov3_hard_negative",
    adapter_method="lora",
    focal_gamma=3.0,  # Focus more on hard examples
    label_smoothing=0.02,  # Less smoothing (Focal handles noise)
)
"""Configuration for hard negative mining experiments.

After Stage 1, mine hard negatives and retrain with this config.
Higher gamma focuses on hard examples.
"""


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
        raise ValueError(
            f"Unknown experiment: '{name}'\n"
            f"Available experiments: {available}"
        )
    
    # Return a copy so caller can modify without affecting registry
    return replace(EXPERIMENTS[name])


def list_experiments(
    filter_prefix: Optional[str] = None,
    backbones: Optional[list[str]] = None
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


def get_experiment_info(name: str) -> dict[str, Union[str, int, float]]:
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
        raise ValueError(
            f"Experiment '{name}' already exists. "
            f"Use replace() to modify instead."
        )
    
    EXPERIMENTS[name] = config


