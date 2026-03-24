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

from .backbones import DINOV3_H16
from .base import TrainConfig

# =============================================================================
# EXPERIMENT REGISTRY
# =============================================================================

EXPERIMENTS: dict[str, TrainConfig] = {}

# -----------------------------------------------------------------------------
# 1. PRIMARY: LoRA Stage 1 → merge → full FT Stage 2
#    MIDOG 2025 winner verified settings + ASL + clean data
# -----------------------------------------------------------------------------
EXPERIMENTS["dinov3h_final"] = replace(
    DINOV3_H16,
    run_name="dinov3h_final",
    local_data_dir="clean_dataset",
    # PEFT (MIDOG 2025 verified)
    adapter_method="lora",
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules="auto",
    use_rslora=True,
    # Head
    pooling="cls_mean",
    head_dropout=0.2,
    # Loss — ASL for 83/17 imbalance (better than focal for binary)
    loss_type="asl",
    label_smoothing=0.03,
    # Stage 1: LoRA (60 epochs, MIDOG verified)
    epochs_peft=60,
    lr_peft=1e-4,
    batch_size=32,
    grad_accum=1,
    warmup_ratio=0.10,
    # Stage 2: Full FT after merge (20 epochs) with LLRD
    epochs_partial=20,
    unfreeze_last_n=-1,
    lr_partial=2e-5,
    use_llrd=True,
    llrd_decay=0.85,
    # Pipeline
    use_ema=True,
    ema_decay=0.9999,
    use_calibration=True,
    calibration_method="domain_aware",
    soup_strategy="none",
    tta_eval="light",
    tta_infer="auto",
    # Augmentation
    use_coarse_dropout=True,
    # Infrastructure
    torch_compile=False,
    gradient_checkpointing=False,  # A6000 48GB has enough VRAM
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
        raise ValueError(
            f"Experiment '{name}' already exists. "
            f"Use replace() to modify instead."
        )
    
    EXPERIMENTS[name] = config


