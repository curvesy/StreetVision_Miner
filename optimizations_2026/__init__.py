"""
2026 Training Optimizations Module - COMPLETE EXPORTS

Provides ALL optimizations:
- BF16 mixed precision (better than FP16 on Ampere)
- torch.compile (2x faster)
- EMA (Exponential Moving Average)
- SWA (Stochastic Weight Averaging, +1-2% MCC)
- SAM (Sharpness-Aware Minimization, +2-3% MCC)
- Lookahead optimizer (+0.5-1% MCC)
- Warm Restarts scheduler
- TTA (Test-Time Augmentation, +1-2% MCC)
- Model Soup (weight averaging, +1-2% MCC)
- Gradient checkpointing (40% VRAM savings)
- W&B + MLflow integration
- Atomic checkpoint saving
"""

# Mixed precision & compilation
from .mixed_precision import setup_bf16, BF16GradScaler
from .compile_model import compile_model_2026

# Model optimizations
from .ema import EMA as EMAHelper  # EMA class exported as EMAHelper for consistency
from .swa import SWAHelper
from .sam import SAM
from .lookahead import Lookahead

# Schedulers
from .warm_restarts import WarmRestartScheduler, WarmRestartsConfig

# Inference optimizations
from .tta import ClassificationTTA as TTA, TTAConfig

# Post-training
from .model_soup import (
    ModelSoup,
    ModelSoupConfig,
    LayerWiseSoup,
)

# Memory & infrastructure
from .gradient_checkpointing import enable_gradient_checkpointing
from .tracking import WandBMLflowLogger
from .checkpointing import atomic_save, load_checkpoint

__all__ = [
    # Mixed precision & compilation
    'setup_bf16',
    'BF16GradScaler',
    'compile_model_2026',
    # Model optimizations
    'EMAHelper',
    'SWAHelper',
    'SAM',
    'Lookahead',
    # Schedulers
    'WarmRestartScheduler',
    'WarmRestartsConfig',
    # Inference optimizations
    'TTA',
    'TTAConfig',
    # Post-training
    'ModelSoup',
    'ModelSoupConfig',
    'LayerWiseSoup',
    # Memory & infrastructure
    'enable_gradient_checkpointing',
    'WandBMLflowLogger',
    'atomic_save',
    'load_checkpoint',
]
