"""
Roadwork Classifier Model System

A professional-grade model module supporting:
    - DINOv3 ViT backbones with custom classification heads
    - C-RADIOv4-H baseline comparison
    - PEFT adapters (LoRA, DoRA, DeLoRA)
    - Focal Loss and ASL
    - EMA smoothing
    - Model soup (uniform and greedy)

Example:
    >>> from roadwork_classifier.config import get_experiment
    >>> from roadwork_classifier.model import build_model
    >>>
    >>> config = get_experiment("dinov3_lora_baseline")
    >>> processor, model = build_model(config)
    >>> print(model)
"""

from .registry import build_model
from .dinov3 import DINOv3Classifier, build_dinov3, freeze_backbone, unfreeze_backbone, unfreeze_last_n_blocks
from .siglip2 import SigLIP2Classifier, build_siglip2
from .cradiov4 import CRADIOv4Classifier, build_cradiov4
from .adapters import apply_adapter, save_peft_model, load_peft_model
from .losses import FocalLoss, build_loss, make_compute_loss_func
from .ema import EMACallback
from .soup import (
    uniform_soup_peft,
    greedy_soup_peft,
    load_adapter_weights,
    uniform_soup_full,
    greedy_soup_full,
    load_full_checkpoint,
)

__all__ = [
    # Registry
    "build_model",
    # DINOv3
    "DINOv3Classifier",
    "build_dinov3",
    "freeze_backbone",
    "unfreeze_backbone",
    "unfreeze_last_n_blocks",
    # SigLIP2
    "SigLIP2Classifier",
    "build_siglip2",
    # C-RADIOv4
    "CRADIOv4Classifier",
    "build_cradiov4",
    # Adapters
    "apply_adapter",
    "save_peft_model",
    "load_peft_model",
    # Losses
    "FocalLoss",
    "build_loss",
    "make_compute_loss_func",
    # EMA
    "EMACallback",
    # Soup (PEFT-aware)
    "uniform_soup_peft",
    "greedy_soup_peft",
    "load_adapter_weights",
    # Soup (full model)
    "uniform_soup_full",
    "greedy_soup_full",
    "load_full_checkpoint",
]

__version__ = "1.0.0"
