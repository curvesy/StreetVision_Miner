"""
Roadwork Classifier Configuration System

A professional-grade configuration module using dataclasses with runtime validation.
Designed for reproducible ML experiments with hierarchical, type-safe configs.

Example:
    >>> from roadwork_classifier.config import get_experiment
    >>> config = get_experiment("dinov3_lora_baseline")
    >>> print(config.model_name)
    'facebook/dinov3-vitl16-pretrain-lvd1689m'
"""

from .base import TrainConfig
from .backbones import DINOV3_L16, DINOV3_B16, CRADIOV4_H
from .experiments import EXPERIMENTS, get_experiment, list_experiments
from .utils import load_config_from_json, save_config_to_json

__all__ = [
    "TrainConfig",
    "DINOV3_L16",
    "DINOV3_B16", 
    "CRADIOV4_H",
    "EXPERIMENTS",
    "get_experiment",
    "list_experiments",
    "load_config_from_json",
    "save_config_to_json",
]

__version__ = "1.0.0"
