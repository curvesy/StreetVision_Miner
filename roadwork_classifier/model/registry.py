"""
Model registry for building backbone + processor pairs.

This module provides a unified interface for instantiating different
backbone architectures (DINOv3, C-RADIOv4) with their respective processors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

if TYPE_CHECKING:
    from transformers import AutoImageProcessor
    import torch.nn as nn
    from ..config.base import TrainConfig


def build_model(config: TrainConfig) -> Tuple[AutoImageProcessor, nn.Module]:
    """Build model + processor based on backbone_type in config.

        This is the main entry point for model instantiation. It dispatches
    to the appropriate builder based on config.backbone_type.

        Args:
            config: Training configuration with backbone_type and model_name

        Returns:
            Tuple of (processor, model)

        Raises:
            ValueError: If backbone_type is not recognized

        Example:
            >>> from roadwork_classifier.config import get_experiment
            >>> from roadwork_classifier.model import build_model
            >>>
            >>> config = get_experiment("dinov3_lora_baseline")
            >>> processor, model = build_model(config)
            >>> inputs = processor(images=[image], return_tensors="pt")
            >>> outputs = model(**inputs)
    """
    if config.backbone_type == "dinov3":
        from .dinov3 import build_dinov3

        return build_dinov3(config)

    elif config.backbone_type == "cradiov4":
        from .cradiov4 import build_cradiov4

        return build_cradiov4(config)

    elif config.backbone_type == "siglip2":
        from .siglip2 import build_siglip2

        return build_siglip2(config)

    else:
        raise ValueError(f"Unknown backbone_type: '{config.backbone_type}'. Supported: 'dinov3', 'cradiov4', 'siglip2'")
