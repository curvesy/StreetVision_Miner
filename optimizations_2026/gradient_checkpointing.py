"""Gradient Checkpointing (40% VRAM savings, 20% slower)

Allows training with larger batch sizes by trading compute for memory.
"""

import torch
from loguru import logger


def enable_gradient_checkpointing(model):
    """Enable gradient checkpointing for supported models.

    Args:
        model: PyTorch model

    Returns:
        Model with gradient checkpointing enabled
    """
    # Try transformer-specific checkpointing first
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()
        logger.info("✓ Gradient checkpointing enabled (transformer)")
        return model

    # Try generic checkpointing for ViT/DeiT models
    if hasattr(model, 'backbone') and hasattr(model.backbone, 'gradient_checkpointing_enable'):
        model.backbone.gradient_checkpointing_enable()
        logger.info("✓ Gradient checkpointing enabled (backbone)")
        return model

    # Manual checkpointing for custom models
    if hasattr(model, 'enable_gradient_checkpointing'):
        model.enable_gradient_checkpointing()
        logger.info("✓ Gradient checkpointing enabled (custom)")
        return model

    logger.warning("⚠️  Gradient checkpointing not supported for this model")
    return model
