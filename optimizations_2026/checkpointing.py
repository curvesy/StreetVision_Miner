"""Atomic Checkpoint Saving (Prevents Corruption)

Uses temporary files + atomic rename to ensure checkpoints are never corrupted
even if training crashes during save.
"""

import torch
import tempfile
import shutil
from pathlib import Path
from loguru import logger
from typing import Any, Dict, Optional


def atomic_save(state_dict: Dict[str, Any], path: str):
    """Atomically save checkpoint to prevent corruption.

    Args:
        state_dict: Model state dict or full checkpoint dict
        path: Output path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Save to temporary file
    with tempfile.NamedTemporaryFile(delete=False, dir=path.parent, suffix='.tmp') as tmp:
        torch.save(state_dict, tmp.name)
        tmp_path = tmp.name

    # Atomic rename (only crashes after this point are safe)
    shutil.move(tmp_path, path)
    logger.debug(f"✓ Checkpoint saved atomically: {path}")


def load_checkpoint(path: str, map_location: str = 'cpu') -> Dict[str, Any]:
    """Load checkpoint with error handling.

    Args:
        path: Checkpoint path
        map_location: Device to load to

    Returns:
        Loaded checkpoint dict
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        checkpoint = torch.load(path, map_location=map_location)
        logger.info(f"✓ Checkpoint loaded: {path}")
        return checkpoint
    except Exception as e:
        logger.error(f"❌ Failed to load checkpoint {path}: {e}")
        raise


def save_checkpoint_with_metadata(
    model,
    optimizer,
    epoch: int,
    best_metric: float,
    save_path: str,
    extra_state: Optional[Dict] = None,
):
    """Save full checkpoint with metadata.

    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        best_metric: Best metric value
        save_path: Output path
        extra_state: Extra state to save
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_metric': best_metric,
    }

    if extra_state:
        checkpoint.update(extra_state)

    atomic_save(checkpoint, save_path)
