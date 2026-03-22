"""BF16 Mixed Precision Training (2026 Standard for Ampere GPUs)

BF16 > FP16 because:
- Better numerical stability
- No loss scaling needed
- Same range as FP32
- 10-15% faster on A6000/H100
"""

import torch
from torch.cuda.amp import GradScaler, autocast
from loguru import logger


def setup_bf16(device='cuda'):
    """Setup BF16 mixed precision training.

    Args:
        device: Device to use

    Returns:
        (enabled, dtype) tuple
    """
    if device == 'cuda' and torch.cuda.is_available():
        # Check if GPU supports BF16
        device_cap = torch.cuda.get_device_capability()
        supports_bf16 = device_cap >= (8, 0)  # Ampere (A6000, A100, H100)

        if supports_bf16:
            logger.info(f"✓ BF16 enabled (GPU compute capability {device_cap})")
            return True, torch.bfloat16
        else:
            logger.warning(f"⚠️  GPU {device_cap} doesn't support BF16, using FP32")
            return False, torch.float32
    else:
        logger.warning("⚠️  CUDA not available, using FP32")
        return False, torch.float32


class BF16GradScaler:
    """Gradient scaler for BF16 (no-op since BF16 doesn't need scaling)."""

    def __init__(self):
        """BF16 doesn't need gradient scaling like FP16 does."""
        pass

    def scale(self, loss):
        """No-op scaling for BF16."""
        return loss

    def step(self, optimizer):
        """Step optimizer without unscaling."""
        optimizer.step()

    def update(self):
        """No-op update."""
        pass

    def unscale_(self, optimizer):
        """No-op unscale."""
        pass


def get_autocast_context(use_bf16=True, dtype=torch.bfloat16):
    """Get autocast context manager.

    Args:
        use_bf16: Whether to use BF16
        dtype: Data type to use

    Returns:
        Context manager for autocast
    """
    if use_bf16:
        return autocast(device_type='cuda', dtype=dtype)
    else:
        # No-op context manager
        from contextlib import nullcontext
        return nullcontext()
