"""
C-RADIOv4-H wrapper for baseline comparison.

This module wraps the existing C-RADIOv4-H implementation to provide
the same interface as DINOv3Classifier.

Note: This is a placeholder wrapper. Adapt to match your existing
cradiov4_classifier.py interface.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch.nn as nn

if TYPE_CHECKING:
    from ..config.base import TrainConfig


class CRADIOv4Wrapper(nn.Module):
    """Wrapper for C-RADIOv4-H to provide unified interface.
    
    This wrapper adapts the C-RADIOv4-H model to have the same
    interface as DINOv3Classifier for fair comparison.
    
    Args:
        config: Training configuration
        base_model: The underlying C-RADIOv4 model
        
    Example:
        >>> config = TrainConfig(backbone_type="cradiov4")
        >>> _, model = build_cradiov4(config)
        >>> outputs = model(pixel_values=torch.randn(2, 3, 432, 432))
    """
    
    def __init__(self, config: TrainConfig, base_model: nn.Module):
        super().__init__()
        self.config = config
        self.backbone = base_model
        
        # C-RADIO typically has its own head, but we expose backbone
        # for consistency with DINOv3 interface
        if hasattr(base_model, 'backbone'):
            self.backbone = base_model.backbone
    
    def forward(self, pixel_values: torch.Tensor, labels=None):
        """Forward pass delegating to backbone."""
        # Delegate to wrapped model
        return self.backbone(pixel_values=pixel_values, labels=labels)


def build_cradiov4(config: TrainConfig) -> tuple[None, nn.Module]:
    """Build C-RADIOv4-H model.
    
    NOTE: This is a placeholder. Adapt to your existing C-RADIOv4
    implementation. The key requirement is returning (processor, model)
    where model(pixel_values) -> logits.
    
    Args:
        config: Training configuration
        
    Returns:
        Tuple of (processor, model). Processor is None because C-RADIO
        typically has its own preprocessing.
    """
    # Try to import existing implementation
    try:
        import sys
        from pathlib import Path
        
        # Add project root to path to find existing implementation
        project_root = Path(__file__).parent.parent.parent
        sys.path.insert(0, str(project_root))
        
        # Import your existing C-RADIO classifier
        from cradiov4_classifier import CRADIOv4Classifier
        
        model = CRADIOv4Classifier(num_classes=config.num_labels)
        
        # C-RADIO has its own preprocessing
        processor = None
        
        return processor, model
        
    except ImportError as e:
        raise ImportError(
            f"Could not import C-RADIOv4 classifier: {e}. "
            f"Please ensure cradiov4_classifier.py exists in project root "
            f"or update this wrapper to match your implementation."
        )


# Optional: Direct C-RADIO implementation if no existing file
class CRADIOv4ClassifierDirect(nn.Module):
    """Direct C-RADIOv4-H implementation (fallback).
    
    This is a simplified implementation for when the existing
    C-RADIO classifier is not available.
    """
    
    def __init__(self, config: TrainConfig):
        super().__init__()
        
        # Load C-RADIO from HuggingFace
        from transformers import AutoModel
        
        self.backbone = AutoModel.from_pretrained(
            "nvidia/C-RADIOv4-H",
            trust_remote_code=True,
        )
        
        # Add classification head
        hidden_size = 1280  # C-RADIOv4-H hidden size
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(p=config.head_dropout),
            nn.Linear(hidden_size, config.num_labels),
        )
    
    def forward(self, pixel_values, labels=None):
        """Forward pass."""
        import torch
        from transformers.modeling_outputs import SequenceClassifierOutput
        
        outputs = self.backbone(pixel_values=pixel_values)
        
        # Get CLS token or pooled output
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        else:
            pooled = outputs.last_hidden_state[:, 0]
        
        logits = self.classifier(pooled)
        
        return SequenceClassifierOutput(logits=logits)
