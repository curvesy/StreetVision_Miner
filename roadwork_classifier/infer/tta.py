"""
Test-Time Augmentation (TTA) for classification.

2026 best practices:
- Multi-scale testing [0.8, 1.0, 1.2] for scale invariance
- Horizontal flip (proven effective in all competition winners)
- Geometric mean aggregation (better than arithmetic for probabilities)
- Resolution snapping to patch stride multiples (critical for ViT)
- Uncertainty-triggered adaptive TTA (cost-saving: only run on uncertain samples)

References:
- TTA improves DSC from 0.8030 to 0.8181 (HF-EdgeFormer, 2026)
- Multi-scale + flip is standard in BEVFormer++, segmentation competitions
"""

from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


@dataclass
class TTAConfig:
    """Configuration for Test-Time Augmentation.
    
    Args:
        scales: List of scale factors (e.g., [0.8, 1.0, 1.2])
        hflip: Whether to apply horizontal flip
        vflip: Whether to apply vertical flip (usually False for road scenes)
        max_views: Maximum number of augmented views (for memory safety)
        reduction: How to aggregate predictions ("mean", "gmean", "max")
        min_resolution_step: Snap sizes to multiples of this (16 for ViT)
    """
    scales: List[float] = None
    hflip: bool = True
    vflip: bool = False
    max_views: int = 20
    reduction: str = "gmean"  # Geometric mean works better for probabilities
    min_resolution_step: int = 16  # ViT patch stride
    
    def __post_init__(self):
        if self.scales is None:
            # Default: light TTA (2 views)
            self.scales = [1.0]


class ClassificationTTA:
    """Test-Time Augmentation for image classification.
    
    Generates multiple augmented views of input image, runs inference
    on each, and aggregates predictions.
    
    Example:
        >>> config = TTAConfig(scales=[0.8, 1.0, 1.2], hflip=True)
        >>> tta = ClassificationTTA(config)
        >>> avg_logits, meta = tta.predict(model, pixel_values)
    """
    
    def __init__(self, config: TTAConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def _snap_size(self, size: int) -> int:
        """Snap size to multiple of patch stride.
        
        Critical for ViT models to avoid patch misalignment.
        """
        step = self.config.min_resolution_step
        return ((size + step - 1) // step) * step
    
    def _generate_views(
        self,
        pixel_values: torch.Tensor,
    ) -> List[Tuple[torch.Tensor, callable]]:
        """Generate augmented views of input image.
        
        Returns list of (augmented_tensor, deaugment_fn) tuples.
        For classification, deaugment_fn is identity (no spatial undo needed).
        """
        views = []
        B, C, H, W = pixel_values.shape
        
        # Original scale
        base_sizes = []
        for scale in self.config.scales:
            new_h = self._snap_size(int(H * scale))
            new_w = self._snap_size(int(W * scale))
            base_sizes.append((new_h, new_w))
        
        for size_h, size_w in base_sizes:
            # Resize to target size
            if size_h != H or size_w != W:
                resized = F.interpolate(
                    pixel_values,
                    size=(size_h, size_w),
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                resized = pixel_values
            
            # Original orientation
            views.append((resized, lambda x: x))
            
            # Horizontal flip
            if self.config.hflip:
                flipped = torch.flip(resized, dims=[3])  # Flip width dimension
                views.append((flipped, lambda x: x))
            
            # Vertical flip (rarely used for road scenes)
            if self.config.vflip:
                vflipped = torch.flip(resized, dims=[2])  # Flip height dimension
                views.append((vflipped, lambda x: x))
        
        # Safety check
        if len(views) > self.config.max_views:
            views = views[:self.config.max_views]
        
        return views
    
    def _aggregate(self, logits: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """Aggregate predictions from multiple views.
        
        Args:
            logits: [N_views, B, C] tensor of logits
            
        Returns:
            (aggregated_logits, metadata)
        """
        reduction = self.config.reduction
        
        if reduction == "mean":
            # Arithmetic mean of logits
            agg_logits = logits.mean(dim=0)
        
        elif reduction == "gmean":
            # Geometric mean of probabilities (better calibrated)
            probs = F.softmax(logits, dim=-1)  # [N_views, B, C]
            log_probs = torch.log(probs.clamp(min=1e-10))
            avg_log_probs = log_probs.mean(dim=0)  # [B, C]
            agg_probs = torch.exp(avg_log_probs)
            agg_probs = agg_probs / agg_probs.sum(dim=-1, keepdim=True)
            
            # Convert back to logits
            agg_logits = torch.log(agg_probs.clamp(min=1e-10))
        
        elif reduction == "max":
            # Max pooling (most confident)
            probs = F.softmax(logits, dim=-1)
            max_probs, _ = probs.max(dim=0)
            agg_logits = torch.log(max_probs.clamp(min=1e-10))
        
        else:
            raise ValueError(f"Unknown reduction: {reduction}")
        
        # Compute uncertainty statistics
        probs = F.softmax(logits, dim=-1)  # [N_views, B, C]
        mean_probs = probs.mean(dim=0)  # [B, C]
        var_probs = probs.var(dim=0)    # [B, C]
        
        metadata = {
            "num_views": logits.shape[0],
            "probs": mean_probs,  # [B, C]
            "uncertainty": var_probs.sum(dim=-1),  # [B] total variance
            "view_probs": probs,  # [N_views, B, C]
        }
        
        return agg_logits, metadata
    
    def predict(
        self,
        model: torch.nn.Module,
        pixel_values: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict]:
        """Run TTA inference on input image.
        
        Args:
            model: PyTorch model
            pixel_values: [B, C, H, W] tensor
            
        Returns:
            (aggregated_logits, metadata)
            metadata contains num_views, probs, uncertainty, view_probs
        """
        model.eval()
        device = next(model.parameters()).device
        pixel_values = pixel_values.to(device)
        
        # Generate augmented views
        views = self._generate_views(pixel_values)
        
        # Run inference on each view
        all_logits = []
        with torch.no_grad():
            for aug_img, _ in views:
                outputs = model(aug_img)
                
                # Extract logits
                if isinstance(outputs, dict):
                    logits = outputs["logits"]
                else:
                    logits = outputs.logits
                
                all_logits.append(logits)
        
        # Stack and aggregate
        stacked_logits = torch.stack(all_logits, dim=0)  # [N_views, B, C]
        agg_logits, metadata = self._aggregate(stacked_logits)
        
        return agg_logits, metadata
    
    def should_trigger_tta(
        self,
        prob: float,
        threshold: float = 0.15,
    ) -> bool:
        """Determine if TTA should be triggered based on uncertainty.
        
        2026 adaptive TTA: Only run TTA on uncertain samples.
        Uncertainty = distance from decision boundary (0.5).
        
        Args:
            prob: Raw probability (positive class)
            threshold: Uncertainty threshold (default 0.15)
                      If |prob - 0.5| < threshold, trigger TTA
            
        Returns:
            True if TTA should be triggered
        """
        distance_from_boundary = abs(prob - 0.5)
        return distance_from_boundary < threshold


def create_tta_policy(policy_name: str) -> TTAConfig:
    """Create TTA configuration from policy name.
    
    Args:
        policy_name: One of "off", "light", "full", "adaptive"
        
    Returns:
        TTAConfig
    """
    if policy_name == "off":
        return TTAConfig(scales=[1.0], hflip=False)
    
    elif policy_name == "light":
        # Validator-matched: orig + hflip + vflip = 4 views
        return TTAConfig(scales=[1.0], hflip=True, vflip=True)
    
    elif policy_name == "full":
        # Multi-scale + hflip (6 views)
        return TTAConfig(scales=[0.8, 1.0, 1.2], hflip=True)
    
    elif policy_name == "adaptive":
        # Light by default, but with threshold for triggering full
        return TTAConfig(scales=[1.0], hflip=True)
    
    else:
        raise ValueError(f"Unknown TTA policy: {policy_name}")
