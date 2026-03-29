"""
Data collators with CutMix and MixUp augmentation.

These collators are used by the DataLoader to combine samples into batches.
They apply CutMix/MixUp mixing after the standard collation, producing
soft labels that the loss function must handle appropriately.

Important:
    When mixing is active, labels become float32 soft labels [B, 2]
    instead of int64 hard labels [B]. The loss function must handle this
    via the soft label path: -(labels * log_softmax(logits)).sum(-1)
    
    Do NOT use F.binary_cross_entropy_with_logits - it's for single-label
    binary, not 2-class soft targets.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Union

import numpy as np
import torch

if TYPE_CHECKING:
    pass


class CutMixMixUpCollator:
    """Collator that applies CutMix or MixUp augmentation.
    
    Mixes images within a batch and produces soft labels proportional
    to the mixing ratio.
    
    Args:
        mixing_mode: "none" | "mixup" | "cutmix" | "both"
        alpha: Beta distribution parameter (lower = less extreme mixing)
        p: Probability of applying mixing to each batch
        num_classes: Number of classes for soft label encoding
        
    Example:
        >>> collator = CutMixMixUpCollator(mixing_mode="cutmix", alpha=0.2)
        >>> batch = collator(samples)  # samples is list of dicts
        >>> # batch["labels"] is now float32 [B, 2] soft labels
    """
    
    def __init__(
        self,
        mixing_mode: Literal["none", "mixup", "cutmix", "both"] = "none",
        alpha: float = 0.2,
        p: float = 0.5,
        num_classes: int = 2,
    ):
        self.mixing_mode = mixing_mode
        self.alpha = alpha
        self.p = p
        self.num_classes = num_classes
        self.training = True  # Set to False during eval to skip mixing

        if mixing_mode not in ("none", "mixup", "cutmix", "both"):
            raise ValueError(f"Invalid mixing_mode: {mixing_mode}")
    
    def __call__(
        self,
        batch: list[dict[str, torch.Tensor]]
    ) -> dict[str, torch.Tensor]:
        """Apply mixing augmentation to a batch.
        
        Args:
            batch: List of sample dicts with "pixel_values" and "label"
            
        Returns:
            Batch dict with mixed images and soft labels
        """
        # Standard collation - stack tensors
        pixel_values = torch.stack([x["pixel_values"] for x in batch])
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        
        # Skip mixing during eval or if disabled or random check fails
        if not self.training or self.mixing_mode == "none" or np.random.rand() > self.p:
            return {"pixel_values": pixel_values, "labels": labels}
        
        # Select mixing type
        if self.mixing_mode == "both":
            # Randomly choose per batch
            mode = "mixup" if np.random.rand() < 0.5 else "cutmix"
        else:
            mode = self.mixing_mode
        
        # Apply selected mixing
        if mode == "mixup":
            return self._mixup(pixel_values, labels)
        else:  # cutmix
            return self._cutmix(pixel_values, labels)
    
    def _mixup(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Apply MixUp augmentation.
        
        Mixes images by linear interpolation:
            mixed = lambda * image1 + (1 - lambda) * image2
        
        Args:
            images: Image tensor [B, C, H, W]
            labels: Label tensor [B] (int)
            
        Returns:
            Dict with mixed images and soft labels [B, num_classes]
        """
        batch_size = len(images)
        
        # Sample mixing coefficient from Beta distribution
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Shuffle indices for pairing
        indices = torch.randperm(batch_size)
        
        # Mix images
        mixed_images = lam * images + (1 - lam) * images[indices]
        
        # Create soft labels [B, num_classes]
        # Use += to handle case where both samples have same label
        soft_labels = torch.zeros(batch_size, self.num_classes)
        soft_labels[range(batch_size), labels] += lam
        soft_labels[range(batch_size), labels[indices]] += (1 - lam)
        
        return {
            "pixel_values": mixed_images,
            "labels": soft_labels,  # Now float32 [B, 2]
        }
    
    def _cutmix(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Apply CutMix augmentation.
        
        Mixes images by cutting and pasting patches:
            mixed[:, :, y1:y2, x1:x2] = images[indices, :, y1:y2, x1:x2]
        
        Args:
            images: Image tensor [B, C, H, W]
            labels: Label tensor [B] (int)
            
        Returns:
            Dict with mixed images and soft labels [B, num_classes]
        """
        batch_size, channels, height, width = images.shape
        
        # Sample mixing coefficient
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Shuffle indices
        indices = torch.randperm(batch_size)
        
        # Calculate bounding box
        cut_ratio = np.sqrt(1 - lam)
        cut_h = int(height * cut_ratio)
        cut_w = int(width * cut_ratio)
        
        # Random center point
        cy = np.random.randint(height)
        cx = np.random.randint(width)
        
        # Calculate box coordinates
        y1 = max(0, cy - cut_h // 2)
        y2 = min(height, cy + cut_h // 2)
        x1 = max(0, cx - cut_w // 2)
        x2 = min(width, cx + cut_w // 2)
        
        # Create mixed images
        mixed_images = images.clone()
        mixed_images[:, :, y1:y2, x1:x2] = images[indices, :, y1:y2, x1:x2]
        
        # Adjust lambda based on actual area ratio
        area_ratio = (y2 - y1) * (x2 - x1) / (height * width)
        lam_adjusted = 1 - area_ratio
        
        # Create soft labels [B, num_classes]
        # Use += to handle case where both samples have same label
        soft_labels = torch.zeros(batch_size, self.num_classes)
        soft_labels[range(batch_size), labels] += lam_adjusted
        soft_labels[range(batch_size), labels[indices]] += (1 - lam_adjusted)
        
        return {
            "pixel_values": mixed_images,
            "labels": soft_labels,  # Now float32 [B, 2]
        }


class StandardCollator:
    """Standard collation without mixing (hard labels).
    
    Simply stacks samples into a batch without any augmentation.
    Labels remain int64.
    
    Example:
        >>> collator = StandardCollator()
        >>> batch = collator(samples)
        >>> # batch["labels"] is int64 [B] hard labels
    """
    
    def __call__(
        self,
        batch: list[dict[str, torch.Tensor]]
    ) -> dict[str, torch.Tensor]:
        """Collate samples into a batch.
        
        Args:
            batch: List of sample dicts
            
        Returns:
            Batch dict with stacked tensors
        """
        pixel_values = torch.stack([x["pixel_values"] for x in batch])
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        
        return {
            "pixel_values": pixel_values,
            "labels": labels,
        }


def create_collator(
    mixing_mode: Literal["none", "mixup", "cutmix", "both"],
    alpha: float = 0.2,
    p: float = 0.5,
    num_classes: int = 2,
) -> Union[CutMixMixUpCollator, StandardCollator]:
    """Factory function to create appropriate collator.
    
    Args:
        mixing_mode: Type of mixing to apply
        alpha: Beta distribution parameter
        p: Probability of applying mixing
        num_classes: Number of output classes
        
    Returns:
        Collator instance
        
    Example:
        >>> collator = create_collator("cutmix", alpha=0.2)
        >>> # Use in DataLoader
        >>> loader = DataLoader(dataset, batch_size=16, collate_fn=collator)
    """
    if mixing_mode == "none":
        return StandardCollator()
    else:
        return CutMixMixUpCollator(
            mixing_mode=mixing_mode,
            alpha=alpha,
            p=p,
            num_classes=num_classes,
        )
