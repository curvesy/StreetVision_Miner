"""
Image transforms using Albumentations 2.0+.

This module provides:
    - Training transforms with road-scene-safe augmentation
    - Evaluation transforms (deterministic)
    - Transform function factories for dataset.with_transform()
    
Albumentations 2.0+ Notes:
    - RandomResizedCrop takes size=(H, W) tuple, NOT height=/width=
    - CoarseDropout uses num_holes_range, hole_height_range, hole_width_range
    - fill=128 (gray) not 0 (black) to avoid artificial dark features
    - All inputs must be numpy arrays
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

import numpy as np

if TYPE_CHECKING:
    from ..config.base import TrainConfig

# Lazy imports to avoid heavy dependencies at module load time
_albumentations_available = None


def _check_albumentations():
    """Check if albumentations is installed."""
    global _albumentations_available
    if _albumentations_available is None:
        try:
            import albumentations as A
            _albumentations_available = True
        except ImportError:
            _albumentations_available = False
    return _albumentations_available


def build_train_transform(
    image_mean: tuple[float, float, float],
    image_std: tuple[float, float, float],
    size: int,
    config: TrainConfig,
) -> Any:
    """Build training transform pipeline.
    
    Args:
        image_mean: Normalization mean (from processor)
        image_std: Normalization std (from processor)
        size: Target image size (square)
        config: Training config with augmentation flags
        
    Returns:
        Albumentations Compose object
        
    Example:
        >>> transform = build_train_transform(
        ...     image_mean=(0.485, 0.456, 0.406),
        ...     image_std=(0.229, 0.224, 0.225),
        ...     size=224,
        ...     config=config
        ... )
    """
    if not _check_albumentations():
        raise ImportError(
            "albumentations is required. Install with: "
            "pip install albumentations==2.0.8"
        )
    
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    
    transforms = []
    
    # 1. Size normalization with random crop
    # Adjust scale range based on output size to avoid excessive upscaling
    crop_scale = (0.6, 1.0) if size >= 384 else (0.4, 1.0)
    transforms.append(
        A.RandomResizedCrop(
            size=(size, size),  # Must be tuple (H, W) in Albumentations 2.0+
            scale=crop_scale,
            interpolation=1,  # bilinear
        )
    )
    
    # 2. Horizontal flip (safe for road scenes)
    transforms.append(A.HorizontalFlip(p=0.5))
    
    # 3. Color augmentations
    transforms.append(
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            p=0.5,
        )
    )
    transforms.append(
        A.HueSaturationValue(
            hue_shift_limit=5,      # Small hue shift (roads are color-specific)
            sat_shift_limit=20,     # Moderate saturation
            val_shift_limit=20,     # Moderate value
            p=0.3,
        )
    )
    
    # 4. Dashcam-specific augmentations (real sensor failure modes)
    transforms.append(A.MotionBlur(blur_limit=(3, 7), p=0.25))
    transforms.append(A.ImageCompression(quality_range=(60, 95), p=0.35))
    transforms.append(
        A.RandomShadow(
            shadow_roi=(0, 0.4, 1, 1),  # shadows on lower half (road area)
            num_shadows_limit=(1, 2),
            p=0.25,
        )
    )

    # 5. Gaussian blur (optional)
    if config.use_blur:
        transforms.append(
            A.GaussianBlur(
                blur_limit=3,
                p=0.2,
            )
        )

    # 6. Grayscale (prevents color-only shortcuts)
    transforms.append(A.ToGray(p=0.08))

    # 7. Coarse dropout (optional, gray fill)
    # fill=128 (gray) not 0 (black) - black creates artificial dark features
    if config.use_coarse_dropout:
        transforms.append(
            A.CoarseDropout(
                num_holes_range=(1, 8),
                hole_height_range=(0.05, 0.1),
                hole_width_range=(0.05, 0.1),
                fill=128,  # Gray fill
                p=0.1,
            )
        )
    
    # 8. Normalization and tensor conversion
    transforms.append(A.Normalize(mean=image_mean, std=image_std))
    transforms.append(ToTensorV2())
    
    return A.Compose(transforms)


def build_eval_transform(
    image_mean: tuple[float, float, float],
    image_std: tuple[float, float, float],
    size: int,
) -> Any:
    """Build evaluation transform pipeline (deterministic).
    
    Args:
        image_mean: Normalization mean (from processor)
        image_std: Normalization std (from processor)
        size: Target image size
        
    Returns:
        Albumentations Compose object
    """
    if not _check_albumentations():
        raise ImportError(
            "albumentations is required. Install with: "
            "pip install albumentations==2.0.8"
        )
    
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    
    return A.Compose([
        A.SmallestMaxSize(max_size=size),
        A.CenterCrop(height=size, width=size),
        A.Normalize(mean=image_mean, std=image_std),
        ToTensorV2(),
    ])


def make_transform_fn(
    transform: Any,
    split: str = "train"
) -> Callable[[dict], dict]:
    """Create transform function compatible with dataset.with_transform().
    
    This factory returns a function that can be passed to HF datasets
    .with_transform() for lazy on-the-fly augmentation.
    
    Args:
        transform: Albumentations Compose object
        split: Split name (for debugging)
        
    Returns:
        Transform function for dataset.with_transform()
        
    Example:
        >>> train_transform = build_train_transform(...)
        >>> ds["train"] = ds["train"].with_transform(
        ...     make_transform_fn(train_transform, "train")
        ... )
    """
    def transform_fn(batch: dict) -> dict:
        """Apply transform to a batch of images.
        
        Args:
            batch: Batch dict with 'image' key containing PIL images
            
        Returns:
            Batch dict with 'pixel_values' key containing tensors
        """
        images = []
        
        for img in batch["image"]:
            # Convert PIL to RGB numpy array
            rgb = img.convert("RGB")
            img_array = np.array(rgb)
            
            # Apply albumentations transform
            augmented = transform(image=img_array)
            images.append(augmented["image"])
        
        # Stack into batch tensor
        batch["pixel_values"] = images
        
        # Remove original image to save memory
        del batch["image"]
        
        return batch
    
    return transform_fn


def make_tta_transform_fn(
    base_transform: Any,
    tta_transform: Any,
) -> Callable[[dict], dict]:
    """Create transform function for Test-Time Augmentation.
    
    Returns multiple augmented versions of each image for TTA.
    
    Args:
        base_transform: Base eval transform
        tta_transform: TTA augmentation transform
        
    Returns:
        Transform function returning multiple views
    """
    def transform_fn(batch: dict) -> dict:
        """Apply both base and TTA transforms."""
        original_images = []
        tta_images = []
        
        for img in batch["image"]:
            rgb = img.convert("RGB")
            img_array = np.array(rgb)
            
            # Base transform
            base = base_transform(image=img_array)
            original_images.append(base["image"])
            
            # TTA transform
            tta = tta_transform(image=img_array)
            tta_images.append(tta["image"])
        
        batch["pixel_values"] = original_images
        batch["pixel_values_tta"] = tta_images
        del batch["image"]
        
        return batch
    
    return transform_fn


def get_transform_summary(transform: Any) -> dict[str, Any]:
    """Get human-readable summary of transform pipeline.
    
    Args:
        transform: Albumentations Compose object
        
    Returns:
        Dictionary with transform information
    """
    if not hasattr(transform, "transforms"):
        return {"error": "Not an albumentations transform"}
    
    info = {
        "num_transforms": len(transform.transforms),
        "transforms": [],
    }
    
    for t in transform.transforms:
        t_info = {
            "name": t.__class__.__name__,
            "p": getattr(t, "p", 1.0),
        }
        
        # Add relevant parameters
        if hasattr(t, "size"):
            t_info["size"] = t.size
        if hasattr(t, "scale"):
            t_info["scale"] = t.scale
        if hasattr(t, "brightness_limit"):
            t_info["brightness_limit"] = t.brightness_limit
        if hasattr(t, "contrast_limit"):
            t_info["contrast_limit"] = t.contrast_limit
        
        info["transforms"].append(t_info)
    
    return info
