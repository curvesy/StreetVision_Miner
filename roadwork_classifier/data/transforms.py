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

# Backbone-aware normalization parameters
NORM_PARAMS: dict[str, dict[str, tuple[float, ...]]] = {
    "siglip2": {"mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)},
    "dinov3": {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
    "cradiov4": {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
}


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
        raise ImportError("albumentations is required. Install with: pip install albumentations==2.0.8")

    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    crop_scale_min = getattr(config, "crop_scale_min", 0.65)
    use_heavy_aug = getattr(config, "use_heavy_aug", False)
    height, width = _target_hw(size, config)

    transforms = []

    # ── RING 1: Validator-match (always on) ──────────────────────────
    # NATIX validator applies these exact transforms at inference.
    # Model MUST be trained on all of them or it will fail on augmented images.
    transforms.append(
        A.RandomResizedCrop(
            size=(height, width),
            scale=(crop_scale_min, 1.0),
            interpolation=4,  # LANCZOS — matches eval resize for consistent sharpness
        )
    )
    transforms.append(A.HorizontalFlip(p=0.5))
    # VerticalFlip: NATIX validator applies this — DINOv3 must train on it.
    # SigLIP2: skip — MAP head is spatial-sensitive; dashcam has fixed orientation.
    is_siglip2 = getattr(config, "backbone_type", "dinov3") == "siglip2"
    if not is_siglip2:
        transforms.append(A.VerticalFlip(p=0.3))  # validator: RandomVerticalFlip
    transforms.append(A.Rotate(limit=20, p=0.4))  # validator: RandomRotation (±16.88°)

    # ── RING 2: Dashcam domain robustness (always on) ────────────────
    # JPEG compression is critical — all dashcam images go through JPEG encode.
    # ICLR 2025: up to +20.9% on fine-grained classification.
    transforms.append(A.ImageCompression(quality_range=(65, 95), p=0.3))
    transforms.append(
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5,
        )
    )
    transforms.append(
        A.HueSaturationValue(
            hue_shift_limit=5,
            sat_shift_limit=15,
            val_shift_limit=15,
            p=0.3,
        )
    )

    if config.use_blur:
        transforms.append(A.GaussianBlur(blur_limit=3, p=0.15))

    # ── RING 3: Heavy aug gate (enable after 97%+ confirmed) ────────
    # Adds spurious correlation prevention + domain generalization.
    if use_heavy_aug:
        transforms.append(A.MotionBlur(blur_limit=(3, 7), p=0.2))
        transforms.append(
            A.RandomShadow(
                shadow_roi=(0, 0.4, 1, 1),
                num_shadows_limit=(1, 2),
                p=0.2,
            )
        )
        transforms.append(
            A.CoarseDropout(  # spurious correlation break (larger patches)
                num_holes_range=(2, 8),
                hole_height_range=(0.05, 0.12),
                hole_width_range=(0.05, 0.12),
                fill=128,  # gray, not black — avoids artificial features
                p=0.2,
            )
        )
        transforms.append(
            A.GridDistortion(  # breaks spatial spurious correlations
                num_steps=5,
                distort_limit=0.2,
                p=0.15,
            )
        )
        transforms.append(
            A.RandomFog(  # color-invariance, anti-spurious (March 2026)
                fog_coef_range=(0.1, 0.25),
                alpha_coef=0.1,
                p=0.1,
            )
        )
        transforms.append(A.ToGray(p=0.05))

    # ── Normalize + tensor ───────────────────────────────────────────
    transforms.append(A.Normalize(mean=image_mean, std=image_std))
    transforms.append(ToTensorV2())

    return A.Compose(transforms)


def build_eval_transform(
    image_mean: tuple[float, float, float],
    image_std: tuple[float, float, float],
    size: int,
    config: "TrainConfig | None" = None,
) -> Any:
    """Build evaluation transform pipeline (deterministic).

    Args:
        image_mean: Normalization mean (from processor)
        image_std: Normalization std (from processor)
        size: Target image size
        config: Optional TrainConfig — used to select backbone-appropriate resize strategy

    Returns:
        Albumentations Compose object
    """
    if not _check_albumentations():
        raise ImportError("albumentations is required. Install with: pip install albumentations==2.0.8")

    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    is_siglip2 = getattr(config, "backbone_type", "dinov3") == "siglip2" if config else False
    height, width = _target_hw(size, config)

    if is_siglip2:
        # SigLIP2 was pretrained with direct square resize — no cropping.
        # SmallestMaxSize+CenterCrop discards 30-40% of 16:9 dashcam footage.
        resize_ops = [A.Resize(height=height, width=width, interpolation=4)]  # LANCZOS
    elif config and getattr(config, "aspect_preserve", False):
        resize_ops = [A.Resize(height=height, width=width, interpolation=4)]
    else:
        # DINOv3/C-RADIO: SmallestMaxSize+CenterCrop preserves aspect ratio
        resize_ops = [
            A.SmallestMaxSize(max_size=size),
            A.CenterCrop(height=height, width=width),
        ]

    return A.Compose(
        [
            *resize_ops,
            A.Normalize(mean=image_mean, std=image_std),
            ToTensorV2(),
        ]
    )


def _target_hw(size: int, config: "TrainConfig | None") -> tuple[int, int]:
    if not config or not getattr(config, "aspect_preserve", False):
        return size, size
    width = getattr(config, "image_width", None)
    if width is None:
        width = max(16, round((size * 16 / 9) / 16) * 16)
    return size, int(width)


def make_transform_fn(transform: Any, split: str = "train") -> Callable[[dict], dict]:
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
