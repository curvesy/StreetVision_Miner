"""Albumentations 2.x transforms for C-RADIO."""

from __future__ import annotations

from typing import Any


def build_train_transform(height: int = 512, width: int = 512, crop_scale_min: float = 0.72, heavy: bool = False) -> Any:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    ops: list[Any] = [
        A.RandomResizedCrop(size=(height, width), scale=(crop_scale_min, 1.0), interpolation=4, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.ImageCompression(quality_range=(65, 95), p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=15, val_shift_limit=15, p=0.3),
        A.GaussianBlur(blur_limit=3, p=0.15),
    ]
    if heavy:
        ops.extend(
            [
                A.MotionBlur(blur_limit=(3, 7), p=0.2),
                A.RandomShadow(shadow_roi=(0, 0.4, 1, 1), num_shadows_limit=(1, 2), p=0.2),
                A.CoarseDropout(
                    num_holes_range=(2, 8),
                    hole_height_range=(0.05, 0.12),
                    hole_width_range=(0.05, 0.12),
                    fill=128,
                    p=0.2,
                ),
            ]
        )
    ops.extend([A.Normalize(mean=(0, 0, 0), std=(1, 1, 1)), ToTensorV2()])
    return A.Compose(ops)


def build_eval_transform(height: int = 512, width: int = 512) -> Any:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose(
        [
            A.Resize(height=height, width=width, interpolation=4, p=1.0),
            A.Normalize(mean=(0, 0, 0), std=(1, 1, 1)),
            ToTensorV2(),
        ]
    )

