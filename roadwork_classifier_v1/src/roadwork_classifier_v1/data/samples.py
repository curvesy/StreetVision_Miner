"""Sample conversion and transform attachment."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


def image_to_numpy(image: Any) -> np.ndarray:
    """Convert common HF/PIL/imagefolder image objects to RGB numpy."""
    if isinstance(image, (str, Path)):
        from PIL import Image

        with Image.open(image) as pil:
            return np.asarray(pil.convert("RGB"))
    if hasattr(image, "convert"):
        return np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return arr


def make_transform_fn(
    transform: Callable,
    image_column: str = "image",
    label_column: str = "label",
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Create a HF Dataset `with_transform` compatible function."""

    def _apply(example: dict[str, Any]) -> dict[str, Any]:
        image = example.get(image_column, example.get("image"))
        if image is None:
            raise KeyError(f"Missing image column '{image_column}'")
        label = example.get(label_column, example.get("label"))

        if isinstance(image, list):
            example["pixel_values"] = [transform(image=image_to_numpy(item))["image"] for item in image]
            example["label"] = [int(item) for item in label]
            return example

        transformed = transform(image=image_to_numpy(image))
        example["pixel_values"] = transformed["image"]
        example["label"] = int(label)
        return example

    return _apply


def attach_transforms(ds, train_transform: Callable, eval_transform: Callable, image_column: str, label_column: str):
    """Attach train/eval transforms to a DatasetDict."""
    out = {}
    for split, split_ds in ds.items():
        transform = train_transform if split == "train" else eval_transform
        out[split] = split_ds.with_transform(make_transform_fn(transform, image_column, label_column))
    return out
