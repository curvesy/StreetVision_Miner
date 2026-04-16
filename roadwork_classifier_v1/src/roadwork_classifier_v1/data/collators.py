"""Batch collators with optional MixUp/CutMix."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch


class StandardCollator:
    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        return {
            "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
            "labels": torch.tensor([item.get("label", item.get("labels")) for item in batch], dtype=torch.long),
        }


class CutMixMixUpCollator(StandardCollator):
    def __init__(
        self,
        mode: Literal["none", "mixup", "cutmix", "both"] = "none",
        alpha: float = 0.2,
        p: float = 0.5,
        num_classes: int = 2,
    ) -> None:
        self.mode = mode
        self.alpha = alpha
        self.p = p
        self.num_classes = num_classes
        self.training = True

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        out = super().__call__(batch)
        if not self.training or self.mode == "none" or np.random.rand() > self.p:
            return out
        mode = "mixup" if self.mode == "both" and np.random.rand() < 0.5 else self.mode
        labels = out["labels"]
        images = out["pixel_values"]
        indices = torch.randperm(images.shape[0])
        lam = float(np.random.beta(self.alpha, self.alpha))
        soft = torch.zeros(images.shape[0], self.num_classes, dtype=torch.float32)
        if mode == "mixup":
            mixed = lam * images + (1.0 - lam) * images[indices]
            lam_adjusted = lam
        else:
            mixed = images.clone()
            _, _, height, width = images.shape
            cut = np.sqrt(1.0 - lam)
            cut_h, cut_w = int(height * cut), int(width * cut)
            cy, cx = np.random.randint(height), np.random.randint(width)
            y1, y2 = max(0, cy - cut_h // 2), min(height, cy + cut_h // 2)
            x1, x2 = max(0, cx - cut_w // 2), min(width, cx + cut_w // 2)
            mixed[:, :, y1:y2, x1:x2] = images[indices, :, y1:y2, x1:x2]
            lam_adjusted = 1.0 - ((y2 - y1) * (x2 - x1) / (height * width))
        soft[range(images.shape[0]), labels] += lam_adjusted
        soft[range(images.shape[0]), labels[indices]] += 1.0 - lam_adjusted
        return {"pixel_values": mixed, "labels": soft}

