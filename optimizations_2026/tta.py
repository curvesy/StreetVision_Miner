"""Generic Test-Time Augmentation (TTA) utilities for 2026 stack.

This module provides lightweight, trainer-agnostic TTA for image
classification models.

Context (2020–2026 literature):
- Simple TTA (flips, rotations, multi-scale) consistently yields
  +1–3% accuracy / MCC on image tasks without retraining.[web:118][web:119][web:125]
- Recent surveys highlight TTA as a robust, plug-and-play technique
  for improving robustness and calibration under distribution shift.[web:117][web:125]
- More advanced methods (FOODS TTA, Panda, learnable TTA) layer on top of
  the same idea: generate multiple views, run the model, aggregate.[web:116][web:120][web:128]

Natix_miner already includes a FOODS TTA inference script for the full
CompleteRoadworkModel2026 pipeline. This module focuses on **generic,
reusable** TTA for classifier-style models (DINOv3/SigLIP2/CRADIOv4):
- Multi-scale resizing
- Horizontal flipping (optionally vertical)
- Simple averaging of logits or probabilities

Design goals:
- No dependency on specific model classes (works with any model(x) -> logits)
- Classification-focused (no inversion of transforms needed)
- Easy to call from inference scripts and ensemble code
- Compatible with EMA, SWA, Lookahead, SAM, BF16, torch.compile
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class TTAConfig:
    """Configuration for image classification TTA.

    Attributes:
        scales: List of scale factors for multi-scale TTA.
                e.g. [0.8, 1.0, 1.2]
        hflip: Whether to include horizontal flips.
        vflip: Whether to include vertical flips (usually False for road scenes).
        max_views: Optional cap on total number of augmented views.
        apply_softmax: If True, return probabilities instead of raw logits.
        reduction: How to aggregate across views: 'mean' (default) or 'gmean'.
    """

    scales: List[float] = None
    hflip: bool = True
    vflip: bool = False
    max_views: Optional[int] = None
    apply_softmax: bool = True
    reduction: str = "gmean"  # gmean outperforms mean on imbalanced binary tasks
    min_resolution_step: int = 16  # C-RADIO-H patch stride (432/16=27 patches ✓)

    def __post_init__(self):
        if self.scales is None:
            self.scales = [0.8, 1.0, 1.2]
        assert len(self.scales) >= 1, "At least one scale must be provided"
        assert self.reduction in {"mean", "gmean"}, f"Invalid reduction: {self.reduction}"


class ClassificationTTA:
    """Generic TTA helper for image classification.

    Usage:

        cfg = TTAConfig(scales=[0.8, 1.0, 1.2], hflip=True)
        tta = ClassificationTTA(cfg)

        with torch.no_grad():
            avg_logits, meta = tta.predict(model, images)
            probs = meta["probs"]  # [B, num_classes]

    This class is intentionally simple:
        - It does not know about datasets or loaders.
        - It assumes model(x) -> logits for each view.
        - It aggregates across views along dimension 0.
    """

    def __init__(self, cfg: Optional[TTAConfig] = None, device: Optional[torch.device] = None):
        self.cfg = cfg or TTAConfig()
        self.device = device  # Optional override; if None, infer from images

    def _snap_size(self, size: int) -> int:
        """Snap size to nearest multiple of min_resolution_step.

        C-RADIO-H (and other patch-based ViTs) require input dimensions to be
        exact multiples of the patch stride. int(H * scale) truncates and can
        produce non-multiples (e.g. int(432 * 0.8) = 345, not a multiple of 16).
        """
        step = self.cfg.min_resolution_step
        snapped = round(size / step) * step
        return max(snapped, step)

    @torch.no_grad()
    def _generate_views(self, images: torch.Tensor) -> List[torch.Tensor]:
        """Generate augmented views for a batch of images.

        Args:
            images: [B, C, H, W] input batch (already normalized).

        Returns:
            List of augmented batches [B, C, H', W'].
        """
        B, C, H, W = images.shape
        device = images.device

        # bilinear interpolate requires float — val loader may deliver raw uint8
        if images.dtype == torch.uint8:
            images = images.float() / 255.0

        views: List[torch.Tensor] = []

        for scale in self.cfg.scales:
            new_h = self._snap_size(round(H * scale))
            new_w = self._snap_size(round(W * scale))
            if new_h == H and new_w == W:
                scaled = images
            else:
                scaled = F.interpolate(
                    images,
                    size=(new_h, new_w),
                    mode="bilinear",
                    align_corners=False,
                )

            views.append(scaled)

            if self.cfg.hflip:
                views.append(torch.flip(scaled, dims=[3]))  # Horizontal flip

            if self.cfg.vflip:
                views.append(torch.flip(scaled, dims=[2]))  # Vertical flip

        # Optionally cap number of views (for speed)
        if self.cfg.max_views is not None and len(views) > self.cfg.max_views:
            views = views[: self.cfg.max_views]

        # Ensure all views are on same device
        views = [v.to(device) for v in views]
        return views

    @staticmethod
    def _logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
        """Convert logits to probabilities.

        Supports both binary logits [B] / [B,1] and multi-class [B, C].
        """
        if logits.ndim == 1 or logits.shape[-1] == 1:
            # Binary case
            probs_pos = torch.sigmoid(logits.view(-1))
            probs = torch.stack([1.0 - probs_pos, probs_pos], dim=-1)
        else:
            probs = F.softmax(logits, dim=-1)
        return probs

    def _aggregate(self, logits_list: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aggregate logits across views.

        Returns:
            avg_logits: [B, C]
            avg_probs: [B, C]
        """
        # Stack shape: [V, B, C]
        stacked = torch.stack(logits_list, dim=0)

        if self.cfg.reduction == "mean":
            avg_logits = stacked.mean(dim=0)
        else:  # geometric mean on probs
            probs_list = [self._logits_to_probs(l) for l in logits_list]
            stacked_probs = torch.stack(probs_list, dim=0)  # [V, B, C]
            # Avoid log(0)
            log_probs = torch.log(torch.clamp(stacked_probs, min=1e-8))
            avg_log_probs = log_probs.mean(dim=0)
            avg_probs = torch.exp(avg_log_probs)
            # Recover equivalent logits via logit (optional). Here we just
            # return probs and a dummy logits tensor.
            dummy_logits = torch.log(torch.clamp(avg_probs, min=1e-8))
            return dummy_logits, avg_probs

        # Convert averaged logits to probs
        avg_probs = self._logits_to_probs(avg_logits)
        return avg_logits, avg_probs

    @torch.no_grad()
    def predict(
        self,
        model: nn.Module,
        images: torch.Tensor,
        forward_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run model with TTA and aggregate predictions.

        Args:
            model: PyTorch model, takes images as first arg and returns logits.
            images: [B, C, H, W] input batch.
            forward_kwargs: Optional extra kwargs passed to model(...).

        Returns:
            avg_logits: [B, C] averaged logits.
            meta: dict with fields:
                - 'probs': [B, C] averaged probabilities
                - 'num_views': int
                - 'view_logits': Optional[List[Tensor]] (if you want to inspect)
        """
        model_was_training = model.training
        model.eval()

        device = self.device or images.device
        images = images.to(device)
        forward_kwargs = forward_kwargs or {}

        views = self._generate_views(images)
        logits_list: List[torch.Tensor] = []

        for v in views:
            torch.compiler.cudagraph_mark_step_begin()  # new CUDA Graph step per view
            out = model(v, **forward_kwargs)
            if isinstance(out, (list, tuple)):
                logits = out[0]
            else:
                logits = out

            # Normalize shape: [B, C]
            if logits.ndim == 1:
                logits = logits.view(-1, 1)
            logits_list.append(logits.clone())  # copy out of CUDA Graph buffer

        avg_logits, avg_probs = self._aggregate(logits_list)

        if model_was_training:
            model.train()

        meta = {
            "probs": avg_probs,
            "num_views": len(views),
        }

        return avg_logits, meta
