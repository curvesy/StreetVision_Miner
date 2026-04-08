"""
C-RADIOv4-H classifier — Production 2026 implementation.

C-RADIOv4-H (NVIDIA, Jan 2026):
  - Agglomerative distillation of DINOv3-7B + SigLIP2-g + SAM3
  - 653M params, ViT-H/16, 32 transformer blocks
  - Summary: [B, 2560] (2 teachers × 1280 embed_dim)
  - Spatial: [B, T, D] for dense tasks

API matches DINOv3Classifier exactly:
  - forward() returns SequenceClassifierOutput(loss, logits)
  - .backbone attribute wrappable by adapters.apply_adapter()
  - freeze/unfreeze utilities for Stage 2

Preprocessing: CLIPImageProcessor with do_normalize=False
  RADIO applies internal normalization via InputConditioner.
  Do NOT apply ImageNet mean/std — that double-normalizes.
  Official preprocessor_config.json confirms: {"do_normalize": false}

Architecture (timm-style, NOT HF encoder-style):
  backbone.model.blocks[0..31] — 32 transformer blocks
  Each block: attn.qkv (fused), attn.proj, mlp.fc1, mlp.fc2
  No separate q_proj/k_proj/v_proj — single fused qkv Linear(1280, 3840)

LoRA target_modules: ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]
  "all-linear" also works but includes adaptor/conditioner layers.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
from transformers import CLIPImageProcessor, AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput

if TYPE_CHECKING:
    from ..config.base import TrainConfig

HF_REPO = "nvidia/C-RADIOv4-H"

# C-RADIOv4 LoRA targets — fused QKV + proj + MLP
# These are the actual nn.Linear names inside each transformer block.
CRADIOV4_TARGET_MODULES = ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]


class CRADIOv4Classifier(nn.Module):
    """
    C-RADIOv4-H backbone + classification head.

    Mirrors DINOv3Classifier interface for full trainer compatibility.

    Key differences from DINOv3:
    1. model(x) → (summary, spatial) instead of last_hidden_state
       summary is the pre-pooled, multi-teacher-aligned global representation
    2. summary dim = 2560 (2 summary teachers × 1280) — auto-detected
    3. No CLS token in spatial_features — summary IS the global token
    4. Preprocessing: [0,1] range, NOT ImageNet normalized
    5. 32 blocks (not 27 like DINOv3-H), timm-style .blocks (not .encoder.layers)
    """

    def __init__(self, config: TrainConfig):
        super().__init__()

        self.training_loss_fn: nn.Module | None = None  # Injected by trainer_factory

        # Load RADIO backbone
        self.backbone = AutoModel.from_pretrained(
            HF_REPO,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if getattr(config, "bf16", True) else torch.float32,
        )

        # Freeze backbone by default — PEFT/Stage2 handles selective unfreeze
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Auto-detect summary dimension by running a dummy forward
        # C-RADIOv4-H has 2 summary teachers (siglip2 + dinov3) × 1280 = 2560
        img_size = getattr(config, "image_size", 512)
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size, dtype=torch.float32)
            # Move backbone to CPU for detection, then let trainer handle device
            self.backbone.float()
            summary_out, _ = self.backbone(dummy)
            self.backbone.to(torch.bfloat16 if getattr(config, "bf16", True) else torch.float32)
        summary_dim = summary_out.shape[-1]
        self._summary_dim = summary_dim
        print(f"C-RADIOv4-H summary dim: {summary_dim} (auto-detected)")

        # Classification head — input is summary [B, summary_dim]
        head_dropout = getattr(config, "head_dropout", 0.15)
        num_labels = getattr(config, "num_labels", 2)

        # 2-layer MLP head (same structure as DINOv3Classifier)
        self.classifier = nn.Sequential(
            nn.LayerNorm(summary_dim),
            nn.Linear(summary_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(p=head_dropout),
            nn.Linear(256, num_labels),
        )

        # Head always trainable
        for p in self.classifier.parameters():
            p.requires_grad = True

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Delegate to backbone (required by HF Trainer)."""
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
            )
        else:
            # timm-style: enable on the ViT model directly
            vit = _get_vit(self.backbone)
            if hasattr(vit, "set_grad_checkpointing"):
                vit.set_grad_checkpointing(True)

    def gradient_checkpointing_disable(self):
        """Delegate to backbone (required by HF Trainer)."""
        if hasattr(self.backbone, "gradient_checkpointing_disable"):
            self.backbone.gradient_checkpointing_disable()
        else:
            vit = _get_vit(self.backbone)
            if hasattr(vit, "set_grad_checkpointing"):
                vit.set_grad_checkpointing(False)

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor | None = None,
        **kwargs,
    ) -> SequenceClassifierOutput:
        """
        Args:
            pixel_values: [B, 3, H, W] — in [0,1] range (NOT ImageNet normalized).
                          CLIPImageProcessor(do_normalize=False) produces this.
        Returns:
            SequenceClassifierOutput with .loss and .logits — same as DINOv3.
        """
        # RADIO forward: returns (summary, spatial_features)
        # summary: [B, 2560] — multi-teacher-aligned global representation
        # spatial: [B, T, D] — patch tokens (unused for classification)
        summary, _spatial = self.backbone(pixel_values)

        # Cast to float32 for head stability (bfloat16 backbone → float32 head)
        pooled = summary.float()

        logits = self.classifier(pooled)

        loss = None
        if labels is not None and self.training_loss_fn is not None:
            loss = self.training_loss_fn(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)


def build_cradiov4(config: TrainConfig) -> tuple[CLIPImageProcessor, CRADIOv4Classifier]:
    """
    Build C-RADIOv4-H processor and model.

    CRITICAL: The CLIPImageProcessor for RADIO has do_normalize=False.
    It rescales pixel values to [0,1] only — RADIO normalizes internally.
    Do NOT use the DINOv3 processor or any ImageNet-normalized pipeline.

    Returns:
        processor: CLIPImageProcessor configured for C-RADIOv4
        model: CRADIOv4Classifier ready for adapters.apply_adapter()
    """
    # This loads preprocessor_config.json which has do_normalize=false
    processor = CLIPImageProcessor.from_pretrained(HF_REPO)

    # CLIPImageProcessor has do_resize=false in config. Force resize on.
    processor.do_resize = True
    processor.size = {"shortest_edge": config.image_size}
    processor.crop_size = {"height": config.image_size, "width": config.image_size}

    model = CRADIOv4Classifier(config)
    return processor, model


# =============================================================================
# Internal helpers
# =============================================================================


def _get_vit(backbone) -> nn.Module:
    """Get the timm VisionTransformer from RadioModel wrapper.

    RadioModel structure:
      backbone (RadioModel)
        .model (VisionTransformer)  ← timm ViT
          .blocks (ModuleList)      ← transformer blocks
    OR:
      backbone (PeftModel)
        .base_model.model (RadioModel)
          .model (VisionTransformer)
    """
    # Unwrap PEFT if present
    obj = backbone
    if hasattr(obj, "base_model") and hasattr(obj.base_model, "model"):
        obj = obj.base_model.model  # PeftModel → RadioModel

    # RadioModel → VisionTransformer
    if hasattr(obj, "model") and hasattr(obj.model, "blocks"):
        return obj.model

    # Direct VisionTransformer
    if hasattr(obj, "blocks"):
        return obj

    raise AttributeError(
        f"Cannot find VisionTransformer in C-RADIOv4. "
        f"Children: {[n for n, _ in obj.named_children()]}"
    )


# =============================================================================
# Freeze / Unfreeze utilities — mirrors dinov3.py interface exactly
# =============================================================================


def _get_backbone(model) -> nn.Module:
    """Get raw backbone, unwrapping PEFT and classifier if present."""
    if hasattr(model, "backbone"):
        backbone = model.backbone
    elif hasattr(model, "base_model"):
        inner = model.base_model
        if hasattr(inner, "model") and hasattr(inner.model, "backbone"):
            backbone = inner.model.backbone
        else:
            raise AttributeError("Cannot find backbone")
    else:
        raise AttributeError(f"No backbone found. Attrs: {list(model._modules.keys())}")

    # Unwrap PeftModel wrapper on backbone
    if hasattr(backbone, "base_model") and hasattr(backbone.base_model, "model"):
        return backbone.base_model.model
    return backbone


def _get_encoder_layers(backbone) -> list:
    """Find transformer block list from RADIO backbone.

    C-RADIOv4 uses timm-style: backbone.model.blocks
    (not HF-style encoder.layers)
    """
    # Direct timm VisionTransformer
    if hasattr(backbone, "blocks"):
        return list(backbone.blocks)

    # RadioModel wrapper: backbone.model.blocks
    if hasattr(backbone, "model") and hasattr(backbone.model, "blocks"):
        return list(backbone.model.blocks)

    # Search deeper
    for name, child in backbone.named_children():
        if hasattr(child, "blocks"):
            return list(child.blocks)

    raise ValueError(
        f"Cannot find encoder blocks in C-RADIOv4 backbone. "
        f"Children: {[n for n, _ in backbone.named_children()]}"
    )


def freeze_backbone(model) -> None:
    """Freeze all backbone parameters."""
    backbone = _get_backbone(model)
    for p in backbone.parameters():
        p.requires_grad = False


def unfreeze_backbone(model) -> None:
    """Unfreeze all backbone parameters."""
    backbone = _get_backbone(model)
    for p in backbone.parameters():
        p.requires_grad = True


def unfreeze_last_n_blocks(model, n: int) -> None:
    """Unfreeze last N transformer blocks. n=-1 = ALL blocks."""
    if n == 0:
        return

    freeze_backbone(model)
    backbone = _get_backbone(model)

    if n < 0:
        for p in backbone.parameters():
            p.requires_grad = True
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Unfroze ALL backbone blocks. Trainable params: {trainable:,}")
        return

    layers = _get_encoder_layers(backbone)
    total = len(layers)

    for layer in layers[-n:]:
        for p in layer.parameters():
            p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Unfroze last {n}/{total} C-RADIOv4 blocks. Trainable params: {trainable:,}")
