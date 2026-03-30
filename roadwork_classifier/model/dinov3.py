"""
DINOv3 ViT classifier with custom head.

CRITICAL: There is NO DINOv3VitForImageClassification in transformers.
DINOv3 ViT only provides DINOv3ViTModel (backbone) and DINOv3ViTBackbone.
You MUST build a custom classifier.

This module provides:
    - DINOv3Classifier: Custom classifier with CLS/mean/cls_mean pooling
    - Builder functions for processor + model
    - Freeze/unfreeze utilities for staged training
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput

if TYPE_CHECKING:
    from ..config.base import TrainConfig


class DINOv3Classifier(nn.Module):
    """Custom DINOv3 classifier with flexible pooling strategies.

    This class wraps a DINOv3 ViT backbone and adds a classification head.
    It supports three pooling strategies:
        - "cls": Use CLS token only
        - "mean": Mean of patch tokens (excludes CLS + registers)
        - "cls_mean": Concat CLS + mean of patches

    Args:
        config: Training configuration with model_name, pooling, etc.

    Example:
        >>> from roadwork_classifier.config import TrainConfig
        >>> config = TrainConfig(model_name="facebook/dinov3-vitl16-pretrain-lvd1689m")
        >>> model = DINOv3Classifier(config)
        >>> outputs = model(pixel_values=torch.randn(2, 3, 224, 224))
        >>> print(outputs.logits.shape)  # [2, 2]
    """

    def __init__(self, config: TrainConfig):
        super().__init__()

        self.training_loss_fn: nn.Module | None = None  # Injected by trainer_factory

        self.pooling: Literal["cls", "mean", "cls_mean"] = getattr(config, "pooling", "cls")

        # Load backbone with bfloat16 for memory efficiency
        # Wire drop_path_rate from config to backbone (affects dinov3h_final, dinov3h_max_dora)
        from transformers import AutoConfig

        backbone_config = AutoConfig.from_pretrained(config.model_name)
        drop_path = getattr(config, "drop_path_rate", 0.0)
        if drop_path > 0.0 and hasattr(backbone_config, "drop_path_rate"):
            backbone_config.drop_path_rate = drop_path
        self.backbone = AutoModel.from_pretrained(
            config.model_name,
            config=backbone_config,
            dtype=torch.bfloat16,
        )

        # Read register count from loaded config (not hardcoded)
        # DINOv3 ViT-B/L both have 4, but read dynamically for safety
        self.num_registers = getattr(self.backbone.config, "num_register_tokens", 4)

        # Get hidden size (1024 for ViT-L, 768 for ViT-B)
        hidden_size = self.backbone.config.hidden_size

        # Attention pooling: learned weighted average of patch tokens
        self.attn_pool = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.attn_pool.weight)
        nn.init.zeros_(self.attn_pool.bias)

        # Determine head input size based on pooling
        if self.pooling == "cls_mean":
            head_dim = hidden_size * 2
        else:
            head_dim = hidden_size

        # Classification head: 2-layer MLP with GELU bottleneck
        self.classifier = nn.Sequential(
            nn.LayerNorm(head_dim),
            nn.Linear(head_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(p=config.head_dropout),
            nn.Linear(256, config.num_labels),
        )

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Delegate to backbone (required by HF Trainer)."""
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self):
        """Delegate to backbone (required by HF Trainer)."""
        self.backbone.gradient_checkpointing_disable()

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor | None = None,
        **kwargs,
    ) -> SequenceClassifierOutput:
        """Forward pass.

        Args:
            pixel_values: Input images [B, C, H, W]
            labels: Optional labels for loss computation

        Returns:
            SequenceClassifierOutput with logits
        """
        # Forward through backbone
        outputs = self.backbone(pixel_values=pixel_values)

        # Pooling logic
        if self.pooling == "cls":
            # Use pooler_output when available, else first token
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                pooled = outputs.pooler_output
            else:
                pooled = outputs.last_hidden_state[:, 0]

        elif self.pooling == "mean":
            # Attention-weighted pooling of patch tokens
            patch_tokens = outputs.last_hidden_state[:, 1 + self.num_registers :]
            attn_scores = self.attn_pool(patch_tokens)
            attn_weights = torch.softmax(attn_scores, dim=1)
            pooled = (attn_weights * patch_tokens).sum(1)

        elif self.pooling == "cls_mean":
            # CLS token + attention-pooled patches
            cls_token = outputs.last_hidden_state[:, 0]
            patch_tokens = outputs.last_hidden_state[:, 1 + self.num_registers :]
            attn_scores = self.attn_pool(patch_tokens)  # [B, N, 1]
            attn_weights = torch.softmax(attn_scores, dim=1)  # [B, N, 1]
            attn_pooled = (attn_weights * patch_tokens).sum(1)  # [B, D]
            pooled = torch.cat([cls_token, attn_pooled], dim=-1)  # [B, 2*D]

        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")

        # Cast to float32 for classifier (bfloat16 backbone → float32 head)
        pooled = pooled.float()

        # Classification
        logits = self.classifier(pooled)

        # Compute loss when labels provided (Transformers-native pattern)
        loss = None
        if labels is not None and self.training_loss_fn is not None:
            loss = self.training_loss_fn(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)


def build_dinov3(config: TrainConfig) -> tuple[AutoImageProcessor, DINOv3Classifier]:
    """Build DINOv3 processor and model.

    Args:
        config: Training configuration

    Returns:
        Tuple of (processor, model)
    """
    processor = AutoImageProcessor.from_pretrained(config.model_name)
    model = DINOv3Classifier(config)
    return processor, model


def _get_backbone(model):
    """Get the raw backbone module, unwrapping any PEFT layers.

    Handles three cases:
      1. model.backbone is the raw backbone (no PEFT)
      2. model.backbone is a PeftModel wrapping the backbone
      3. The whole model is PEFT-wrapped: model.base_model.model.backbone
    """
    backbone = None

    if hasattr(model, "backbone"):
        backbone = model.backbone
    elif hasattr(model, "base_model"):
        inner = model.base_model
        if hasattr(inner, "model") and hasattr(inner.model, "backbone"):
            backbone = inner.model.backbone

    if backbone is None:
        raise AttributeError(f"Cannot find backbone. Top-level attrs: {[n for n, _ in model.named_children()]}")

    # Unwrap PeftModel → get underlying model
    if hasattr(backbone, "base_model") and hasattr(backbone.base_model, "model"):
        return backbone.base_model.model

    return backbone


def _get_encoder_layers(backbone):
    """Find transformer block list from backbone, trying multiple structures."""
    # SigLIP2: SiglipVisionModel wraps encoder in .vision_model
    if hasattr(backbone, "vision_model") and hasattr(backbone.vision_model, "encoder"):
        enc = backbone.vision_model.encoder
        if hasattr(enc, "layers"):
            return enc.layers
    # DINOv3 HuggingFace (v5.3+): backbone.layer directly
    if hasattr(backbone, "layer") and not hasattr(backbone, "encoder"):
        return backbone.layer
    # DINOv2 HuggingFace: backbone.encoder.layer
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layer"):
        return backbone.encoder.layer
    # Standard HF ViT: backbone.encoder.layers
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layers"):
        return backbone.encoder.layers
    # timm-style: backbone.blocks
    if hasattr(backbone, "blocks"):
        return backbone.blocks
    # Some models: backbone.layers
    if hasattr(backbone, "layers"):
        return backbone.layers
    raise ValueError(f"Cannot find encoder layers. Backbone children: {[n for n, _ in backbone.named_children()]}")


def freeze_backbone(model) -> None:
    """Freeze backbone parameters. Handles PEFT-wrapped models."""
    backbone = _get_backbone(model)
    for p in backbone.parameters():
        p.requires_grad = False


def unfreeze_backbone(model) -> None:
    """Unfreeze all backbone parameters. Handles PEFT-wrapped models."""
    backbone = _get_backbone(model)
    for p in backbone.parameters():
        p.requires_grad = True


def unfreeze_last_n_blocks(model, n: int) -> None:
    """Unfreeze last N transformer blocks. n=-1 = ALL blocks (full fine-tune)."""
    if n == 0:
        return

    freeze_backbone(model)
    backbone = _get_backbone(model)

    if n < 0:  # -1 = unfreeze ALL backbone parameters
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
    print(f"Unfroze last {n}/{total} blocks. Trainable params: {trainable:,}")
