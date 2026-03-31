"""
SigLIP2-SO400M Binary Classifier for Roadwork Detection.

Sources:
  - Adelaide March 2026 (arXiv:2509.17374v2): GatedActivation, SigLIP2 superiority
  - SigLIP2 official paper (arXiv:2502.14786): MAP head = pooler_output, NO CLS token
  - DoRA ICML 2024 (arXiv:2402.09353): DoRA r=4 > LoRA r=8
  - Amazon Science March 2026: o_proj+fc2 LoRA ablation winner
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from transformers import SiglipVisionModel
from transformers.modeling_outputs import SequenceClassifierOutput

if TYPE_CHECKING:
    from ..config.base import TrainConfig


class GatedActivation(nn.Module):
    """Adelaide March 2026 (arXiv:2509.17374v2).

    Learnable per-channel blend of Sigmoid + LeakyReLU.
    Solves vanishing gradient of pure Sigmoid via gate mechanism.
    Gate init=0 -> 50/50 blend at start -> learned per-channel during training.
    +3 SRCC pts over GELU/LReLU on natural image low-data regimes.

    y = sigmoid(gate) * [gamma * sigmoid(alpha*x + beta)] + (1-sigmoid(gate)) * LeakyReLU(x, slope)

    All parameters (alpha, beta, gamma, slope, gate) are learnable per-channel.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))
        self.gamma = nn.Parameter(torch.full((channels,), 2.0))
        self.slope = nn.Parameter(torch.full((channels,), 0.25))
        self.gate = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.gate)
        sig_branch = self.gamma * torch.sigmoid(self.alpha * x + self.beta)
        lrelu_branch = torch.where(x >= 0, x, self.slope * x)
        return w * sig_branch + (1.0 - w) * lrelu_branch


class SigLIP2Classifier(nn.Module):
    """SigLIP2-SO400M roadwork binary classifier.

    CRITICAL: SigLIP2 has NO CLS token.
    ALWAYS use pooler_output (MAP head output), NEVER last_hidden_state[:,0].

    Pool modes:
      - "cls" / "map": pooler_output only [B, 1152]. Adelaide validated.
      - "cls_mean" / "map_patch_cat": concat(pooler_output, mean(patches)) [B, 2304].
      - "mean": mean(last_hidden_state) [B, 1152]. Ignores MAP head — NOT recommended.
    """

    def __init__(self, config: TrainConfig):
        super().__init__()
        self.training_loss_fn: nn.Module | None = None  # Injected by trainer_factory

        pool_mode = getattr(config, "pooling", "cls")
        self.pool_mode = pool_mode

        self.backbone = SiglipVisionModel.from_pretrained(
            config.model_name,
            attn_implementation="sdpa",
            torch_dtype=torch.bfloat16,
        )
        D = self.backbone.config.hidden_size  # 1152 for SO400M

        feat_dim = D * 2 if pool_mode in ("cls_mean", "map_patch_cat") else D

        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(config.head_dropout),
            nn.Linear(feat_dim, 512),
            GatedActivation(512),
            nn.Dropout(config.head_dropout * 0.4),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.01),
            nn.Dropout(config.head_dropout * 0.2),
            nn.Linear(256, config.num_labels),
        )

        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self):
        self.backbone.gradient_checkpointing_disable()

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor | None = None,
        **kwargs,
    ) -> SequenceClassifierOutput:
        need_hidden = self.pool_mode in ("cls_mean", "map_patch_cat")
        outputs = self.backbone(
            pixel_values=pixel_values,
            output_hidden_states=need_hidden,
        )

        # ALWAYS use pooler_output (MAP head) — SigLIP2 has NO CLS token
        if self.pool_mode in ("cls", "map"):
            pooled = outputs.pooler_output  # [B, 1152]
        elif self.pool_mode == "mean":
            pooled = outputs.last_hidden_state.mean(dim=1)  # [B, 1152] — true mean, NOT MAP head
        elif self.pool_mode in ("cls_mean", "map_patch_cat"):
            map_feat = outputs.pooler_output  # [B, 1152]
            patch_mean = outputs.last_hidden_state.mean(dim=1)  # [B, 1152]
            pooled = torch.cat([map_feat, patch_mean], dim=-1)  # [B, 2304]
        else:
            pooled = outputs.pooler_output

        pooled = pooled.float()
        logits = self.classifier(pooled)

        loss = None
        if labels is not None and self.training_loss_fn is not None:
            loss = self.training_loss_fn(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)


def build_siglip2(config: TrainConfig) -> tuple:
    """Build SigLIP2 processor and model."""
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(config.model_name)
    model = SigLIP2Classifier(config)
    return processor, model
