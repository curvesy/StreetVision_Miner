"""C-RADIO classifier heads."""

from __future__ import annotations

import torch
from torch import nn


class DualAdaptorHead(nn.Module):
    """Projection + gated fusion head for SigLIP2 and DINOv3 adaptor summaries."""

    def __init__(self, siglip_dim: int, dinov3_dim: int, num_labels: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.siglip_dim = siglip_dim
        self.dinov3_dim = dinov3_dim
        self.siglip_proj = nn.Sequential(nn.LayerNorm(siglip_dim), nn.Linear(siglip_dim, 256), nn.GELU())
        self.dinov3_proj = nn.Sequential(nn.LayerNorm(dinov3_dim), nn.Linear(dinov3_dim, 256), nn.GELU())
        self.branch_gate = nn.Parameter(torch.zeros(2))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.10),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_labels),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        siglip = self.siglip_proj(features[:, : self.siglip_dim])
        dino = self.dinov3_proj(features[:, self.siglip_dim : self.siglip_dim + self.dinov3_dim])
        gate = torch.softmax(self.branch_gate, dim=0)
        return self.classifier(torch.cat([gate[0] * siglip, gate[1] * dino], dim=-1))


class SummaryHead(nn.Module):
    """MLP classifier for one C-RADIO summary vector."""

    def __init__(self, summary_dim: int, num_labels: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.LayerNorm(summary_dim),
            nn.Linear(summary_dim, 512),
            nn.GELU(),
            nn.Dropout(p=0.10),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_labels),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)

