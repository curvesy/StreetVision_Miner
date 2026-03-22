"""DINOv3-ViT-L Classifier for Roadwork Detection

2026 SOTA: Self-supervised vision backbone with Gram anchoring.
Pre-trained on 1.7B images with 7B teacher.

Fine-tuning: LP-FT (Linear Probe then Fine-Tune) + GMixout
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
from pathlib import Path
from loguru import logger


class DINOv3Classifier(nn.Module):
    """DINOv3-ViT-L with binary classification head for roadwork detection."""
    
    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        checkpoint_path: Optional[str] = None
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.model_name = "facebook/dinov3-vitl16-pretrain-lvd1689m"  # ✅ FIX #2: Use HuggingFace
        
        # ✅ FIX #2: Load backbone via HuggingFace (not timm)
        from transformers import AutoModel, AutoImageProcessor
        
        if pretrained:
            self.backbone = AutoModel.from_pretrained(self.model_name)
            self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        else:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(self.model_name)
            self.backbone = AutoModel.from_config(config)
        
        # ✅ FIX #2: Get feature dimension from HuggingFace config
        self.feature_dim = self.backbone.config.hidden_size  # 1024 for ViT-L
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )
        
        # Freeze backbone if requested (LP-FT Phase 1)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Load checkpoint if provided
        if checkpoint_path and Path(checkpoint_path).exists():
            self.load_checkpoint(checkpoint_path)
        
        logger.info(f"DINOv3Classifier initialized: {self.feature_dim}D features")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input images [B, 3, H, W]
            
        Returns:
            logits: [B, num_classes]
        """
        # ✅ FIX #2: Use HuggingFace API (pixel_values, not x directly)
        outputs = self.backbone(pixel_values=x)
        # pooler_output may be None for some DINOv2/v3 configs; fall back to CLS token
        if outputs.pooler_output is not None:
            features = outputs.pooler_output  # [B, hidden_size]
        else:
            features = outputs.last_hidden_state[:, 0, :]  # CLS token [B, hidden_size]
        
        # Classify
        logits = self.classifier(features)
        return logits
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Predict roadwork probability."""
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=-1)
        return probs[:, 1]  # P(roadwork)
    
    def save_checkpoint(self, path: str):
        """Save all head state dicts for full reproducibility."""
        # [MISS-2] Save heads only (~6MB), not the 2.5GB backbone
        from safetensors.torch import save_file
        save_file(
            {
                "classifier_state_dict": self.classifier.state_dict(),
            },
            path,
        )
        logger.info(f"Saved checkpoint (heads only) → {path}")

    def load_checkpoint(self, path: str):
        """Load checkpoint saved by save_checkpoint()."""
        from safetensors.torch import load_file
        ck = load_file(path)
        self.classifier.load_state_dict(ck["classifier_state_dict"])
        logger.info(f"Loaded checkpoint (heads only) ← {path}")
    
    def unfreeze_backbone(self):
        """Unfreeze backbone for full fine-tuning (LP-FT Phase 2)."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("Backbone unfrozen for full fine-tuning")


class GMixout:
    """GMixout: EMA-anchored stochastic weight reset (ICLR 2026).
    
    Stochastically resets fine-tuned weights toward pretrained reference
    during training. Prevents catastrophic forgetting under distribution shift.
    """
    
    def __init__(self, model: nn.Module, pretrained_state: dict, masking_rate: float = 0.5, ema_decay: float = 0.999):
        self.model = model
        self.pretrained = pretrained_state
        self.masking_rate = masking_rate
        self.ema_decay = ema_decay
        self.ema_state = {k: v.clone() for k, v in pretrained_state.items()}
    
    def step(self):
        """Apply GMixout after optimizer step."""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in self.ema_state and param.requires_grad:
                    # Update EMA
                    self.ema_state[name] = (
                        self.ema_decay * self.ema_state[name] +
                        (1 - self.ema_decay) * param.data
                    )
                    
                    # Random mask
                    mask = torch.bernoulli(
                        torch.full_like(param.data, self.masking_rate)
                    ).bool()
                    
                    # Reset masked weights to EMA
                    param.data[mask] = self.ema_state[name][mask]