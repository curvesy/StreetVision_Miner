"""
C-RADIOv4-H classifier — Production 2026 implementation.

C-RADIOv4-H (NVIDIA, Jan 2026):
  - Agglomerative distillation of DINOv3-7B + SigLIP2-g + SAM3
  - 653M params, ViT-H/16, 32 transformer blocks
  - Summary dim depends on selected feature mode / adaptor outputs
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

from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn as nn
from transformers import CLIPImageProcessor, AutoConfig, AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput

if TYPE_CHECKING:
    from ..config.base import TrainConfig

HF_REPO = "nvidia/C-RADIOv4-H"
CRADIO_ADAPTOR_KEYS = {
    "siglip2": "siglip2-g",
    "dinov3": "dino_v3_7b",
}
CRADIO_DINOV3_KEY_ALIASES = ("dino_v3_7b", "dino_v3")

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
    2. summary dim is runtime-detected from the active backend/adaptors
    3. No CLS token in spatial_features — summary IS the global token
    4. Preprocessing: [0,1] range, NOT ImageNet normalized
    5. 32 blocks (not 27 like DINOv3-H), timm-style .blocks (not .encoder.layers)
    """

    def __init__(self, config: TrainConfig):
        super().__init__()

        self.training_loss_fn: nn.Module | None = None  # Injected by trainer_factory
        self.feature_mode: Literal["blended", "siglip2", "dual"] = getattr(
            config, "cradio_feature_mode", "blended"
        )
        self.load_backend: Literal["auto", "hf", "torchhub"] = getattr(
            config, "cradio_load_backend", "auto"
        )
        self._active_backend = "hf"
        self._dual_feature_dims: tuple[int, int] | None = None
        self._siglip_dim_frozen = 0
        self._dinov3_dim_frozen = 0

        self.backbone = self._load_backbone(config)

        # Freeze backbone by default — PEFT/Stage2 handles selective unfreeze
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Auto-detect summary dimension by running a dummy forward.
        img_size = getattr(config, "image_size", 512)
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size, dtype=torch.float32)
            # Move backbone to CPU for detection, then let trainer handle device
            self.backbone.float()
            summary_out = self.extract_features(dummy)
            self.backbone.to(torch.bfloat16 if getattr(config, "bf16", True) else torch.float32)
        summary_dim = summary_out.shape[-1]
        self._summary_dim = summary_dim
        print(
            f"C-RADIOv4-H feature dim: {summary_dim} "
            f"(mode={self.feature_mode}, backend={self._active_backend}, auto-detected)"
        )
        if self.feature_mode == "dual" and self._dual_feature_dims is None:
            raise RuntimeError(
                "C-RADIOv4 dual mode requested, but dual adaptor dimensions were not detected. "
                f"Backend={self._active_backend}. Check adaptor loading."
            )

        head_dropout = getattr(config, "head_dropout", 0.15)
        num_labels = getattr(config, "num_labels", 2)

        self.siglip_proj: nn.Module | None = None
        self.dinov3_proj: nn.Module | None = None
        self.branch_gate: nn.Parameter | None = None
        if self.feature_mode == "dual" and self._dual_feature_dims is not None:
            siglip_dim, dinov3_dim = self._dual_feature_dims
            self._siglip_dim_frozen = siglip_dim
            self._dinov3_dim_frozen = dinov3_dim
            self.siglip_proj = nn.Sequential(
                nn.LayerNorm(siglip_dim),
                nn.Linear(siglip_dim, 256),
                nn.GELU(),
            )
            self.dinov3_proj = nn.Sequential(
                nn.LayerNorm(dinov3_dim),
                nn.Linear(dinov3_dim, 256),
                nn.GELU(),
            )
            self.branch_gate = nn.Parameter(torch.zeros(2))
            self.classifier = nn.Sequential(
                nn.Dropout(p=0.10),
                nn.Linear(512, 128),
                nn.GELU(),
                nn.Dropout(p=head_dropout),
                nn.Linear(128, num_labels),
            )
        else:
            self.classifier = nn.Sequential(
                nn.LayerNorm(summary_dim),
                nn.Linear(summary_dim, 512),
                nn.GELU(),
                nn.Dropout(p=0.10),
                nn.Linear(512, 128),
                nn.GELU(),
                nn.Dropout(p=head_dropout),
                nn.Linear(128, num_labels),
            )

        for p in self.classifier.parameters():
            p.requires_grad = True
        if self.siglip_proj is not None:
            for p in self.siglip_proj.parameters():
                p.requires_grad = True
        if self.dinov3_proj is not None:
            for p in self.dinov3_proj.parameters():
                p.requires_grad = True
        if self.branch_gate is not None:
            self.branch_gate.requires_grad = True

    def _load_backbone(self, config: TrainConfig) -> nn.Module:
        """Load C-RADIOv4 using the configured backend, falling back safely."""
        dtype = torch.bfloat16 if getattr(config, "bf16", True) else torch.float32
        needs_adaptors = self.feature_mode in ("siglip2", "dual")

        if self.load_backend in ("auto", "hf"):
            try:
                cfg = AutoConfig.from_pretrained(HF_REPO, trust_remote_code=True)
                for adaptor_names in self._adaptor_name_candidates() if needs_adaptors else [[]]:
                    if needs_adaptors:
                        cfg.adaptor_names = adaptor_names
                    model = AutoModel.from_pretrained(
                        HF_REPO,
                        trust_remote_code=True,
                        config=cfg,
                        torch_dtype=dtype,
                    )
                    self._active_backend = "hf"
                    self._active_adaptor_names = adaptor_names
                    return model
            except Exception as exc:
                if self.load_backend == "hf":
                    raise
                print(f"C-RADIOv4 HF load failed, trying fallback: {exc}")

        if needs_adaptors and self.load_backend in ("auto", "torchhub"):
            try:
                last_exc = None
                for adaptor_names in self._adaptor_name_candidates():
                    try:
                        model = torch.hub.load(
                            "NVlabs/RADIO",
                            "radio_model",
                            version="c-radio_v4-h",
                            adaptor_names=adaptor_names,
                            skip_validation=True,
                        )
                        self._active_backend = "torchhub"
                        self._active_adaptor_names = adaptor_names
                        return model
                    except Exception as exc:
                        last_exc = exc
                raise last_exc or RuntimeError("TorchHub C-RADIOv4 adaptor loading failed")
            except Exception as exc:
                if self.load_backend == "torchhub":
                    raise
                print(f"C-RADIOv4 TorchHub adaptor load failed, falling back to blended HF: {exc}")

        # Last-resort stable path: no adaptors, blended summary.
        self.feature_mode = "blended"
        self._active_backend = "hf"
        return AutoModel.from_pretrained(
            HF_REPO,
            trust_remote_code=True,
            torch_dtype=dtype,
        )

    def _required_adaptors(self) -> list[str]:
        if self.feature_mode == "dual":
            return [CRADIO_ADAPTOR_KEYS["siglip2"], CRADIO_ADAPTOR_KEYS["dinov3"]]
        if self.feature_mode == "siglip2":
            return [CRADIO_ADAPTOR_KEYS["siglip2"]]
        return []

    def _adaptor_name_candidates(self) -> list[list[str]]:
        if self.feature_mode == "siglip2":
            return [[CRADIO_ADAPTOR_KEYS["siglip2"]]]
        if self.feature_mode == "dual":
            return [[CRADIO_ADAPTOR_KEYS["siglip2"], key] for key in CRADIO_DINOV3_KEY_ALIASES]
        return [[]]

    def extract_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Return one global feature tensor regardless of RADIO output schema."""
        output = self.backbone(pixel_values)

        if self.feature_mode == "blended":
            return _extract_blended_summary(output)

        if not isinstance(output, dict):
            print("C-RADIOv4 adaptor output was not a dict; using blended summary for this forward.")
            return _extract_blended_summary(output)

        if self.feature_mode == "siglip2":
            return _extract_adaptor_summary(output, CRADIO_ADAPTOR_KEYS["siglip2"])

        if self.feature_mode == "dual":
            siglip2_feat = _extract_adaptor_summary(output, CRADIO_ADAPTOR_KEYS["siglip2"])
            dinov3_feat = _extract_first_available_adaptor_summary(output, CRADIO_DINOV3_KEY_ALIASES)
            self._dual_feature_dims = (siglip2_feat.shape[-1], dinov3_feat.shape[-1])
            return torch.cat([siglip2_feat, dinov3_feat], dim=-1)

        raise ValueError(f"Unknown C-RADIOv4 feature_mode: {self.feature_mode}")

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
        pooled = self.extract_features(pixel_values).float()
        if self.siglip_proj is not None and self.dinov3_proj is not None and self.branch_gate is not None:
            siglip_feat = self.siglip_proj(pooled[:, : self._siglip_dim_frozen])
            dinov3_feat = self.dinov3_proj(pooled[:, self._siglip_dim_frozen :])
            gate = torch.softmax(self.branch_gate, dim=0)
            pooled = torch.cat([gate[0] * siglip_feat, gate[1] * dinov3_feat], dim=-1)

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
    processor.do_normalize = False
    processor.image_mean = (0.0, 0.0, 0.0)
    processor.image_std = (1.0, 1.0, 1.0)

    model = CRADIOv4Classifier(config)

    height, width = _resolve_resolution(model, config)

    # CLIPImageProcessor has do_resize=false in config. Force resize on.
    processor.do_resize = True
    if getattr(config, "aspect_preserve", False):
        processor.do_center_crop = False
        processor.size = {"height": height, "width": width}
        processor.crop_size = {"height": height, "width": width}
    else:
        processor.size = {"shortest_edge": height}
        processor.crop_size = {"height": height, "width": height}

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


def _extract_blended_summary(output: Any) -> torch.Tensor:
    """Extract RADIO's default global summary from tuple/object/dict variants."""
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "summary"):
        return output.summary
    if isinstance(output, dict):
        first_key = next(iter(output))
        return _extract_adaptor_summary(output, first_key)
    if torch.is_tensor(output):
        return output
    raise TypeError(f"Unsupported C-RADIOv4 output type for blended summary: {type(output)}")


def _extract_adaptor_summary(output: dict[str, Any], key: str) -> torch.Tensor:
    if key not in output:
        raise KeyError(f"C-RADIOv4 adaptor '{key}' missing. Available: {list(output.keys())}")
    value = output[key]
    if hasattr(value, "summary"):
        return value.summary
    if isinstance(value, tuple):
        return value[0]
    if isinstance(value, dict) and "summary" in value:
        return value["summary"]
    if torch.is_tensor(value):
        return value
    raise TypeError(f"Unsupported C-RADIOv4 adaptor output for '{key}': {type(value)}")


def _extract_first_available_adaptor_summary(output: dict[str, Any], keys: tuple[str, ...]) -> torch.Tensor:
    for key in keys:
        if key in output:
            return _extract_adaptor_summary(output, key)
    raise KeyError(f"None of C-RADIOv4 adaptor keys {list(keys)} found. Available: {list(output.keys())}")


def _round_to_patch_multiple(value: int, patch_size: int = 16) -> int:
    return max(patch_size, round(value / patch_size) * patch_size)


def _resolve_resolution(model: CRADIOv4Classifier, config: TrainConfig) -> tuple[int, int]:
    height = int(getattr(config, "image_size", 512))
    if getattr(config, "aspect_preserve", False):
        width = getattr(config, "image_width", None)
        width = int(width) if width else _round_to_patch_multiple(round(height * 16 / 9))
    else:
        width = height

    target = model.backbone
    if hasattr(target, "get_nearest_supported_resolution"):
        try:
            resolved = target.get_nearest_supported_resolution(height=height, width=width)
            if isinstance(resolved, tuple) and len(resolved) == 2:
                height, width = int(resolved[0]), int(resolved[1])
                print(f"C-RADIOv4 nearest supported resolution: {height}x{width}")
        except Exception as exc:
            print(f"C-RADIOv4 resolution helper failed, using requested size: {exc}")
    return height, width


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
