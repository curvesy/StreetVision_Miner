"""C-RADIOv4 backbone loading and processor setup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import torch
from torch import nn

from roadwork_classifier_v1.config.schema import ModelConfig
from roadwork_classifier_v1.models.cradio.constants import HF_REPO, adaptor_name_candidates


@dataclass(frozen=True)
class CradioBackendInfo:
    backend: str
    adaptor_names: list[str]


def load_cradio_backbone(config: ModelConfig) -> tuple[nn.Module, CradioBackendInfo]:
    """Load C-RADIOv4 with HF first and TorchHub fallback.

    Heavy imports are intentionally inside the function so no-GPU tests can
    import v1 modules without loading Transformers.
    """
    from transformers import AutoConfig, AutoModel

    dtype = torch.bfloat16
    needs_adaptors = config.feature_mode in ("siglip2", "dual")
    repo = config.model_name_or_path or HF_REPO

    if config.load_backend in ("auto", "hf"):
        try:
            hf_cfg = AutoConfig.from_pretrained(
                repo,
                revision=config.model_revision,
                trust_remote_code=config.trust_remote_code,
            )
            for adaptor_names in adaptor_name_candidates(config.feature_mode) if needs_adaptors else [[]]:
                if needs_adaptors:
                    hf_cfg.adaptor_names = adaptor_names
                model = AutoModel.from_pretrained(
                    repo,
                    revision=config.model_revision,
                    trust_remote_code=config.trust_remote_code,
                    config=hf_cfg,
                    dtype=dtype,
                )
                return model, CradioBackendInfo(backend="hf", adaptor_names=list(adaptor_names))
        except Exception:
            if config.load_backend == "hf":
                raise

    if needs_adaptors and config.load_backend in ("auto", "torchhub"):
        last_exc: Exception | None = None
        for adaptor_names in adaptor_name_candidates(config.feature_mode):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=r"Overwriting .* in registry with .*")
                    warnings.filterwarnings("ignore", message=r"Unexpected keys in state dict: .*")
                    model = torch.hub.load(
                        "NVlabs/RADIO",
                        "radio_model",
                        version="c-radio_v4-h",
                        adaptor_names=adaptor_names,
                        skip_validation=True,
                    )
                return model, CradioBackendInfo(backend="torchhub", adaptor_names=list(adaptor_names))
            except Exception as exc:  # pragma: no cover - requires network/cache
                last_exc = exc
        if config.load_backend == "torchhub" and last_exc is not None:
            raise last_exc

    model = AutoModel.from_pretrained(
        repo,
        revision=config.model_revision,
        trust_remote_code=config.trust_remote_code,
        dtype=dtype,
    )
    return model, CradioBackendInfo(backend="hf_blended_fallback", adaptor_names=[])


def build_cradio_processor(config: ModelConfig, height: int, width: int | None = None) -> Any:
    """Build C-RADIO processor.

    RADIO applies internal normalization. The processor must rescale to [0, 1]
    and must not apply generic ImageNet normalization.
    """
    from transformers import CLIPImageProcessor

    repo = config.model_name_or_path or HF_REPO
    width = height if width is None else width

    processor = CLIPImageProcessor.from_pretrained(
        repo,
        revision=config.model_revision,
    )
    processor.do_normalize = False
    processor.image_mean = (0.0, 0.0, 0.0)
    processor.image_std = (1.0, 1.0, 1.0)
    processor.do_resize = True
    processor.size = {"height": height, "width": width}
    processor.crop_size = {"height": height, "width": width}
    return processor


def get_vit(backbone: nn.Module) -> nn.Module:
    """Find the timm ViT inside RADIO or PEFT-wrapped RADIO."""
    obj: Any = backbone
    if hasattr(obj, "base_model") and hasattr(obj.base_model, "model"):
        obj = obj.base_model.model

    if hasattr(obj, "model") and hasattr(obj.model, "blocks"):
        return obj.model
    if hasattr(obj, "blocks"):
        return obj

    children = [name for name, _ in obj.named_children()] if hasattr(obj, "named_children") else []
    raise AttributeError(f"Cannot find C-RADIO VisionTransformer. Children: {children}")


def encoder_layers(backbone: nn.Module) -> list[nn.Module]:
    vit = get_vit(backbone)
    if hasattr(vit, "blocks"):
        return list(vit.blocks)
    raise ValueError("C-RADIO ViT has no `.blocks` module list")


def nearest_supported_resolution(backbone: nn.Module, height: int, width: int) -> tuple[int, int]:
    if hasattr(backbone, "get_nearest_supported_resolution"):
        resolved = backbone.get_nearest_supported_resolution(height=height, width=width)
        if isinstance(resolved, tuple) and len(resolved) == 2:
            return int(resolved[0]), int(resolved[1])
    return height, width
