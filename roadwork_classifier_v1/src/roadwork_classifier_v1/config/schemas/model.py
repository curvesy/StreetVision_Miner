"""Model config schema."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, field_validator


FeatureMode = Literal["dual", "siglip2", "blended"]


class ModelConfig(BaseModel):
    backbone_type: Literal["cradiov4"] = "cradiov4"
    model_name_or_path: str = "nvidia/C-RADIOv4-H"
    model_revision: str | None = None
    trust_remote_code: bool = True
    load_backend: Literal["auto", "hf", "torchhub"] = "auto"
    feature_mode: FeatureMode = "dual"
    input_resolution: int = 512
    gradient_checkpointing: bool = True
    checkpointing_use_reentrant: bool = False
    torch_compile: bool = False

    @field_validator("feature_mode", mode="before")
    @classmethod
    def reject_old_feature_names(cls, value: str) -> str:
        if value in {"dual_blend", "siglip_summary", "dinov3_summary_or_pooled"}:
            msg = (
                f"Invalid C-RADIO feature_mode '{value}'. "
                "Use public v1 modes: dual, siglip2, blended."
            )
            raise ValueError(msg)
        return value
