"""Calibration and TTA config schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class CalibrationConfig(BaseModel):
    method: Literal["temperature", "focal_temperature", "platt", "domain_aware", "enhanced", "cal_attn", "none"] = "temperature"
    optimizer: str = "lbfgs"
    temperature_bounds: tuple[float, float] = (0.5, 5.0)
    acceptance_ece: float = Field(default=0.05, ge=0.0, le=1.0)
    threshold_objective: Literal["natix_reward", "mcc"] = "natix_reward"
    fallback_objective: Literal["mcc", "balanced_accuracy"] = "mcc"


class TTAViewConfig(BaseModel):
    name: str
    resolution: int = Field(gt=0)
    transform: Literal["identity", "horizontal_flip"]


class TTAConfig(BaseModel):
    enabled: bool = True
    mode: Literal["selective"] = "selective"
    aggregate: Literal["stable_mean_logits", "mean_logits"] = "stable_mean_logits"
    confidence_skip: float = Field(default=0.95, ge=0.0, le=1.0)
    min_view_mcc_delta: float = Field(default=0.002, ge=0.0, le=1.0)
    views: list[TTAViewConfig] = Field(default_factory=list)

    @field_validator("views")
    @classmethod
    def identity_first(cls, value: list[TTAViewConfig]) -> list[TTAViewConfig]:
        if value and value[0].transform != "identity":
            raise ValueError("First TTA view must be identity")
        return value
