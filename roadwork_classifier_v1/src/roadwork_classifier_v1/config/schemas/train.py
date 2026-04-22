"""Training config schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class SmokeConfig(BaseModel):
    enabled: bool = True
    epochs: int = Field(default=1, ge=0)


class LPConfig(BaseModel):
    enabled: bool = True
    epochs: int = Field(default=3, ge=0)
    lr: float = Field(default=3e-4, gt=0.0)


class Stage1Config(BaseModel):
    enabled: bool = True
    epochs: int = Field(default=60, ge=1)
    scheduler: Literal["wsd", "cosine"] = "wsd"
    lr_lora: float = Field(default=1.5e-4, gt=0.0)
    lr_head_multiplier: float = Field(default=3.0, ge=1.0)
    batch_size: int = Field(default=4, ge=1)
    grad_accum: int = Field(default=8, ge=1)
    weight_decay: float = Field(default=0.10, ge=0.0)
    grad_clip: float = Field(default=1.0, ge=0.0)


class WSDConfig(BaseModel):
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    stable_ratio: float = Field(default=0.80, ge=0.0, le=1.0)
    cooldown_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    cooldown_shape: Literal["cosine", "linear", "sqrt", "exponential"] = "cosine"
    min_lr_ratio: float = Field(default=0.01, ge=0.0, le=1.0)
    beta2_stable: float = Field(default=0.95, gt=0.0, lt=1.0)
    beta2_cooldown: float = Field(default=0.999, gt=0.0, lt=1.0)

    @field_validator("cooldown_ratio")
    @classmethod
    def ratios_fit(cls, value: float, info) -> float:
        total = float(info.data.get("warmup_ratio", 0.0)) + float(info.data.get("stable_ratio", 0.0)) + value
        if total > 1.0:
            raise ValueError("WSD warmup + stable + cooldown ratios must be <= 1.0")
        return value


class Stage2Config(BaseModel):
    enabled: bool = False
    epochs: int = Field(default=20, ge=0)
    scheduler: Literal["cosine"] = "cosine"
    unfreeze_last_n: int = 4
    lr: float = Field(default=1.5e-5, gt=0.0)
    llrd_decay: float = Field(default=0.92, ge=0.5, le=1.0)


class EMAConfig(BaseModel):
    enabled: bool = True
    decay: float = Field(default=0.9998, gt=0.0, lt=1.0)
    snapshot_enabled: bool = True
    snapshot_max_keep: int = Field(default=8, ge=1)
    snapshot_start_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    snapshot_every_save: int = Field(default=1, ge=1)


class SoupConfig(BaseModel):
    method: Literal["none", "uniform", "greedy", "similarity_greedy"] = "none"
    top_k: int = Field(default=8, ge=1)
    objective: Literal["natix_reward", "mcc"] = "natix_reward"
    fallback_objective: Literal["mcc", "balanced_accuracy"] = "mcc"
    candidate_source: Literal["stage_candidates", "ema_candidates"] = "stage_candidates"
    similarity_min_cosine: float = Field(default=0.98, ge=-1.0, le=1.0)


class AugmentationConfig(BaseModel):
    cutmix_lp: float = Field(default=0.0, ge=0.0)
    cutmix_stage1_early: float = Field(default=0.0, ge=0.0)
    cutmix_stage1_late_ablation: float = Field(default=0.2, ge=0.0)
    cutmix_stage2_ablation: float = Field(default=0.3, ge=0.0)


class TrainConfig(BaseModel):
    smoke: SmokeConfig = Field(default_factory=SmokeConfig)
    lp: LPConfig = Field(default_factory=LPConfig)
    stage1: Stage1Config = Field(default_factory=Stage1Config)
    wsd: WSDConfig = Field(default_factory=WSDConfig)
    stage2: Stage2Config = Field(default_factory=Stage2Config)
    ema: EMAConfig = Field(default_factory=EMAConfig)
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)
