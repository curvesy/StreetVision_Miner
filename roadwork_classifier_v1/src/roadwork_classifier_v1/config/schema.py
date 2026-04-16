"""Pydantic config schemas for v1.

Only the first C-RADIO path is modeled here. Additional branches must be added
through explicit schema fields, not loose dictionaries.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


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


class PeftConfig(BaseModel):
    method: Literal["lora", "gralora", "delora", "aurora", "dora"] = "lora"
    r: int = Field(default=64, ge=1)
    alpha: int = Field(default=64, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    target_modules: list[str] = Field(default_factory=lambda: ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"])
    exclude_modules: list[str] = Field(default_factory=lambda: ["text_model"])
    init_lora_weights: str = "pissa_niter_16"
    modules_to_save: list[str] = Field(default_factory=lambda: ["classification_head"])
    use_rslora: bool = False
    use_dora: bool = False


class DataConfig(BaseModel):
    dataset_name: str = "natix"
    manifest_path: str | None = None
    image_column: str = "image_path"
    label_column: str = "label"
    source_column: str | None = "source"
    sequence_column: str | None = "sequence_id"
    val_model_split: float = Field(default=0.10, ge=0.0, le=1.0)
    val_calib_split: float = Field(default=0.05, ge=0.0, le=1.0)
    test_split: float = Field(default=0.10, ge=0.0, le=1.0)
    split_policy: str = "source_sequence_time_aware"
    hash_preflight_required: bool = True

    @field_validator("test_split")
    @classmethod
    def splits_fit(cls, value: float, info) -> float:
        total = float(info.data.get("val_model_split", 0.0)) + float(info.data.get("val_calib_split", 0.0)) + value
        if total >= 1.0:
            raise ValueError("val_model_split + val_calib_split + test_split must be < 1.0")
        return value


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
    scheduler: Literal["wsd"] = "wsd"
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


class CalibrationConfig(BaseModel):
    method: Literal["temperature", "focal_temperature", "domain_aware", "enhanced", "cal_attn", "none"] = "temperature"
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
    views: list[TTAViewConfig] = Field(default_factory=list)

    @field_validator("views")
    @classmethod
    def identity_first(cls, value: list[TTAViewConfig]) -> list[TTAViewConfig]:
        if value and value[0].transform != "identity":
            raise ValueError("First TTA view must be identity")
        return value


class RunConfig(BaseModel):
    name: str
    output_root: str = "runs_v1"


class ExperimentConfig(BaseModel):
    run: RunConfig
    model: ModelConfig
    data: DataConfig
    peft: PeftConfig
    train: TrainConfig
    calibration: CalibrationConfig
    tta: TTAConfig
