"""Top-level experiment config schema."""

from __future__ import annotations

from pydantic import BaseModel, Field

from roadwork_classifier_v1.config.schemas.calibration import CalibrationConfig, TTAConfig
from roadwork_classifier_v1.config.schemas.data import DataConfig
from roadwork_classifier_v1.config.schemas.model import ModelConfig
from roadwork_classifier_v1.config.schemas.peft import PeftConfig
from roadwork_classifier_v1.config.schemas.runtime import RunConfig
from roadwork_classifier_v1.config.schemas.train import SoupConfig, TrainConfig


class ExperimentConfig(BaseModel):
    run: RunConfig
    model: ModelConfig
    data: DataConfig
    peft: PeftConfig
    train: TrainConfig
    soup: SoupConfig = Field(default_factory=SoupConfig)
    calibration: CalibrationConfig
    tta: TTAConfig
