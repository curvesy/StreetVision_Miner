"""Data config schema."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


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
