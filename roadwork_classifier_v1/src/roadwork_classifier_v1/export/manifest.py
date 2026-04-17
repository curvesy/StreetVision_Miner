"""Export manifest models."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel


class ExportManifest(BaseModel):
    model_version: str
    run_name: str
    backbone: str
    feature_mode: str
    input_resolution: int
    peft_method: str
    threshold: float
    calibration_method: str
    metrics: dict[str, float]
    export_format: str = "torch_state_dict"


def write_export_manifest(path: Path, manifest: ExportManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.model_dump(), indent=2, sort_keys=True), encoding="utf-8")


def read_export_manifest(path: Path) -> ExportManifest:
    return ExportManifest.model_validate_json(path.read_text(encoding="utf-8"))
