"""Self-contained export writer."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from roadwork_classifier_v1.config.schema import ExperimentConfig
from roadwork_classifier_v1.export.manifest import ExportManifest, write_export_manifest


def write_export_tree(
    export_dir: Path,
    model,
    config: ExperimentConfig,
    threshold: float,
    metrics: dict[str, float],
    calibration_state: dict | None = None,
) -> ExportManifest:
    export_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "weights").mkdir(exist_ok=True)
    (export_dir / "decision").mkdir(exist_ok=True)
    (export_dir / "preprocessing").mkdir(exist_ok=True)
    (export_dir / "metadata").mkdir(exist_ok=True)

    torch.save(model.state_dict(), export_dir / "weights" / "model_state.pt")
    (export_dir / "decision" / "threshold.json").write_text(json.dumps({"threshold": threshold}, indent=2))
    (export_dir / "decision" / "calibration.json").write_text(json.dumps(calibration_state or {}, indent=2))
    (export_dir / "decision" / "label_schema.json").write_text(
        json.dumps({"0": "negative", "1": "roadwork"}, indent=2),
        encoding="utf-8",
    )
    (export_dir / "preprocessing" / "image_size.json").write_text(
        json.dumps({"height": config.model.input_resolution, "width": config.model.input_resolution}, indent=2)
    )
    (export_dir / "preprocessing" / "normalization.json").write_text(
        json.dumps({"mean": [0, 0, 0], "std": [1, 1, 1], "note": "C-RADIO normalizes internally"}, indent=2),
        encoding="utf-8",
    )
    (export_dir / "metadata" / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
    manifest = ExportManifest(
        model_version="v1",
        run_name=config.run.name,
        backbone=config.model.backbone_type,
        feature_mode=config.model.feature_mode,
        input_resolution=config.model.input_resolution,
        peft_method=config.peft.method,
        threshold=threshold,
        calibration_method=config.calibration.method,
        metrics=metrics,
        export_format="torch_state_dict",
    )
    write_export_manifest(export_dir / "metadata" / "export_manifest.json", manifest)
    return manifest
