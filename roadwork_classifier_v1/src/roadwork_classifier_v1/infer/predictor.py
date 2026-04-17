"""Inference from an export artifact.

This module intentionally avoids Trainer imports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from roadwork_classifier_v1.data.samples import image_to_numpy
from roadwork_classifier_v1.data.transforms import build_eval_transform
from roadwork_classifier_v1.export.manifest import ExportManifest, read_export_manifest
from roadwork_classifier_v1.export.validate import validate_export_tree


class ExportPredictor:
    def __init__(self, export_dir: Path, model) -> None:
        self.export_dir = export_dir
        report = validate_export_tree(export_dir)
        if not report["passed"]:
            raise FileNotFoundError(f"Invalid export tree at {export_dir}: missing={report['missing_files']}")
        self.manifest: ExportManifest = read_export_manifest(export_dir / "metadata" / "export_manifest.json")
        self.threshold = json.loads((export_dir / "decision" / "threshold.json").read_text())["threshold"]
        state = torch.load(export_dir / "weights" / "model_state.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(state, strict=False)
        model.eval()
        self.model = model
        self.transform = build_eval_transform(self.manifest.input_resolution, self.manifest.input_resolution)

    @torch.inference_mode()
    def predict_tensor(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        if pixel_values.ndim == 3:
            pixel_values = pixel_values.unsqueeze(0)
        logits = self.model(pixel_values=pixel_values).logits.float()
        probs = torch.softmax(logits, dim=-1)[:, 1]
        preds = (probs >= self.threshold).long()
        return {"logits": logits, "probability": probs, "prediction": preds}

    @torch.inference_mode()
    def predict_image(self, image: Any) -> dict[str, torch.Tensor]:
        transformed = self.transform(image=image_to_numpy(image))
        return self.predict_tensor(transformed["image"])

    @torch.inference_mode()
    def predict_path(self, path: str | Path) -> dict[str, torch.Tensor]:
        return self.predict_image(Path(path))


def build_cradio_predictor_from_export(export_dir: Path):
    from roadwork_classifier_v1.config.schema import ModelConfig
    from roadwork_classifier_v1.models.cradio import CRADIOv4Classifier

    manifest = read_export_manifest(export_dir / "metadata" / "export_manifest.json")
    config = ModelConfig(
        backbone_type="cradiov4",
        feature_mode=manifest.feature_mode,  # type: ignore[arg-type]
        input_resolution=manifest.input_resolution,
    )
    model = CRADIOv4Classifier(config)
    return ExportPredictor(export_dir, model)
