from __future__ import annotations

from torch import nn
import torch

from roadwork_classifier_v1.export.manifest import ExportManifest, read_export_manifest, write_export_manifest
from roadwork_classifier_v1.export.model_card import write_model_card
from roadwork_classifier_v1.train.calibration.temperature import TemperatureCalibrator, torch_ece
from roadwork_classifier_v1.train.ema import EMA


def test_ema_tracks_trainable_params() -> None:
    model = nn.Linear(2, 1)
    ema = EMA(model, decay=0.5)
    with torch.no_grad():
        model.weight.add_(1.0)
    ema.update(model)
    state = ema.state_dict()
    assert "shadow" in state
    assert "weight" in state["shadow"]


def test_temperature_calibrator_fits_and_transforms() -> None:
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.5]])
    labels = torch.tensor([0, 1, 1])
    cal = TemperatureCalibrator(max_iter=5)
    temp = cal.fit(logits, labels)
    assert 0.5 <= temp <= 5.0
    assert cal.transform(logits).shape == logits.shape
    assert 0.0 <= torch_ece(logits, labels) <= 1.0


def test_export_manifest_roundtrip(tmp_path) -> None:
    manifest = ExportManifest(
        model_version="v1",
        run_name="run",
        backbone="cradiov4",
        feature_mode="dual",
        input_resolution=512,
        peft_method="lora",
        threshold=0.4,
        calibration_method="temperature",
        metrics={"mcc": 0.5},
    )
    path = tmp_path / "manifest.json"
    write_export_manifest(path, manifest)
    assert read_export_manifest(path).feature_mode == "dual"
    card = tmp_path / "MODEL_CARD.md"
    write_model_card(card, manifest)
    assert "Backbone" in card.read_text(encoding="utf-8")
