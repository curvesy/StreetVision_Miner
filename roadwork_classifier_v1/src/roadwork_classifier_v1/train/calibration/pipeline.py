"""Calibration and threshold selection pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from roadwork_classifier_v1.eval.metrics import expected_calibration_error, softmax, threshold_sweep
from roadwork_classifier_v1.train.calibration.temperature import TemperatureCalibrator


def fit_temperature_and_threshold(
    logits: np.ndarray,
    labels: np.ndarray,
    output_dir: Path,
    ece_gate: float = 0.05,
) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    labels_t = torch.as_tensor(labels, dtype=torch.long)
    before_ece = expected_calibration_error(softmax(logits)[:, 1], labels)
    calibrator = TemperatureCalibrator()
    temperature = calibrator.fit(logits_t, labels_t)
    calibrated = calibrator.transform(logits_t).detach().cpu().numpy()
    probs = softmax(calibrated)[:, 1]
    after_ece = expected_calibration_error(probs, labels)
    sweep = threshold_sweep(probs, labels, objective="mcc")
    accepted = after_ece <= max(before_ece, ece_gate)
    state = {
        "method": "temperature",
        "temperature": temperature,
        "ece_before": before_ece,
        "ece_after": after_ece,
        "accepted": accepted,
        "threshold": sweep["threshold"],
        "threshold_objective_score": sweep["score"],
    }
    (output_dir / "calibration.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    (output_dir / "threshold.json").write_text(json.dumps({"threshold": sweep["threshold"]}, indent=2), encoding="utf-8")
    return state

