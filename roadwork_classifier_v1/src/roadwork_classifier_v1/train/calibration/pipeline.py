"""Calibration and threshold selection pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from roadwork_classifier_v1.eval.metrics import expected_calibration_error, softmax, threshold_sweep
from roadwork_classifier_v1.train.calibration.focal_temperature import FocalTemperatureCalibrator
from roadwork_classifier_v1.train.calibration.platt import PlattCalibrator
from roadwork_classifier_v1.train.calibration.temperature import TemperatureCalibrator


def fit_temperature_and_threshold(
    logits: np.ndarray,
    labels: np.ndarray,
    output_dir: Path,
    ece_gate: float = 0.05,
    *,
    method: str = "temperature",
    objective: str = "mcc",
) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    labels_t = torch.as_tensor(labels, dtype=torch.long)
    before_ece = expected_calibration_error(softmax(logits)[:, 1], labels)
    if method == "none":
        probs = softmax(logits)[:, 1]
        sweep = threshold_sweep(probs, labels, objective=objective)
        state = {
            "method": "none",
            "temperature": 1.0,
            "ece_before": before_ece,
            "ece_after": before_ece,
            "accepted": True,
            "threshold": sweep["threshold"],
            "threshold_objective_score": sweep["score"],
        }
    elif method in {"temperature", "focal_temperature"}:
        calibrator = FocalTemperatureCalibrator() if method == "focal_temperature" else TemperatureCalibrator()
        temperature = calibrator.fit(logits_t, labels_t)
        calibrated = calibrator.transform(logits_t).detach().cpu().numpy()
        probs = softmax(calibrated)[:, 1]
        after_ece = expected_calibration_error(probs, labels)
        sweep = threshold_sweep(probs, labels, objective=objective)
        accepted = after_ece <= max(before_ece, ece_gate)
        state = {
            "method": method,
            "temperature": temperature,
            "ece_before": before_ece,
            "ece_after": after_ece,
            "accepted": accepted,
            "threshold": sweep["threshold"],
            "threshold_objective_score": sweep["score"],
        }
    elif method == "platt":
        calibrator = PlattCalibrator()
        coef, intercept = calibrator.fit(np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=np.int64))
        probs = calibrator.predict_proba(np.asarray(logits, dtype=np.float64))
        after_ece = expected_calibration_error(probs, labels)
        sweep = threshold_sweep(probs, labels, objective=objective)
        accepted = after_ece <= max(before_ece, ece_gate)
        state = {
            "method": method,
            "coef": coef,
            "intercept": intercept,
            "ece_before": before_ece,
            "ece_after": after_ece,
            "accepted": accepted,
            "threshold": sweep["threshold"],
            "threshold_objective_score": sweep["score"],
        }
    elif method in {"enhanced", "cal_attn"}:
        candidates = [
            fit_temperature_and_threshold(
                logits,
                labels,
                output_dir / "focal_temperature",
                ece_gate,
                method="focal_temperature",
                objective=objective,
            ),
            fit_temperature_and_threshold(
                logits,
                labels,
                output_dir / "temperature",
                ece_gate,
                method="temperature",
                objective=objective,
            ),
            fit_temperature_and_threshold(
                logits,
                labels,
                output_dir / "platt",
                ece_gate,
                method="platt",
                objective=objective,
            ),
        ]
        accepted = [item for item in candidates if item["accepted"]]
        best = min(accepted or candidates, key=lambda item: (item["ece_after"], -item["threshold_objective_score"]))
        sweep = {"threshold": best["threshold"], "score": best["threshold_objective_score"]}
        state = {**best, "method": method, "selected_method": best["method"]}
    else:
        raise ValueError(f"Unsupported calibration method: {method}")
    (output_dir / "calibration.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    (output_dir / "threshold.json").write_text(json.dumps({"threshold": sweep["threshold"]}, indent=2), encoding="utf-8")
    return state
