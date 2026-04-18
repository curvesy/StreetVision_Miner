"""Post-training evaluation and export helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from roadwork_classifier_v1.config.schema import ExperimentConfig
from roadwork_classifier_v1.eval.evaluator import load_model_from_artifact, predict_artifact_on_split
from roadwork_classifier_v1.eval.metrics import compute_binary_metrics
from roadwork_classifier_v1.export.model_card import write_model_card
from roadwork_classifier_v1.export.writer import write_export_tree
from roadwork_classifier_v1.train.calibration.domain import fit_domain_aware_calibration
from roadwork_classifier_v1.train.calibration.pipeline import fit_temperature_and_threshold
from roadwork_classifier_v1.train.context import dataset_column, write_json


def calibrate_evaluate_export(
    config: ExperimentConfig,
    datasets,
    artifact: Path,
    run_dir: Path,
    train_metrics: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    model = load_model_from_artifact(config, artifact)
    calib_logits, calib_labels = predict_artifact_on_split(config, datasets, artifact, "val_calib")
    if config.calibration.method in {"domain_aware", "enhanced"}:
        calib_state = fit_domain_aware_calibration(
            calib_logits,
            calib_labels,
            dataset_column(datasets["val_calib"], "domain_type"),
            run_dir / "calibration",
            ece_gate=config.calibration.acceptance_ece,
            method="enhanced" if config.calibration.method == "enhanced" else "temperature",
            objective=config.calibration.threshold_objective,
        )
        threshold = float(calib_state["global"]["threshold"])
    else:
        calib_state = fit_temperature_and_threshold(
            calib_logits,
            calib_labels,
            run_dir / "calibration",
            ece_gate=config.calibration.acceptance_ece,
            method=config.calibration.method,
            objective=config.calibration.threshold_objective,
        )
        threshold = float(calib_state["threshold"])

    test_logits, test_labels = predict_artifact_on_split(config, datasets, artifact, "test")
    test_metrics = compute_binary_metrics(test_logits, test_labels, threshold=threshold)
    write_json(run_dir / "test_metrics.json", test_metrics)

    export_dir = run_dir / "export"
    merged_metrics = {**(train_metrics or {}), **test_metrics}
    manifest = write_export_tree(
        export_dir,
        model,
        config,
        threshold=threshold,
        metrics=merged_metrics,
        calibration_state=calib_state,
    )
    write_model_card(export_dir / "MODEL_CARD.md", manifest)
    return calib_state, test_metrics
