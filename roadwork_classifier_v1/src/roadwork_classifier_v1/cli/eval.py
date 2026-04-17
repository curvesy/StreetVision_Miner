"""Evaluation and calibration CLI handlers."""

from __future__ import annotations

from pathlib import Path

from roadwork_classifier_v1.config.load import load_experiment_config
from roadwork_classifier_v1.train.context import load_run_datasets, run_dir
from roadwork_classifier_v1.train.pipeline import select_final_artifact
from roadwork_classifier_v1.train.stages.evaluate import calibrate_evaluate_export


def handle_eval(config_path: Path) -> None:
    config = load_experiment_config(config_path)
    datasets = load_run_datasets(config, run_dir(config))
    artifact = select_final_artifact(run_dir(config))
    print(calibrate_evaluate_export(config, datasets, artifact, run_dir(config)))
