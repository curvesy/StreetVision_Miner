"""Data validation CLI handlers."""

from __future__ import annotations

from pathlib import Path

from roadwork_classifier_v1.config.load import load_experiment_config
from roadwork_classifier_v1.data.datasets import load_dataset_dict
from roadwork_classifier_v1.data.dataset_versions import dataset_version_report
from roadwork_classifier_v1.data.leakage import split_leakage_report
from roadwork_classifier_v1.data.validation import validate_manifest_file
from roadwork_classifier_v1.train.context import expand_path, run_dir


def handle_validate_data(config_path: Path) -> None:
    config = load_experiment_config(config_path)
    datasets = load_dataset_dict(config.data, output_dir=run_dir(config) / "preflight")
    sizes = {split: len(dataset) for split, dataset in datasets.items()}
    manifest_path = expand_path(config.data.manifest_path) if config.data.manifest_path else None
    manifest_report = validate_manifest_file(manifest_path) if manifest_path is not None else None
    print(
        {
            "run_dir": str(run_dir(config)),
            "splits": sizes,
            "dataset_version": dataset_version_report(manifest_path),
            "manifest_validation": manifest_report,
            "leakage": split_leakage_report(datasets),
        }
    )
