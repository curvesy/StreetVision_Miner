"""Run context helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from roadwork_classifier_v1.config.schema import ExperimentConfig
from roadwork_classifier_v1.data.datasets import load_dataset_with_transforms
from roadwork_classifier_v1.data.transforms import build_eval_transform, build_train_transform
from roadwork_classifier_v1.runtime.guards import assert_min_free_disk, cuda_snapshot
from roadwork_classifier_v1.runtime.verify_stack import write_stack_report
from roadwork_classifier_v1.runtime.versions import write_run_versions


def run_dir(config: ExperimentConfig) -> Path:
    return expand_path(config.run.output_root) / config.run.name


def initialize_run(config: ExperimentConfig) -> Path:
    out = run_dir(config)
    out.mkdir(parents=True, exist_ok=True)
    runtime_root = expand_path(config.run.output_root)
    disk = assert_min_free_disk(runtime_root, config.run.safety.min_free_disk_gb)
    write_json(out / "config.resolved.json", config.model_dump(mode="json"))
    write_stack_report(out / "stack_report.json")
    write_run_versions(out / "versions.json", config_path=out / "config.resolved.json")
    write_json(out / "runtime_preflight.json", {"disk": disk, "cuda": cuda_snapshot()})
    return out


def load_run_datasets(config: ExperimentConfig, output_dir: Path):
    train_transform = build_train_transform(config.model.input_resolution, config.model.input_resolution)
    eval_transform = build_eval_transform(config.model.input_resolution, config.model.input_resolution)
    return load_dataset_with_transforms(
        config.data,
        train_transform=train_transform,
        eval_transform=eval_transform,
        output_dir=output_dir / "preflight",
    )


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def dataset_column(dataset, name: str) -> list[Any]:
    try:
        return list(dataset[name])
    except Exception:
        return ["unknown"] * len(dataset)


def expand_path(value: str | Path) -> Path:
    return Path(os.path.expandvars(str(value))).expanduser()
