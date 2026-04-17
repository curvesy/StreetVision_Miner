"""Training-stage CLI handlers."""

from __future__ import annotations

from pathlib import Path

from roadwork_classifier_v1.config.load import load_experiment_config
from roadwork_classifier_v1.train.pipeline import (
    run_full_pipeline,
    run_lp_stage,
    run_smoke_stage,
    run_stage1_stage,
    run_stage2_stage,
)


def handle_smoke(config_path: Path) -> None:
    print(run_smoke_stage(load_experiment_config(config_path)))


def handle_lp(config_path: Path) -> None:
    print(run_lp_stage(load_experiment_config(config_path)))


def handle_stage1(config_path: Path) -> None:
    print(run_stage1_stage(load_experiment_config(config_path)))


def handle_stage2(config_path: Path) -> None:
    print(run_stage2_stage(load_experiment_config(config_path)))


def handle_train(config_path: Path) -> None:
    print(run_full_pipeline(load_experiment_config(config_path)))
