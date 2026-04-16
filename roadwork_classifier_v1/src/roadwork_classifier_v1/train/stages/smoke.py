"""Smoke stage compatibility wrapper."""

from __future__ import annotations

from roadwork_classifier_v1.config.schema import ExperimentConfig


def run_smoke(config: ExperimentConfig) -> dict:
    from roadwork_classifier_v1.train.pipeline import run_smoke_stage

    return run_smoke_stage(config)
