"""End-to-end C-RADIOv4 training pipeline.

This module is the v1 replacement for the old monolithic runner. It keeps the
same operational stages, but each stage owns its own directory and sentinel so
resume/evaluation can never confuse LP, PEFT, and partial-unfreeze artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from roadwork_classifier_v1.config.schema import ExperimentConfig
from roadwork_classifier_v1.data.collators import StandardCollator
from roadwork_classifier_v1.data.datasets import load_dataset_with_transforms
from roadwork_classifier_v1.data.transforms import build_eval_transform, build_train_transform
from roadwork_classifier_v1.eval.metrics import compute_binary_metrics, softmax
from roadwork_classifier_v1.export.model_card import write_model_card
from roadwork_classifier_v1.export.writer import write_export_tree
from roadwork_classifier_v1.models.cradio import build_cradiov4, freeze_backbone, unfreeze_last_n_blocks
from roadwork_classifier_v1.models.peft.apply import apply_lora_to_backbone
from roadwork_classifier_v1.models.peft.checkpoint import load_peft_artifact, save_peft_artifact
from roadwork_classifier_v1.runtime.memory import append_memory_snapshot
from roadwork_classifier_v1.runtime.registry import append_registry_row
from roadwork_classifier_v1.runtime.verify_stack import write_stack_report
from roadwork_classifier_v1.runtime.versions import write_run_versions
from roadwork_classifier_v1.train.calibration.pipeline import fit_temperature_and_threshold
from roadwork_classifier_v1.train.calibration.domain import fit_domain_aware_calibration
from roadwork_classifier_v1.train.stages.lp import load_head_state, lp_passed, save_head_state
from roadwork_classifier_v1.train.stages.stage1_peft import latest_valid_stage1_checkpoint
from roadwork_classifier_v1.train.stages.stage2_partial import assert_stage2_artifact_if_complete
from roadwork_classifier_v1.train.trainer_factory import build_trainer


def run_full_pipeline(config: ExperimentConfig) -> dict[str, Any]:
    """Run preflight -> optional smoke -> LP -> Stage 1 -> calibration -> export."""
    run_dir = _run_dir(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "config.resolved.json", config.model_dump(mode="json"))
    write_stack_report(run_dir / "stack_report.json")
    write_run_versions(run_dir / "versions.json", extra_files=[])

    datasets = _load_data(config, run_dir)
    if config.train.smoke.enabled:
        run_smoke_stage(config, datasets)

    lp_head = run_lp_stage(config, datasets) if config.train.lp.enabled else None
    stage1_artifact, stage1_metrics = run_stage1_stage(config, datasets, lp_head)

    final_artifact = stage1_artifact
    if config.train.stage2.enabled:
        final_artifact, stage1_metrics = run_stage2_stage(config, datasets, stage1_artifact)

    calib_state, test_metrics = calibrate_evaluate_export(config, datasets, final_artifact, stage1_metrics)
    append_registry_row(
        run_dir / "registry.csv",
        {
            "run_name": config.run.name,
            "feature_mode": config.model.feature_mode,
            "peft": config.peft.method,
            "mcc": test_metrics.get("mcc", ""),
            "natix_reward": test_metrics.get("natix_reward", ""),
            "threshold": calib_state.get("threshold", ""),
        },
    )
    _write_json(run_dir / "pipeline_complete.json", {"status": "complete", "test_metrics": test_metrics})
    return {"calibration": calib_state, "test": test_metrics, "artifact": str(final_artifact)}


def run_smoke_stage(config: ExperimentConfig, datasets=None) -> dict[str, float]:
    run_dir = _run_dir(config)
    datasets = datasets or _load_data(config, run_dir)
    _processor, model = build_cradiov4(config.model)
    append_memory_snapshot(run_dir / "memory.jsonl", "smoke", "post_model_build")
    model = apply_lora_to_backbone(model, config.peft, output_dir=run_dir / "smoke")
    trainer = build_trainer(
        model,
        config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val_model"],
        collator=StandardCollator(),
        stage="smoke",
    )
    trainer.train()
    metrics = dict(trainer.evaluate())
    save_peft_artifact(model, run_dir / "smoke" / "peft_roundtrip")
    _write_json(run_dir / "smoke" / "smoke_complete.json", {"metrics": metrics})
    return metrics


def run_lp_stage(config: ExperimentConfig, datasets=None) -> Path:
    run_dir = _run_dir(config)
    datasets = datasets or _load_data(config, run_dir)
    _processor, model = build_cradiov4(config.model)
    append_memory_snapshot(run_dir / "memory.jsonl", "lp", "post_model_build")
    freeze_backbone(model)
    trainer = build_trainer(
        model,
        config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val_model"],
        collator=StandardCollator(),
        stage="lp",
    )
    trainer.train()
    metrics = dict(trainer.evaluate())
    if not lp_passed(metrics):
        raise RuntimeError(f"LP sanity gate failed: {metrics}")
    head_path = save_head_state(model, run_dir)
    _write_json(run_dir / "lp" / "lp_complete.json", {"metrics": metrics, "head_state": str(head_path)})
    return head_path


def run_stage1_stage(config: ExperimentConfig, datasets=None, lp_head: Path | None = None) -> tuple[Path, dict[str, float]]:
    run_dir = _run_dir(config)
    datasets = datasets or _load_data(config, run_dir)
    _processor, model = build_cradiov4(config.model)
    append_memory_snapshot(run_dir / "memory.jsonl", "stage1", "post_model_build")
    if lp_head is not None:
        load_head_state(model, lp_head)
    model = apply_lora_to_backbone(model, config.peft, output_dir=run_dir / "stage1")
    trainer = build_trainer(
        model,
        config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val_model"],
        collator=StandardCollator(),
        stage="stage1",
    )
    checkpoint = latest_valid_stage1_checkpoint(run_dir)
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    metrics = dict(trainer.evaluate())
    artifact = run_dir / "stage1_best"
    save_peft_artifact(model, artifact)
    _write_json(run_dir / "stage1_complete.json", {"metrics": metrics, "artifact": str(artifact)})
    return artifact, metrics


def run_stage2_stage(
    config: ExperimentConfig,
    datasets=None,
    stage1_artifact: Path | None = None,
) -> tuple[Path, dict[str, float]]:
    run_dir = _run_dir(config)
    datasets = datasets or _load_data(config, run_dir)
    if stage1_artifact is None:
        stage1_artifact = run_dir / "stage1_best"
    _processor, model = build_cradiov4(config.model)
    model = load_peft_artifact(model, stage1_artifact, merge=True)
    unfreeze_last_n_blocks(model, config.train.stage2.unfreeze_last_n)
    append_memory_snapshot(run_dir / "memory.jsonl", "stage2", "post_model_build")
    trainer = build_trainer(
        model,
        config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val_model"],
        collator=StandardCollator(),
        stage="stage2",
    )
    trainer.train()
    metrics = dict(trainer.evaluate())
    artifact = run_dir / "stage2_partial"
    artifact.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), artifact / "full_model.pt")
    _write_json(run_dir / "stage2_complete.json", {"metrics": metrics, "artifact": str(artifact)})
    append_memory_snapshot(run_dir / "memory.jsonl", "stage2", "post_full_model_save")
    return artifact, metrics


def calibrate_evaluate_export(
    config: ExperimentConfig,
    datasets=None,
    artifact: Path | None = None,
    train_metrics: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    run_dir = _run_dir(config)
    datasets = datasets or _load_data(config, run_dir)
    artifact = artifact or _select_final_artifact(run_dir)
    model = _load_model_for_artifact(config, artifact)
    trainer = build_trainer(
        model,
        config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val_model"],
        collator=StandardCollator(),
        stage="eval",
    )
    calib_pred = trainer.predict(datasets["val_calib"])
    calib_logits = np.asarray(calib_pred.predictions)
    calib_labels = np.asarray(calib_pred.label_ids)
    if config.calibration.method in {"domain_aware", "enhanced"}:
        calib_state = fit_domain_aware_calibration(
            calib_logits,
            calib_labels,
            _dataset_column(datasets["val_calib"], "domain_type"),
            run_dir / "calibration",
            ece_gate=config.calibration.acceptance_ece,
        )
        threshold = float(calib_state["global"]["threshold"])
    else:
        calib_state = fit_temperature_and_threshold(
            calib_logits,
            calib_labels,
            run_dir / "calibration",
            ece_gate=config.calibration.acceptance_ece,
        )
        threshold = float(calib_state["threshold"])

    test_pred = trainer.predict(datasets["test"])
    test_logits = np.asarray(test_pred.predictions)
    test_labels = np.asarray(test_pred.label_ids)
    test_metrics = compute_binary_metrics(test_logits, test_labels, threshold=threshold)
    _write_json(run_dir / "test_metrics.json", test_metrics)

    export_dir = run_dir / "export"
    write_export_tree(
        export_dir,
        model,
        config,
        threshold=threshold,
        metrics={**(train_metrics or {}), **test_metrics},
        calibration_state=calib_state,
    )
    write_model_card(export_dir / "MODEL_CARD.md", config, {**(train_metrics or {}), **test_metrics})
    return calib_state, test_metrics


def _load_data(config: ExperimentConfig, run_dir: Path):
    train_transform = build_train_transform(config.model.input_resolution, config.model.input_resolution)
    eval_transform = build_eval_transform(config.model.input_resolution, config.model.input_resolution)
    return load_dataset_with_transforms(
        config.data,
        train_transform=train_transform,
        eval_transform=eval_transform,
        output_dir=run_dir / "preflight",
    )


def _load_model_for_artifact(config: ExperimentConfig, artifact: Path):
    _processor, model = build_cradiov4(config.model)
    if (artifact / "full_model.pt").exists():
        state = torch.load(artifact / "full_model.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(state, strict=False)
        return model
    return load_peft_artifact(model, artifact, merge=False)


def _select_final_artifact(run_dir: Path) -> Path:
    stage2_sentinel = run_dir / "stage2_complete.json"
    if stage2_sentinel.exists():
        assert_stage2_artifact_if_complete(run_dir)
        return run_dir / "stage2_partial"
    if (run_dir / "stage1_best").exists():
        return run_dir / "stage1_best"
    raise FileNotFoundError(f"No final artifact found in {run_dir}")


def _run_dir(config: ExperimentConfig) -> Path:
    return Path(config.run.output_root) / config.run.name


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _dataset_column(dataset, name: str) -> list[Any]:
    try:
        return list(dataset[name])
    except Exception:
        return ["unknown"] * len(dataset)
