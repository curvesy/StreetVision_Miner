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
from roadwork_classifier_v1.eval.evaluator import load_model_from_artifact
from roadwork_classifier_v1.eval.metrics import compute_binary_metrics
from roadwork_classifier_v1.export.model_card import write_model_card
from roadwork_classifier_v1.export.writer import write_export_tree
from roadwork_classifier_v1.models.cradio import build_cradiov4, freeze_backbone, unfreeze_last_n_blocks
from roadwork_classifier_v1.models.peft.apply import apply_lora_to_backbone
from roadwork_classifier_v1.models.peft.checkpoint import load_peft_artifact, save_peft_artifact
from roadwork_classifier_v1.runtime.memory import append_memory_snapshot
from roadwork_classifier_v1.runtime.registry import append_registry_row
from roadwork_classifier_v1.runtime.verify_stack import write_stack_report
from roadwork_classifier_v1.runtime.versions import write_run_versions
from roadwork_classifier_v1.train.artifacts import (
    candidate_dir,
    promoted_dir,
    save_ema_full_model_candidate,
    save_ema_peft_candidate,
    save_full_model_candidate,
    save_peft_candidate,
    stage_dir,
    write_artifact_metadata,
)
from roadwork_classifier_v1.train.calibration.pipeline import fit_temperature_and_threshold
from roadwork_classifier_v1.train.calibration.domain import fit_domain_aware_calibration
from roadwork_classifier_v1.train.callbacks import EMACallback
from roadwork_classifier_v1.train.checkpointing import latest_valid_checkpoint, write_peft_proof
from roadwork_classifier_v1.train.ema import EMA
from roadwork_classifier_v1.train.promotion import choose_winner, promote_directory
from roadwork_classifier_v1.train.sentinels import write_stage_sentinel
from roadwork_classifier_v1.train.stages.lp import load_head_state, lp_passed, save_head_state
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
    write_peft_proof(
        stage_dir(run_dir, "smoke") / "peft_proof.json",
        model,
        "smoke",
        optimizer=trainer.optimizer,
        compile_enabled=config.model.torch_compile,
        gradient_checkpointing=config.model.gradient_checkpointing,
        target_modules=config.peft.target_modules,
    )
    trainer.train()
    metrics = dict(trainer.evaluate())
    save_peft_artifact(model, run_dir / "smoke" / "peft_roundtrip")
    write_stage_sentinel(run_dir, "smoke", {"metrics": metrics})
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
    write_stage_sentinel(run_dir, "lp", {"metrics": metrics, "head_state": str(head_path)})
    return head_path


def run_stage1_stage(config: ExperimentConfig, datasets=None, lp_head: Path | None = None) -> tuple[Path, dict[str, float]]:
    run_dir = _run_dir(config)
    datasets = datasets or _load_data(config, run_dir)
    _processor, model = build_cradiov4(config.model)
    append_memory_snapshot(run_dir / "memory.jsonl", "stage1", "post_model_build")
    if lp_head is not None:
        load_head_state(model, lp_head)
    model = apply_lora_to_backbone(model, config.peft, output_dir=run_dir / "stage1")
    ema = EMA(model, decay=config.train.ema.decay) if config.train.ema.enabled else None
    trainer = build_trainer(
        model,
        config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val_model"],
        collator=StandardCollator(),
        stage="stage1",
        callbacks=[EMACallback(ema)] if ema is not None else None,
    )
    write_peft_proof(
        stage_dir(run_dir, "stage1") / "peft_proof.json",
        model,
        "stage1",
        optimizer=trainer.optimizer,
        compile_enabled=config.model.torch_compile,
        gradient_checkpointing=config.model.gradient_checkpointing,
        target_modules=config.peft.target_modules,
    )
    checkpoint = latest_valid_checkpoint(stage_dir(run_dir, "stage1"))
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    raw_metrics = dict(trainer.evaluate())
    raw_artifact = save_peft_candidate(model, candidate_dir(run_dir, "stage1", "raw"))
    ema_metrics = None
    ema_artifact = None
    if ema is not None:
        ema_artifact = save_ema_peft_candidate(model, ema, candidate_dir(run_dir, "stage1", "ema"))
        ema_model = load_model_from_artifact(config, ema_artifact / "peft_adapter")
        ema_trainer = build_trainer(
            ema_model,
            config,
            train_dataset=datasets["train"],
            eval_dataset=datasets["val_model"],
            collator=StandardCollator(),
            stage="eval",
        )
        ema_metrics = dict(ema_trainer.evaluate())
    winner = choose_winner(raw_metrics, ema_metrics)
    artifact = promote_directory(raw_artifact if winner == "raw" else ema_artifact / "peft_adapter", promoted_dir(run_dir, "stage1"))
    write_artifact_metadata(
        raw_artifact if winner == "raw" else ema_artifact,
        {"stage": "stage1", "winner": winner, "raw_metrics": raw_metrics, "ema_metrics": ema_metrics},
    )
    write_stage_sentinel(
        run_dir,
        "stage1",
        {
            "winner": winner,
            "artifact": str(artifact),
            "artifact_raw": str(raw_artifact),
            "artifact_ema": str(ema_artifact / "peft_adapter") if ema_artifact is not None else None,
            "metrics_raw": raw_metrics,
            "metrics_ema": ema_metrics,
            "ema_updates": ema.num_updates if ema is not None else 0,
        },
    )
    return artifact, (ema_metrics if winner == "ema" and ema_metrics is not None else raw_metrics)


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
    ema = EMA(model, decay=config.train.ema.decay) if config.train.ema.enabled else None
    trainer = build_trainer(
        model,
        config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val_model"],
        collator=StandardCollator(),
        stage="stage2",
        callbacks=[EMACallback(ema)] if ema is not None else None,
    )
    trainer.train()
    raw_metrics = dict(trainer.evaluate())
    raw_artifact = save_full_model_candidate(model, candidate_dir(run_dir, "stage2_partial", "raw"))
    ema_metrics = None
    ema_artifact = None
    if ema is not None:
        ema_artifact = save_ema_full_model_candidate(model, ema, candidate_dir(run_dir, "stage2_partial", "ema"))
        ema_model = load_model_from_artifact(config, ema_artifact)
        ema_trainer = build_trainer(
            ema_model,
            config,
            train_dataset=datasets["train"],
            eval_dataset=datasets["val_model"],
            collator=StandardCollator(),
            stage="eval",
        )
        ema_metrics = dict(ema_trainer.evaluate())
    winner = choose_winner(raw_metrics, ema_metrics)
    artifact = promote_directory(raw_artifact if winner == "raw" else ema_artifact, promoted_dir(run_dir, "stage2_partial"))
    write_stage_sentinel(
        run_dir,
        "stage2",
        {
            "winner": winner,
            "artifact": str(artifact),
            "artifact_raw": str(raw_artifact),
            "artifact_ema": str(ema_artifact) if ema_artifact is not None else None,
            "metrics_raw": raw_metrics,
            "metrics_ema": ema_metrics,
            "ema_updates": ema.num_updates if ema is not None else 0,
        },
    )
    append_memory_snapshot(run_dir / "memory.jsonl", "stage2", "post_full_model_save")
    return artifact, (ema_metrics if winner == "ema" and ema_metrics is not None else raw_metrics)


def calibrate_evaluate_export(
    config: ExperimentConfig,
    datasets=None,
    artifact: Path | None = None,
    train_metrics: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    run_dir = _run_dir(config)
    datasets = datasets or _load_data(config, run_dir)
    artifact = artifact or _select_final_artifact(run_dir)
    model = load_model_from_artifact(config, artifact)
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
def _select_final_artifact(run_dir: Path) -> Path:
    stage2_sentinel = run_dir / "stage2_complete.json"
    if stage2_sentinel.exists():
        assert_stage2_artifact_if_complete(run_dir)
        return promoted_dir(run_dir, "stage2_partial")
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
