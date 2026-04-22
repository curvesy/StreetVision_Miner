"""End-to-end C-RADIOv4 training pipeline orchestration."""

from __future__ import annotations

from pathlib import Path

from roadwork_classifier_v1.config.schema import ExperimentConfig
from roadwork_classifier_v1.data.collators import StandardCollator
from roadwork_classifier_v1.eval.evaluator import load_model_from_artifact
from roadwork_classifier_v1.models.cradio import build_cradiov4, freeze_backbone, unfreeze_last_n_blocks
from roadwork_classifier_v1.models.peft.apply import apply_lora_to_backbone
from roadwork_classifier_v1.models.peft.checkpoint import load_peft_artifact, save_peft_artifact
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
from roadwork_classifier_v1.train.callbacks import EMACallback, EMAArtifactSnapshotCallback
from roadwork_classifier_v1.train.checkpointing import latest_valid_checkpoint, write_peft_proof
from roadwork_classifier_v1.train.context import initialize_run, load_run_datasets, run_dir, write_json
from roadwork_classifier_v1.train.ema import EMA
from roadwork_classifier_v1.train.promotion import choose_winner, promote_directory, score_payload
from roadwork_classifier_v1.train.sentinels import write_stage_sentinel
from roadwork_classifier_v1.train.stages.evaluate import calibrate_evaluate_export
from roadwork_classifier_v1.train.stages.soup import explicit_stage_candidates, run_soup_stage
from roadwork_classifier_v1.train.stages.lp import load_head_state, lp_passed, save_head_state
from roadwork_classifier_v1.train.stages.stage2_partial import assert_stage2_artifact_if_complete
from roadwork_classifier_v1.train.telemetry import append_run_registry, record_memory
from roadwork_classifier_v1.train.trainer_factory import build_trainer
from roadwork_classifier_v1.runtime.guards import assert_stage_start_vram, reset_cuda_allocator_state


def run_full_pipeline(config: ExperimentConfig) -> dict[str, object]:
    """Run preflight -> optional smoke -> LP -> Stage 1 -> calibration -> export."""
    out = initialize_run(config)
    datasets = load_run_datasets(config, out)
    if config.train.smoke.enabled:
        run_smoke_stage(config, datasets)

    lp_head = run_lp_stage(config, datasets) if config.train.lp.enabled else None
    stage1_artifact, stage1_metrics = run_stage1_stage(config, datasets, lp_head)

    final_artifact = stage1_artifact
    if config.train.stage2.enabled:
        final_artifact, stage1_metrics = run_stage2_stage(config, datasets, stage1_artifact)

    final_artifact, stage1_metrics = run_post_training_soup(config, datasets, final_artifact, stage1_metrics)
    calib_state, test_metrics = calibrate_evaluate_export(config, datasets, final_artifact, out, stage1_metrics)
    threshold = calib_state["global"]["threshold"] if "global" in calib_state else calib_state.get("threshold", "")
    append_run_registry(
        out / "registry.csv",
        run_name=config.run.name,
        feature_mode=config.model.feature_mode,
        peft_method=config.peft.method,
        metrics=test_metrics,
        threshold=threshold,
    )
    write_json(out / "pipeline_complete.json", {"status": "complete", "test_metrics": test_metrics})
    return {"calibration": calib_state, "test": test_metrics, "artifact": str(final_artifact)}


def run_smoke_stage(config: ExperimentConfig, datasets=None) -> dict[str, float]:
    out = run_dir(config)
    datasets = datasets or load_run_datasets(config, out)
    _processor, model = build_cradiov4(config.model)
    record_memory(out / "memory.jsonl", "smoke", "post_model_build")
    reset_cuda_allocator_state()
    assert_stage_start_vram(config.run.safety.min_free_vram_gb, "smoke")
    model = apply_lora_to_backbone(model, config.peft, output_dir=out / "smoke")
    trainer = build_trainer(
        model,
        config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val_model"],
        collator=StandardCollator(),
        stage="smoke",
    )
    write_peft_proof(
        stage_dir(out, "smoke") / "peft_proof.json",
        model,
        "smoke",
        optimizer=trainer.optimizer,
        compile_enabled=config.model.torch_compile,
        gradient_checkpointing=config.model.gradient_checkpointing,
        target_modules=config.peft.target_modules,
    )
    trainer.train()
    metrics = dict(trainer.evaluate())
    save_peft_artifact(model, out / "smoke" / "peft_roundtrip")
    write_stage_sentinel(out, "smoke", {"metrics": metrics})
    return metrics


def run_lp_stage(config: ExperimentConfig, datasets=None) -> Path:
    out = run_dir(config)
    datasets = datasets or load_run_datasets(config, out)
    _processor, model = build_cradiov4(config.model)
    record_memory(out / "memory.jsonl", "lp", "post_model_build")
    reset_cuda_allocator_state()
    assert_stage_start_vram(config.run.safety.min_free_vram_gb, "lp")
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
    head_path = save_head_state(model, out)
    write_stage_sentinel(out, "lp", {"metrics": metrics, "head_state": str(head_path)})
    return head_path


def run_stage1_stage(config: ExperimentConfig, datasets=None, lp_head: Path | None = None) -> tuple[Path, dict[str, float]]:
    out = run_dir(config)
    datasets = datasets or load_run_datasets(config, out)
    _processor, model = build_cradiov4(config.model)
    record_memory(out / "memory.jsonl", "stage1", "post_model_build")
    reset_cuda_allocator_state()
    assert_stage_start_vram(config.run.safety.min_free_vram_gb, "stage1")
    if lp_head is not None:
        load_head_state(model, lp_head)
    model = apply_lora_to_backbone(model, config.peft, output_dir=out / "stage1")
    ema = EMA(model, decay=config.train.ema.decay) if config.train.ema.enabled else None
    callbacks = []
    if ema is not None:
        callbacks.append(EMACallback(ema))
        if config.train.ema.snapshot_enabled:
            callbacks.append(
                EMAArtifactSnapshotCallback(
                    ema=ema,
                    snapshots_dir=stage_dir(out, "stage1") / "snapshots",
                    save_candidate=save_ema_peft_candidate,
                    stage_name="stage1",
                    max_keep=max(config.train.ema.snapshot_max_keep, config.soup.top_k),
                    start_ratio=config.train.ema.snapshot_start_ratio,
                    every_save=config.train.ema.snapshot_every_save,
                )
            )
    trainer = build_trainer(
        model,
        config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val_model"],
        collator=StandardCollator(),
        stage="stage1",
        callbacks=callbacks or None,
    )
    write_peft_proof(
        stage_dir(out, "stage1") / "peft_proof.json",
        model,
        "stage1",
        optimizer=trainer.optimizer,
        compile_enabled=config.model.torch_compile,
        gradient_checkpointing=config.model.gradient_checkpointing,
        target_modules=config.peft.target_modules,
    )
    checkpoint = latest_valid_checkpoint(stage_dir(out, "stage1"))
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    raw_metrics = dict(trainer.evaluate())
    raw_artifact = save_peft_candidate(model, candidate_dir(out, "stage1", "raw"))
    ema_metrics = None
    ema_artifact = None
    if ema is not None:
        stored = ema.store(model)
        ema.copy_to(model)
        ema_metrics = dict(trainer.evaluate())
        ema.restore(model, stored)
        ema_artifact = save_ema_peft_candidate(model, ema, candidate_dir(out, "stage1", "ema"))
    winner = choose_winner(raw_metrics, ema_metrics)
    artifact = promote_directory(raw_artifact if winner == "raw" else ema_artifact, promoted_dir(out, "stage1"))
    write_artifact_metadata(
        raw_artifact if winner == "raw" else ema_artifact,
        {"stage": "stage1", "winner": winner, "raw_metrics": raw_metrics, "ema_metrics": ema_metrics},
    )
    write_stage_sentinel(
        out,
        "stage1",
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
    return artifact, (ema_metrics if winner == "ema" and ema_metrics is not None else raw_metrics)


def run_post_training_soup(
    config: ExperimentConfig,
    datasets,
    current_artifact: Path,
    current_metrics: dict[str, float],
) -> tuple[Path, dict[str, float]]:
    if config.soup.method == "none":
        return current_artifact, current_metrics

    out = run_dir(config)
    stage = "stage2_partial" if config.train.stage2.enabled else "stage1"
    candidates = explicit_stage_candidates(out, stage)
    if len(candidates) < 2:
        return current_artifact, current_metrics

    soup_root = out / f"{stage}_soup"
    soup_artifact, soup_metrics, soup_report = run_soup_stage(
        config,
        datasets,
        candidates,
        soup_root / config.soup.method,
        stage_label=stage,
    )
    comparison = {
        "single_best_artifact": str(current_artifact),
        "single_best_metrics": current_metrics,
        "soup_artifact": str(soup_artifact),
        "soup_metrics": soup_metrics,
        "winner": "soup" if score_payload(soup_metrics) >= score_payload(current_metrics) else "single_best",
        "soup_report": soup_report,
    }
    write_json(soup_root / "comparison.json", comparison)
    if score_payload(soup_metrics) >= score_payload(current_metrics):
        promoted = promote_directory(soup_artifact, out / f"{stage}_soup_best")
        return promoted, soup_metrics
    return current_artifact, current_metrics


def run_stage2_stage(
    config: ExperimentConfig,
    datasets=None,
    stage1_artifact: Path | None = None,
) -> tuple[Path, dict[str, float]]:
    out = run_dir(config)
    datasets = datasets or load_run_datasets(config, out)
    if stage1_artifact is None:
        stage1_artifact = out / "stage1_best"
    _processor, model = build_cradiov4(config.model)
    model = load_peft_artifact(model, stage1_artifact, merge=True)
    unfreeze_last_n_blocks(model, config.train.stage2.unfreeze_last_n)
    record_memory(out / "memory.jsonl", "stage2", "post_model_build")
    reset_cuda_allocator_state()
    assert_stage_start_vram(
        config.run.safety.min_free_vram_gb + config.run.safety.stage_start_reserved_headroom_gb,
        "stage2",
    )
    ema = EMA(model, decay=config.train.ema.decay) if config.train.ema.enabled else None
    callbacks = []
    if ema is not None:
        callbacks.append(EMACallback(ema))
        if config.train.ema.snapshot_enabled:
            callbacks.append(
                EMAArtifactSnapshotCallback(
                    ema=ema,
                    snapshots_dir=stage_dir(out, "stage2_partial") / "snapshots",
                    save_candidate=save_ema_full_model_candidate,
                    stage_name="stage2_partial",
                    max_keep=max(config.train.ema.snapshot_max_keep, config.soup.top_k),
                    start_ratio=config.train.ema.snapshot_start_ratio,
                    every_save=config.train.ema.snapshot_every_save,
                )
            )
    trainer = build_trainer(
        model,
        config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val_model"],
        collator=StandardCollator(),
        stage="stage2",
        callbacks=callbacks or None,
    )
    checkpoint = latest_valid_checkpoint(stage_dir(out, "stage2"))
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    raw_metrics = dict(trainer.evaluate())
    raw_artifact = save_full_model_candidate(model, candidate_dir(out, "stage2_partial", "raw"))
    ema_metrics = None
    ema_artifact = None
    if ema is not None:
        stored = ema.store(model)
        ema.copy_to(model)
        ema_metrics = dict(trainer.evaluate())
        ema.restore(model, stored)
        ema_artifact = save_ema_full_model_candidate(model, ema, candidate_dir(out, "stage2_partial", "ema"))
    winner = choose_winner(raw_metrics, ema_metrics)
    artifact = promote_directory(raw_artifact if winner == "raw" else ema_artifact, promoted_dir(out, "stage2_partial"))
    write_stage_sentinel(
        out,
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
    record_memory(out / "memory.jsonl", "stage2", "post_full_model_save")
    return artifact, (ema_metrics if winner == "ema" and ema_metrics is not None else raw_metrics)
def select_final_artifact(run_dir: Path) -> Path:
    stage2_sentinel = run_dir / "stage2_complete.json"
    if stage2_sentinel.exists():
        assert_stage2_artifact_if_complete(run_dir)
        return promoted_dir(run_dir, "stage2_partial")
    if (run_dir / "stage1_best").exists():
        return run_dir / "stage1_best"
    raise FileNotFoundError(f"No final artifact found in {run_dir}")
