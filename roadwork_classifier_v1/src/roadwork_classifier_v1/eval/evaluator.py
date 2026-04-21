"""Artifact evaluation helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from roadwork_classifier_v1.config.schema import ExperimentConfig
from roadwork_classifier_v1.data.collators import StandardCollator
from roadwork_classifier_v1.eval.metrics import compute_binary_metrics
from roadwork_classifier_v1.infer.tta import aggregate_selective_tta, validate_tta_view
from roadwork_classifier_v1.models.cradio import build_cradiov4
from roadwork_classifier_v1.models.peft.checkpoint import load_peft_artifact
from roadwork_classifier_v1.train.trainer_factory import build_trainer


ArtifactType = Literal["auto", "peft", "full"]
logger = logging.getLogger(__name__)


def load_model_from_artifact(
    config: ExperimentConfig,
    artifact: Path,
    *,
    expected_artifact_type: ArtifactType = "auto",
    expected_stage: str | None = None,
):
    _processor, model = build_cradiov4(config.model)
    _validate_artifact_contract(artifact, expected_artifact_type, expected_stage)
    if (artifact / "full_model.pt").exists():
        import torch

        state = torch.load(artifact / "full_model.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(state, strict=False)
        return model
    return load_peft_artifact(model, artifact, merge=False)


def evaluate_artifact(
    config: ExperimentConfig,
    datasets,
    artifact: Path,
    threshold: float | None = None,
    *,
    expected_artifact_type: ArtifactType = "auto",
    expected_stage: str | None = None,
) -> dict[str, float]:
    logits, labels = predict_artifact_on_split(
        config,
        datasets,
        artifact,
        "val_model",
        expected_artifact_type=expected_artifact_type,
        expected_stage=expected_stage,
    )
    return compute_binary_metrics(logits, labels, threshold=threshold)


def evaluate_artifact_on_split(
    config: ExperimentConfig,
    datasets,
    artifact: Path,
    split: str,
    threshold: float | None = None,
    *,
    expected_artifact_type: ArtifactType = "auto",
    expected_stage: str | None = None,
) -> dict[str, float]:
    logits, labels = predict_artifact_on_split(
        config,
        datasets,
        artifact,
        split,
        expected_artifact_type=expected_artifact_type,
        expected_stage=expected_stage,
    )
    return compute_binary_metrics(logits, labels, threshold=threshold)


def predict_artifact_on_split(
    config: ExperimentConfig,
    datasets,
    artifact: Path,
    split: str,
    *,
    expected_artifact_type: ArtifactType = "auto",
    expected_stage: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    model = load_model_from_artifact(
        config,
        artifact,
        expected_artifact_type=expected_artifact_type,
        expected_stage=expected_stage,
    )
    model = _prepare_model_for_inference(model)
    if config.tta.enabled:
        allowed_views = _select_allowed_tta_views(model, datasets, config, split)
        return _predict_with_tta(model, datasets[split], config, allowed_view_names=allowed_views)
    trainer = build_trainer(
        model,
        config,
        train_dataset=datasets["train"],
        eval_dataset=datasets[split],
        collator=StandardCollator(),
        stage="eval",
    )
    pred = trainer.predict(datasets[split])
    return np.asarray(pred.predictions), np.asarray(pred.label_ids)


def _validate_artifact_contract(artifact: Path, expected_artifact_type: ArtifactType, expected_stage: str | None) -> None:
    has_full = (artifact / "full_model.pt").exists()
    has_peft = (artifact / "backbone_adapter").exists()

    if expected_artifact_type == "full" and not has_full:
        raise FileNotFoundError(f"Expected full-model artifact at {artifact}, but full_model.pt is missing.")
    if expected_artifact_type == "peft" and not has_peft:
        raise FileNotFoundError(f"Expected PEFT artifact at {artifact}, but backbone_adapter is missing.")
    if expected_artifact_type == "auto" and not (has_full or has_peft):
        raise FileNotFoundError(f"Artifact at {artifact} is neither a full-model nor PEFT artifact.")

    meta_path = artifact / "artifact.json"
    if expected_stage is not None and meta_path.exists():
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_stage = payload.get("stage")
        if actual_stage is not None and actual_stage != expected_stage:
            raise ValueError(f"Artifact stage mismatch at {artifact}: expected {expected_stage}, got {actual_stage}.")


def _predict_with_tta(model, dataset, config: ExperimentConfig, *, allowed_view_names: set[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    logits = []
    labels = []
    image_column = config.data.image_column
    label_column = config.data.label_column
    logger.info("TTA predict start: split_size=%d views=%s", len(dataset), sorted(allowed_view_names or set()))
    for index in range(len(dataset)):
        sample = dataset[index]
        image = sample.get(image_column, sample.get("image_path", sample.get("image")))
        logits.append(
            aggregate_selective_tta(model, image, config, allowed_view_names=allowed_view_names).detach().cpu().numpy()[0]
        )
        labels.append(int(sample.get("label", sample.get(label_column, sample.get("labels")))))
        if (index + 1) % 200 == 0:
            logger.info("TTA predict progress: %d/%d", index + 1, len(dataset))
    return np.asarray(logits), np.asarray(labels)


def _select_allowed_tta_views(model, datasets, config: ExperimentConfig, split: str) -> set[str]:
    if not config.tta.views:
        return set()
    calibration_split = datasets["val_calib"] if split != "val_calib" and "val_calib" in datasets else datasets[split]
    if len(calibration_split) == 0:
        return {config.tta.views[0].name}

    base_name = config.tta.views[0].name
    logger.info("Selecting TTA views for split=%s using calibration_split=%d", split, len(calibration_split))
    base_logits, base_labels = _predict_with_tta(model, calibration_split, config, allowed_view_names={base_name})
    base_score = float(compute_binary_metrics(base_logits, base_labels)["mcc"])
    allowed = {base_name}
    min_delta = float(config.tta.min_view_mcc_delta)

    for view in config.tta.views[1:]:
        def _score() -> float:
            trial_logits, trial_labels = _predict_with_tta(
                model,
                calibration_split,
                config,
                allowed_view_names={base_name, view.name},
            )
            return float(compute_binary_metrics(trial_logits, trial_labels)["mcc"])

        if validate_tta_view(base_score, _score, min_delta=min_delta):
            allowed.add(view.name)
    logger.info("Selected TTA views for split=%s: %s", split, sorted(allowed))
    return allowed


def _prepare_model_for_inference(model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    return model
