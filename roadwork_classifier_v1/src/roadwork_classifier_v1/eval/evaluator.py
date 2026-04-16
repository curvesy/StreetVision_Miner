"""Artifact evaluation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from roadwork_classifier_v1.config.schema import ExperimentConfig
from roadwork_classifier_v1.eval.metrics import compute_binary_metrics
from roadwork_classifier_v1.models.cradio import build_cradiov4
from roadwork_classifier_v1.models.peft.checkpoint import load_peft_artifact
from roadwork_classifier_v1.train.trainer_factory import build_trainer


def load_model_from_artifact(config: ExperimentConfig, artifact: Path):
    _processor, model = build_cradiov4(config.model)
    if (artifact / "full_model.pt").exists():
        import torch

        state = torch.load(artifact / "full_model.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(state, strict=False)
        return model
    if (artifact / "peft_adapter").exists():
        return load_peft_artifact(model, artifact / "peft_adapter", merge=False)
    return load_peft_artifact(model, artifact, merge=False)


def evaluate_artifact(config: ExperimentConfig, datasets, artifact: Path, threshold: float | None = None) -> dict[str, float]:
    model = load_model_from_artifact(config, artifact)
    trainer = build_trainer(
        model,
        config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val_model"],
        collator=None,
        stage="eval",
    )
    pred = trainer.predict(datasets["val_model"])
    logits = np.asarray(pred.predictions)
    labels = np.asarray(pred.label_ids)
    return compute_binary_metrics(logits, labels, threshold=threshold)
