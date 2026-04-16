from __future__ import annotations

import numpy as np
import torch

from roadwork_classifier_v1.eval.metrics import compute_binary_metrics, expected_calibration_error
from roadwork_classifier_v1.train.losses import build_loss


def test_focal_loss_hard_and_soft_labels() -> None:
    loss = build_loss("focal")
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    hard = torch.tensor([0, 1])
    soft = torch.tensor([[0.8, 0.2], [0.1, 0.9]])
    assert loss(logits, hard).item() >= 0
    assert loss(logits, soft).item() >= 0


def test_binary_metrics_and_ece() -> None:
    logits = np.array([[2.0, 0.0], [0.0, 2.0], [0.5, 1.0]])
    labels = np.array([0, 1, 1])
    metrics = compute_binary_metrics(logits, labels)
    assert metrics["mcc"] >= 0.0
    assert 0.0 <= expected_calibration_error(np.array([0.1, 0.9, 0.7]), labels) <= 1.0

