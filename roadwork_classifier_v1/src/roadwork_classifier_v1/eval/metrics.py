"""Metrics and threshold selection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=-1, keepdims=True)


def natix_reward(tp: int, tn: int, fp: int, fn: int) -> float:
    """Approximate deployment reward: reward recall while penalizing false alarms."""
    total = max(tp + tn + fp + fn, 1)
    return (tp + tn - 2.0 * fp - 3.0 * fn) / total


def threshold_sweep(probs_pos: np.ndarray, labels: np.ndarray, objective: str = "mcc") -> dict[str, float]:
    best_score = -float("inf")
    best_threshold = 0.5
    for threshold in np.linspace(0.05, 0.95, 91):
        preds = (probs_pos >= threshold).astype(int)
        tn, fp, fn, tp = _confusion(labels, preds)
        score = matthews_corrcoef(labels, preds) if objective == "mcc" else natix_reward(tp, tn, fp, fn)
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return {"threshold": best_threshold, "score": best_score}


def compute_binary_metrics(logits: np.ndarray, labels: np.ndarray, threshold: float | None = None) -> dict[str, float]:
    probs = softmax(logits)[:, 1]
    if threshold is None:
        threshold = threshold_sweep(probs, labels, objective="mcc")["threshold"]
    preds = (probs >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    tn, fp, fn, tp = _confusion(labels, preds)
    out = {
        "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "mcc": float(matthews_corrcoef(labels, preds)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "threshold": float(threshold),
        "natix_reward": float(natix_reward(tp, tn, fp, fn)),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }
    try:
        out["auroc"] = float(roc_auc_score(labels, probs))
    except ValueError:
        out["auroc"] = float("nan")
    return out


def expected_calibration_error(probs_pos: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confidences = np.maximum(probs_pos, 1.0 - probs_pos)
    predictions = (probs_pos >= 0.5).astype(int)
    accuracies = (predictions == labels).astype(float)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return ece


def _confusion(labels: np.ndarray, preds: np.ndarray) -> tuple[int, int, int, int]:
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return int(tn), int(fp), int(fn), int(tp)

