"""ROADWork-style external validation helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from roadwork_classifier_v1.eval.metrics import compute_binary_metrics


def evaluate_external_predictions(
    records: list[dict[str, Any]],
    output_path: Path | None = None,
    bucket_column: str = "bucket",
    label_column: str = "label",
    prob_column: str = "probability",
) -> dict[str, Any]:
    """Compute overall and per-bucket metrics for external validation sets."""
    labels = np.asarray([int(record[label_column]) for record in records], dtype=np.int64)
    probs = np.asarray([float(record[prob_column]) for record in records], dtype=np.float32)
    logits = np.stack([1.0 - probs, probs], axis=-1)
    summary: dict[str, Any] = {
        "overall": compute_binary_metrics(logits, labels),
        "buckets": {},
    }
    buckets = sorted({str(record.get(bucket_column, "unknown")) for record in records})
    for bucket in buckets:
        bucket_records = [record for record in records if str(record.get(bucket_column, "unknown")) == bucket]
        bucket_labels = np.asarray([int(record[label_column]) for record in bucket_records], dtype=np.int64)
        bucket_probs = np.asarray([float(record[prob_column]) for record in bucket_records], dtype=np.float32)
        bucket_logits = np.stack([1.0 - bucket_probs, bucket_probs], axis=-1)
        summary["buckets"][bucket] = {
            "count": len(bucket_records),
            **compute_binary_metrics(bucket_logits, bucket_labels),
        }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def load_external_prediction_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
