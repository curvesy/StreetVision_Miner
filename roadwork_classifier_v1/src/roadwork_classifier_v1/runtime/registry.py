"""Run registry writer."""

from __future__ import annotations

import csv
from pathlib import Path


REGISTRY_FIELDS = (
    "run_name",
    "git_commit",
    "dataset_version",
    "model_revision",
    "feature_mode",
    "peft_method",
    "best_mcc",
    "best_natix_reward",
    "ece",
    "threshold",
    "status",
)


def append_registry_row(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REGISTRY_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in REGISTRY_FIELDS})

