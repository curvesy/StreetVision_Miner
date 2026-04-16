"""Split creation and manifest writing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from roadwork_classifier_v1.config.schema import DataConfig


def create_stratified_splits(dataset, config: DataConfig, seed: int = 42):
    """Create train/val_model/val_calib/test splits with label stratification.

    Uses HF Dataset `.select()` to avoid rewriting image columns.
    """
    from datasets import DatasetDict

    labels = np.asarray(dataset[config.label_column])
    indices = np.arange(len(dataset))
    holdout = config.val_model_split + config.val_calib_split + config.test_split
    train_idx, holdout_idx = train_test_split(indices, test_size=holdout, stratify=labels, random_state=seed)

    holdout_labels = labels[holdout_idx]
    rest_ratio = (config.val_calib_split + config.test_split) / holdout
    val_model_idx, rest_idx = train_test_split(
        holdout_idx,
        test_size=rest_ratio,
        stratify=holdout_labels,
        random_state=seed,
    )

    if config.test_split > 0:
        rest_labels = labels[rest_idx]
        test_ratio = config.test_split / (config.val_calib_split + config.test_split)
        val_calib_idx, test_idx = train_test_split(rest_idx, test_size=test_ratio, stratify=rest_labels, random_state=seed)
    else:
        val_calib_idx = rest_idx
        test_idx = np.array([], dtype=int)

    return DatasetDict(
        {
            "train": dataset.select(train_idx),
            "val_model": dataset.select(val_model_idx),
            "val_calib": dataset.select(val_calib_idx),
            "test": dataset.select(test_idx),
        }
    )


def save_split_manifest(ds, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"version": 1, "splits": {}}
    for split, split_ds in ds.items():
        labels = list(split_ds["label"]) if "label" in split_ds.column_names else []
        manifest["splits"][split] = {
            "num_samples": len(split_ds),
            "label_counts": {str(label): labels.count(label) for label in sorted(set(labels))},
        }
    path = output_dir / "split_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return path

