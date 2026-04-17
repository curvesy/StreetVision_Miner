"""Split creation and manifest writing."""

from __future__ import annotations

import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from sklearn.model_selection import train_test_split

from roadwork_classifier_v1.config.schema import DataConfig


def create_stratified_splits(dataset, config: DataConfig, seed: int = 42):
    """Create train/val_model/val_calib/test splits with label stratification.

    Uses HF Dataset `.select()` to avoid rewriting image columns.
    """
    from datasets import DatasetDict

    if config.split_policy == "source_sequence_time_aware":
        grouped = _create_group_aware_splits(dataset, config, seed=seed)
        if grouped is not None:
            return grouped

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


def _create_group_aware_splits(dataset, config: DataConfig, seed: int = 42):
    from datasets import DatasetDict

    if len(dataset) == 0:
        return None

    group_keys = _build_group_keys(dataset, config)
    if group_keys is None:
        return None

    groups: dict[str, list[int]] = defaultdict(list)
    for index, key in enumerate(group_keys):
        groups[key].append(index)
    if len(groups) < 4:
        return None

    labels = np.asarray(dataset[config.label_column])
    label_values = sorted({int(label) for label in labels.tolist()})
    label_to_idx = {label: idx for idx, label in enumerate(label_values)}
    global_counts = np.zeros(len(label_values), dtype=np.float64)
    for label in labels:
        global_counts[label_to_idx[int(label)]] += 1.0

    group_stats = []
    for key, indices in groups.items():
        counts = np.zeros(len(label_values), dtype=np.float64)
        for index in indices:
            counts[label_to_idx[int(labels[index])]] += 1.0
        group_stats.append({"key": key, "indices": indices, "counts": counts, "size": len(indices)})

    rng = np.random.default_rng(seed)
    rng.shuffle(group_stats)
    group_stats.sort(key=lambda item: (item["size"], float(item["counts"].max())), reverse=True)

    total = float(len(dataset))
    global_ratio = global_counts / max(global_counts.sum(), 1.0)
    remaining = list(group_stats)

    split_targets = {
        "val_model": total * config.val_model_split,
        "val_calib": total * config.val_calib_split,
        "test": total * config.test_split,
    }
    chosen: dict[str, list[dict[str, object]]] = {}
    ordered_holdouts = ("test", "val_calib", "val_model")
    for index, split_name in enumerate(ordered_holdouts):
        future_required = sum(1 for name in ordered_holdouts[index + 1 :] if split_targets[name] > 0) + 1
        max_groups = max(len(remaining) - future_required, 0)
        selected, remaining = _select_holdout_groups(
            remaining,
            split_targets[split_name],
            global_ratio,
            max_groups=max_groups,
        )
        chosen[split_name] = selected

    chosen["train"] = remaining
    if not chosen["train"]:
        return None

    splits = {
        name: {
            "indices": sorted(index for group in groups_for_split for index in group["indices"]),
        }
        for name, groups_for_split in chosen.items()
    }

    return DatasetDict(
        {
            "train": dataset.select(splits["train"]["indices"]),
            "val_model": dataset.select(splits["val_model"]["indices"]),
            "val_calib": dataset.select(splits["val_calib"]["indices"]),
            "test": dataset.select(splits["test"]["indices"]),
        }
    )


def _build_group_keys(dataset, config: DataConfig) -> list[str] | None:
    source_column = config.source_column if config.source_column in dataset.column_names else None
    sequence_column = config.sequence_column if config.sequence_column in dataset.column_names else None
    timestamp_column = "timestamp" if "timestamp" in dataset.column_names else None

    if source_column is None and sequence_column is None and timestamp_column is None:
        return None

    group_keys: list[str] = []
    for index in range(len(dataset)):
        row = dataset[index]
        source = _normalize_group_value(row.get(source_column) if source_column else None, fallback="unknown")
        sequence = _normalize_group_value(row.get(sequence_column) if sequence_column else None)
        timestamp = _normalize_group_value(row.get(timestamp_column) if timestamp_column else None)
        if sequence is not None:
            group_keys.append(f"{source}::seq::{sequence}")
        elif timestamp is not None:
            group_keys.append(f"{source}::time::{timestamp[:10]}")
        elif source_column is not None:
            group_keys.append(f"{source}::source")
        else:
            group_keys.append(f"sample::{index}")
    return group_keys


def _normalize_group_value(value, fallback: str | None = None) -> str | None:
    if value is None:
        return fallback
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "null"}:
        return fallback
    return text


def _select_holdout_groups(
    groups: list[dict[str, object]],
    target_count: float,
    global_ratio: np.ndarray,
    *,
    max_groups: int,
):
    if target_count <= 0 or not groups or max_groups <= 0:
        return [], groups

    selected: list[dict[str, object]] = []
    selected_size = 0.0
    selected_counts = np.zeros_like(global_ratio, dtype=np.float64)
    remaining = list(groups)
    avg_group_size = float(np.mean([float(group["size"]) for group in remaining]))
    target_groups = int(max(1, round(target_count / max(avg_group_size, 1.0))))
    target_groups = min(target_groups, max_groups)

    while remaining and len(selected) < target_groups:
        best_index = 0
        best_score = float("inf")
        for index, group in enumerate(remaining):
            projected_size = selected_size + float(group["size"])
            projected_counts = selected_counts + np.asarray(group["counts"], dtype=np.float64)
            projected_ratio = projected_counts / max(projected_counts.sum(), 1.0)
            size_error = abs(projected_size - target_count) / max(target_count, 1.0)
            label_error = float(np.abs(projected_ratio - global_ratio).sum())
            score = size_error + 0.75 * label_error
            if projected_size > max(target_count * 1.5, target_count + float(group["size"])):
                score += 1.5
            if score < best_score:
                best_score = score
                best_index = index
        chosen = remaining.pop(best_index)
        selected.append(chosen)
        selected_size += float(chosen["size"])
        selected_counts += np.asarray(chosen["counts"], dtype=np.float64)

    return selected, remaining
