"""Split creation and manifest writing.

2026 pipeline:
- SHA256 deduplication before split assignment (belt-and-suspenders after prepare).
- Group-aware stratified 3-pass carve via sklearn StratifiedGroupKFold (sklearn >= 1.5).
- Per-pass `_safe_n_splits` guards against degenerate folds (sklearn #33085).
- `shuffle=False` + pre-permuted groups for determinism without #32478.
- Per-pass non-empty + both-classes-present assertions.
"""

from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from roadwork_classifier_v1.config.schema import DataConfig


_log = logging.getLogger(__name__)

_MIN_N_SPLITS = 2
_MAX_N_SPLITS = 20


def create_stratified_splits(dataset, config: DataConfig, seed: int = 42):
    """Create train/val_model/val_calib/test splits.

    If `config.split_policy == "source_sequence_time_aware"` (the default),
    uses SHA256-dedup + group-aware StratifiedGroupKFold. Otherwise falls back
    to plain label-stratified `train_test_split`.
    """
    from datasets import DatasetDict

    if config.split_policy == "source_sequence_time_aware":
        grouped = _group_aware_stratified_splits(dataset, config, seed=seed)
        if grouped is not None:
            return grouped
        _log.warning(
            "Group-aware split unavailable (insufficient groups/classes). "
            "Falling back to plain label-stratified split."
        )

    labels = np.asarray(dataset[config.label_column])
    indices = np.arange(len(dataset))
    holdout = config.val_model_split + config.val_calib_split + config.test_split
    train_idx, holdout_idx = train_test_split(
        indices, test_size=holdout, stratify=labels, random_state=seed
    )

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
        val_calib_idx, test_idx = train_test_split(
            rest_idx, test_size=test_ratio, stratify=rest_labels, random_state=seed
        )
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


# ─── Group-aware stratified pipeline ─────────────────────────────────────────

def _group_aware_stratified_splits(dataset, config: DataConfig, seed: int = 42):
    from datasets import DatasetDict

    if len(dataset) == 0:
        return None

    labels_full = np.asarray([int(x) for x in dataset[config.label_column]])
    if set(int(x) for x in labels_full.tolist()) != {0, 1}:
        # Need both classes for stratification.
        return None

    sha_column = "sha256" if "sha256" in dataset.column_names else None
    canonical_indices, sha_to_canonical = _deduplicate_by_sha256(dataset, sha_column)
    n_duplicates = len(dataset) - len(canonical_indices)
    if n_duplicates > 0:
        _log.warning(
            "splits.py: found %d sha256-duplicate rows; assigning duplicates to their canonical row's split.",
            n_duplicates,
        )

    group_keys = _build_group_keys(dataset, config, indices=canonical_indices)
    if group_keys is None:
        return None

    canonical_labels = labels_full[canonical_indices]
    groups = np.asarray(group_keys)

    n_groups = len(set(groups.tolist()))
    if n_groups < 4:
        return None

    per_class_groups: dict[int, set[str]] = defaultdict(set)
    for lbl, grp in zip(canonical_labels.tolist(), groups.tolist()):
        per_class_groups[int(lbl)].add(grp)
    min_class_group_count = min(len(v) for v in per_class_groups.values())
    if min_class_group_count < 2:
        return None

    test_ratio = float(config.test_split)
    calib_ratio = float(config.val_calib_split)
    val_model_ratio = float(config.val_model_split)

    if test_ratio + calib_ratio + val_model_ratio >= 1.0:
        raise ValueError("Invalid split ratios: holdout sum must be < 1.0")

    canonical_idx_arr = np.arange(len(canonical_indices))

    # Pass A: carve test.
    if test_ratio > 0:
        rest_a, test_rel = _carve(
            canonical_labels, groups, canonical_idx_arr, test_ratio, seed
        )
        _assert_non_empty(test_rel, canonical_labels, "test")
    else:
        rest_a = canonical_idx_arr
        test_rel = np.array([], dtype=int)

    # Pass B: carve val_calib from remainder.
    if calib_ratio > 0:
        rest_ratio_b = calib_ratio / (1.0 - test_ratio) if test_ratio < 1.0 else calib_ratio
        rest_b, val_calib_rel = _carve(
            canonical_labels, groups, rest_a, rest_ratio_b, seed + 1
        )
        _assert_non_empty(val_calib_rel, canonical_labels, "val_calib")
    else:
        rest_b = rest_a
        val_calib_rel = np.array([], dtype=int)

    # Pass C: carve val_model from what's left.
    remainder_total = 1.0 - test_ratio - calib_ratio
    if val_model_ratio > 0 and remainder_total > 0:
        rest_ratio_c = val_model_ratio / remainder_total
        train_rel, val_model_rel = _carve(
            canonical_labels, groups, rest_b, rest_ratio_c, seed + 2
        )
        _assert_non_empty(val_model_rel, canonical_labels, "val_model")
    else:
        train_rel = rest_b
        val_model_rel = np.array([], dtype=int)

    _assert_non_empty(train_rel, canonical_labels, "train")

    # Map canonical sample positions → split name.
    canonical_split: dict[int, str] = {}
    for rel_idx, split_name in [
        (train_rel, "train"),
        (val_model_rel, "val_model"),
        (val_calib_rel, "val_calib"),
        (test_rel, "test"),
    ]:
        for i in rel_idx.tolist():
            canonical_split[int(canonical_indices[i])] = split_name

    # Propagate assignment to all rows (including duplicates) via sha256.
    all_split: dict[str, list[int]] = defaultdict(list)
    for row_index in range(len(dataset)):
        canonical_row = sha_to_canonical.get(row_index, row_index)
        split_name = canonical_split.get(canonical_row)
        if split_name is None:
            return None
        all_split[split_name].append(row_index)

    return DatasetDict(
        {
            "train": dataset.select(sorted(all_split["train"])),
            "val_model": dataset.select(sorted(all_split["val_model"])),
            "val_calib": dataset.select(sorted(all_split["val_calib"])),
            "test": dataset.select(sorted(all_split["test"])),
        }
    )


def _deduplicate_by_sha256(dataset, sha_column: str | None):
    """Return (canonical_row_indices, row_index -> canonical_row_index).

    Canonical = first row encountered per sha256 (stable, deterministic).
    If sha256 is absent, every row is its own canonical.
    """
    if sha_column is None:
        indices = list(range(len(dataset)))
        mapping = {i: i for i in indices}
        return indices, mapping

    sha_to_canonical: dict[str, int] = {}
    mapping: dict[int, int] = {}
    shas = dataset[sha_column]
    for idx, sha in enumerate(shas):
        if sha in (None, "", "nan"):
            sha_to_canonical.setdefault(f"__row_{idx}__", idx)
            mapping[idx] = idx
            continue
        canonical = sha_to_canonical.setdefault(sha, idx)
        mapping[idx] = canonical
    canonical_indices = sorted({v for v in mapping.values()})
    return canonical_indices, mapping


def _build_group_keys(dataset, config: DataConfig, *, indices) -> list[str] | None:
    source_column = config.source_column if config.source_column in dataset.column_names else None
    sequence_column = config.sequence_column if config.sequence_column in dataset.column_names else None
    timestamp_column = "timestamp" if "timestamp" in dataset.column_names else None

    if source_column is None and sequence_column is None and timestamp_column is None:
        return None

    group_keys: list[str] = []
    for i in indices:
        row = dataset[i]
        source = _normalize(row.get(source_column) if source_column else None, fallback="unk")
        sequence = _normalize(row.get(sequence_column) if sequence_column else None)
        timestamp = _normalize(row.get(timestamp_column) if timestamp_column else None)
        if sequence is not None:
            group_keys.append(f"seq:{sequence}")
        elif timestamp is not None:
            group_keys.append(f"date:{source}:{timestamp[:10]}")
        elif source_column is not None:
            # Per-row sample id suffix prevents all source rows from collapsing
            # into one giant group (which would put an entire source in one split).
            group_keys.append(f"src:{source}:sample:{i}")
        else:
            group_keys.append(f"sample:{i}")
    return group_keys


def _normalize(value, fallback: str | None = None) -> str | None:
    if value is None:
        return fallback
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "null"}:
        return fallback
    return text


def _carve(labels, groups, indices, target_ratio, seed):
    """Carve `target_ratio` fraction of the rows in `indices` as a held-out fold.

    Returns (rest_indices, held_indices) in the ORIGINAL canonical space.
    Uses sklearn StratifiedGroupKFold with shuffle=False and a pre-permuted
    group ordering to keep determinism while avoiding sklearn issue #32478.
    """
    sub_labels = labels[indices]
    sub_groups = groups[indices]

    n_splits = _safe_n_splits(sub_labels, sub_groups, target_ratio)

    # Deterministic group-level shuffle (workaround for #32478).
    unique_groups = sorted({str(g) for g in sub_groups.tolist()})
    random.Random(seed).shuffle(unique_groups)
    group_rank = {g: i for i, g in enumerate(unique_groups)}
    perm = np.array([group_rank[str(g)] for g in sub_groups], dtype=np.int64)
    order = np.argsort(perm, kind="stable")

    sub_indices_ordered = indices[order]
    sub_labels_ordered = sub_labels[order]
    sub_groups_ordered = sub_groups[order]

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=False)
    rest_rel, held_rel = next(
        sgkf.split(sub_indices_ordered, sub_labels_ordered, sub_groups_ordered)
    )
    return sub_indices_ordered[rest_rel], sub_indices_ordered[held_rel]


def _safe_n_splits(labels, groups, target_ratio: float) -> int:
    """Compute n_splits robust to sklearn #33085 degenerate-split bug.

    n_splits must be <= number of unique groups in the smallest class, and
    we clamp to [_MIN_N_SPLITS, _MAX_N_SPLITS].
    """
    per_class_groups: dict[int, set[str]] = defaultdict(set)
    for lbl, grp in zip(labels.tolist(), groups.tolist()):
        per_class_groups[int(lbl)].add(str(grp))
    min_class_group_count = min(len(v) for v in per_class_groups.values())
    if min_class_group_count < 2:
        raise RuntimeError(
            f"Cannot stratify: smallest class has only {min_class_group_count} unique groups."
        )

    ideal = max(_MIN_N_SPLITS, round(1.0 / max(target_ratio, 1e-6)))
    safe = min(ideal, min_class_group_count)
    return max(_MIN_N_SPLITS, min(_MAX_N_SPLITS, safe))


def _assert_non_empty(idx_arr, labels, name: str) -> None:
    """Catch sklearn #33085 / #33746 silent degenerate folds at runtime."""
    if len(idx_arr) == 0:
        raise RuntimeError(f"Split '{name}' is empty (degenerate StratifiedGroupKFold fold).")
    classes = {int(x) for x in labels[idx_arr].tolist()}
    if classes != {0, 1}:
        raise RuntimeError(
            f"Split '{name}' missing a class (saw {sorted(classes)}). "
            "StratifiedGroupKFold produced a degenerate fold; adjust ratios or collect more data."
        )
