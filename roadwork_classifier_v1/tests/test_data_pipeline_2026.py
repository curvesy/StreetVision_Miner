"""Tests for the 2026 leakage-safe data pipeline.

Covers:
  - natix.py label clamp (Layer 1)
  - prepare.py sha256 dedup at source (Layer 3)
  - splits.py group-aware stratified splits with no leakage (Layer 4)
  - leakage.py multi-layer audit detects all three collision types (Layer 5)
"""

from __future__ import annotations

import json
from collections import defaultdict

import pytest
from PIL import Image

from roadwork_classifier_v1.data.leakage import split_leakage_report
from roadwork_classifier_v1.data.prepare import prepare_natix_dataset
from roadwork_classifier_v1.data.sources import natix


# ─── Layer 1: label clamp ────────────────────────────────────────────────────

def test_resolved_label_clamps_out_of_range_to_binary() -> None:
    natix.reset_label_out_of_range_counter()
    assert natix._resolved_label({"label": 2}) == 1
    assert natix._resolved_label({"label": -1}) == 0
    assert natix._resolved_label({"label": 99}) == 1
    assert natix.LABEL_OUT_OF_RANGE_COUNT == 3


def test_resolved_label_keeps_valid_values() -> None:
    natix.reset_label_out_of_range_counter()
    assert natix._resolved_label({"label": 0}) == 0
    assert natix._resolved_label({"label": 1}) == 1
    assert natix.LABEL_OUT_OF_RANGE_COUNT == 0


def test_resolved_label_derives_from_travel_alteration() -> None:
    natix.reset_label_out_of_range_counter()
    assert natix._resolved_label({"label": 0, "travel_alteration": "Lane Closure"}) == 1
    assert natix._resolved_label({"label": 0, "travel_alteration": "Clear"}) == 0


# ─── Layer 3: prepare dedup ──────────────────────────────────────────────────

def test_prepare_natix_dataset_deduplicates_identical_images(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_cache"))

    # Two byte-identical images + two unique images → dedup keeps 3 unique rows.
    # Each image must be an independent PIL object (prepare_one closes them).
    rows = [
        {"image": Image.new("RGB", (8, 8), color=(50, 50, 50)), "label": 1, "sample_id": "dup_a", "sequence_id": "s0"},
        {"image": Image.new("RGB", (8, 8), color=(50, 50, 50)), "label": 1, "sample_id": "dup_b", "sequence_id": "s0"},
        {"image": Image.new("RGB", (8, 8), color=(10, 10, 10)), "label": 0, "sample_id": "u1", "sequence_id": "s1"},
        {"image": Image.new("RGB", (8, 8), color=(20, 20, 20)), "label": 0, "sample_id": "u2", "sequence_id": "s2"},
    ]
    monkeypatch.setattr(natix, "load_dataset", lambda *args, **kwargs: rows)

    result = prepare_natix_dataset(tmp_path / "natix", threads=1)

    assert result.total_seen == 4
    assert result.total == 3
    assert result.n_duplicates_dropped == 1

    records = [json.loads(line) for line in result.manifest_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 3
    shas = {r["sha256"] for r in records}
    assert len(shas) == 3  # all unique


# ─── Layer 4: splits.py group-aware stratified splits ────────────────────────

def _build_hf_dataset(rows: list[dict]):
    from datasets import Dataset

    columns: dict[str, list] = defaultdict(list)
    for row in rows:
        for k, v in row.items():
            columns[k].append(v)
    return Dataset.from_dict(dict(columns))


def _make_synthetic_rows(n_sequences: int, per_seq: int, seed: int = 0) -> list[dict]:
    """Synthetic rows where each sequence lives on its own unique calendar date,
    so temporal-bucket leakage never fires on a correct group-aware split."""
    import random as _random
    from datetime import date, timedelta

    rng = _random.Random(seed)
    rows: list[dict] = []
    counter = 0
    base = date(2024, 1, 1)
    for s in range(n_sequences):
        label = 0 if s % 2 == 0 else 1
        day = (base + timedelta(days=s)).isoformat()
        for f in range(per_seq):
            rows.append(
                {
                    "sample_id": f"seq{s}_f{f}",
                    "image_path": f"images/seq{s}_f{f}.jpg",
                    "label": label,
                    "source": "natix",
                    "sequence_id": f"seq_{s}",
                    "timestamp": f"{day}T10:00:{counter % 60:02d}",
                    "sha256": f"sha_{s}_{f}_{rng.randint(0, 10**9)}",
                }
            )
            counter += 1
    return rows


def test_splits_produce_no_sha256_or_sequence_leakage() -> None:
    from roadwork_classifier_v1.config.schemas.data import DataConfig
    from roadwork_classifier_v1.data.splits import create_stratified_splits

    rows = _make_synthetic_rows(n_sequences=40, per_seq=6)
    dataset = _build_hf_dataset(rows)

    config = DataConfig(val_model_split=0.15, val_calib_split=0.10, test_split=0.10)
    splits = create_stratified_splits(dataset, config, seed=42)

    assert set(splits.keys()) == {"train", "val_model", "val_calib", "test"}
    for name in splits:
        assert len(splits[name]) > 0, f"{name} split is empty"

    report = split_leakage_report(splits)
    assert report["passed"] is True, report


def test_splits_respect_group_atomicity_for_sequences() -> None:
    from roadwork_classifier_v1.config.schemas.data import DataConfig
    from roadwork_classifier_v1.data.splits import create_stratified_splits

    rows = _make_synthetic_rows(n_sequences=30, per_seq=8)
    dataset = _build_hf_dataset(rows)

    config = DataConfig(val_model_split=0.15, val_calib_split=0.10, test_split=0.10)
    splits = create_stratified_splits(dataset, config, seed=123)

    seq_to_splits: dict[str, set[str]] = defaultdict(set)
    for name, ds in splits.items():
        for seq in ds["sequence_id"]:
            seq_to_splits[str(seq)].add(name)
    colliding = {s: v for s, v in seq_to_splits.items() if len(v) > 1}
    assert colliding == {}, f"sequence_id leaked across splits: {colliding}"


def test_splits_propagate_sha256_duplicates_to_same_split() -> None:
    from roadwork_classifier_v1.config.schemas.data import DataConfig
    from roadwork_classifier_v1.data.splits import create_stratified_splits

    rows = _make_synthetic_rows(n_sequences=20, per_seq=5)
    # Introduce a controlled duplicate pair across two sequences.
    rows.append({**rows[0], "sample_id": "dup_clone", "sequence_id": "seq_999"})
    dataset = _build_hf_dataset(rows)

    config = DataConfig(val_model_split=0.15, val_calib_split=0.10, test_split=0.10)
    splits = create_stratified_splits(dataset, config, seed=7)

    target_sha = rows[0]["sha256"]
    seen_splits: set[str] = set()
    for name, ds in splits.items():
        if target_sha in set(ds["sha256"]):
            seen_splits.add(name)
    assert len(seen_splits) == 1, f"duplicate sha256 landed in {seen_splits}"


# ─── Layer 5: leakage audit surfaces each collision class ────────────────────

def test_leakage_report_detects_sha256_collision() -> None:
    a = _build_hf_dataset([{"sha256": "X", "sample_id": "a", "image_path": "p1", "sequence_id": "s1", "timestamp": "2026-01-01", "source": "natix", "label": 1}])
    b = _build_hf_dataset([{"sha256": "X", "sample_id": "b", "image_path": "p2", "sequence_id": "s2", "timestamp": "2026-01-02", "source": "natix", "label": 0}])
    report = split_leakage_report({"train": a, "val_model": b})
    assert report["passed"] is False
    assert any(c["key"] == "sha256" for c in report["collisions"])


def test_leakage_report_detects_sequence_collision() -> None:
    a = _build_hf_dataset([{"sha256": "A", "sample_id": "a", "image_path": "p1", "sequence_id": "SHARED", "timestamp": "2026-01-01", "source": "natix", "label": 0}])
    b = _build_hf_dataset([{"sha256": "B", "sample_id": "b", "image_path": "p2", "sequence_id": "SHARED", "timestamp": "2026-02-02", "source": "natix", "label": 1}])
    report = split_leakage_report({"train": a, "val_model": b})
    assert report["passed"] is False
    assert any(c["value"] == "SHARED" for c in report["sequence_collisions"])


def test_leakage_report_detects_temporal_bucket_collision() -> None:
    a = _build_hf_dataset([{"sha256": "A", "sample_id": "a", "image_path": "p1", "sequence_id": "s1", "timestamp": "2026-04-20T09:00:00", "source": "natix", "label": 0}])
    b = _build_hf_dataset([{"sha256": "B", "sample_id": "b", "image_path": "p2", "sequence_id": "s2", "timestamp": "2026-04-20T18:00:00", "source": "natix", "label": 1}])
    report = split_leakage_report({"train": a, "val_model": b})
    assert report["passed"] is False
    assert any("2026-04-20" in c["value"] for c in report["temporal_bucket_collisions"])


def test_leakage_report_passes_on_clean_splits() -> None:
    a = _build_hf_dataset([{"sha256": "A", "sample_id": "a", "image_path": "p1", "sequence_id": "s1", "timestamp": "2026-01-01", "source": "natix", "label": 0}])
    b = _build_hf_dataset([{"sha256": "B", "sample_id": "b", "image_path": "p2", "sequence_id": "s2", "timestamp": "2026-02-02", "source": "natix", "label": 1}])
    report = split_leakage_report({"train": a, "val_model": b})
    assert report["passed"] is True
    assert report["collisions"] == []
    assert report["sequence_collisions"] == []
    assert report["temporal_bucket_collisions"] == []
