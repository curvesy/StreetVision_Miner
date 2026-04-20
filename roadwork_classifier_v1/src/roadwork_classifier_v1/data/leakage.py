"""Multi-layer split leakage detection.

Three independent layers, all required to pass before training:
  1. Exact key collisions   (sha256 / sample_id / image_path across splits)
  2. Sequence-level leakage (sequence_id across splits)
  3. Temporal-bucket leakage (source + timestamp[:10] across splits)

Reports a unified dict compatible with downstream gates:
    {"passed": bool,
     "collisions": [...],                # layer 1
     "sequence_collisions": [...],       # layer 2
     "temporal_bucket_collisions": [...] # layer 3
    }
"""

from __future__ import annotations

from collections import defaultdict


_EXACT_KEYS = ("sha256", "sample_id", "image_path")


def split_leakage_report(
    datasets,
    keys: tuple[str, ...] = _EXACT_KEYS,
) -> dict[str, object]:
    exact = _exact_key_collisions(datasets, keys)
    sequence = _sequence_collisions(datasets)
    temporal = _temporal_bucket_collisions(datasets)
    passed = not exact and not sequence and not temporal
    return {
        "passed": passed,
        "collisions": exact,
        "sequence_collisions": sequence,
        "temporal_bucket_collisions": temporal,
    }


def _exact_key_collisions(datasets, keys: tuple[str, ...]) -> list[dict]:
    owners: dict[tuple[str, str], set[str]] = defaultdict(set)
    for split, dataset in datasets.items():
        column_names = set(getattr(dataset, "column_names", []))
        for key in keys:
            if key not in column_names:
                continue
            for value in dataset[key]:
                if value in (None, "", "nan"):
                    continue
                owners[(key, str(value))].add(split)
    return [
        {"key": key, "value": value, "splits": sorted(splits)}
        for (key, value), splits in owners.items()
        if len(splits) > 1
    ]


def _sequence_collisions(datasets) -> list[dict]:
    owners: dict[str, set[str]] = defaultdict(set)
    for split, dataset in datasets.items():
        if "sequence_id" not in set(getattr(dataset, "column_names", [])):
            continue
        for value in dataset["sequence_id"]:
            if value in (None, "", "nan"):
                continue
            owners[str(value).strip()].add(split)
    return [
        {"key": "sequence_id", "value": value, "splits": sorted(splits)}
        for value, splits in owners.items()
        if len(splits) > 1
    ]


def _temporal_bucket_collisions(datasets) -> list[dict]:
    owners: dict[tuple[str, str], set[str]] = defaultdict(set)
    for split, dataset in datasets.items():
        column_names = set(getattr(dataset, "column_names", []))
        if "timestamp" not in column_names:
            continue
        source_column = "source" if "source" in column_names else None
        timestamps = dataset["timestamp"]
        sources = dataset[source_column] if source_column is not None else [None] * len(timestamps)
        for src, ts in zip(sources, timestamps):
            if ts in (None, "", "nan"):
                continue
            text_ts = str(ts)
            if len(text_ts) < 10:
                continue
            bucket_source = str(src).strip() if src not in (None, "", "nan") else "unk"
            owners[(bucket_source, text_ts[:10])].add(split)
    return [
        {"key": "source+date", "value": f"{src}/{date}", "splits": sorted(splits)}
        for (src, date), splits in owners.items()
        if len(splits) > 1
    ]
