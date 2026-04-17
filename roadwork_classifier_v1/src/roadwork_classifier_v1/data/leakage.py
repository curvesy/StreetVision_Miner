"""Simple split leakage checks."""

from __future__ import annotations

from collections import defaultdict


def split_leakage_report(datasets, keys: tuple[str, ...] = ("sha256", "sample_id", "image_path")) -> dict[str, object]:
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

    collisions = [
        {"key": key, "value": value, "splits": sorted(splits)}
        for (key, value), splits in owners.items()
        if len(splits) > 1
    ]
    return {"passed": not collisions, "collisions": collisions}
