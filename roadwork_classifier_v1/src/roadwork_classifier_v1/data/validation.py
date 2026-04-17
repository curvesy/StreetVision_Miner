"""Manifest and split validation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from roadwork_classifier_v1.data.preflight import ManifestRecord, validate_manifest_records


def load_manifest_records(path: Path) -> list[ManifestRecord]:
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif path.suffix == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and "records" in loaded:
            loaded = loaded["records"]
        if not isinstance(loaded, list):
            raise ValueError(f"Expected list or {{records: [...]}} in {path}")
        records = loaded
    else:
        raise ValueError(f"Unsupported manifest format: {path}")
    return [ManifestRecord.model_validate(record) for record in records]


def validate_manifest_file(path: Path, *, root: Path | None = None) -> dict[str, Any]:
    records = load_manifest_records(path)
    report = validate_manifest_records(records, root=root or path.parent)
    return {
        "total": report.total,
        "missing_paths": report.missing_paths,
        "duplicate_sha256": report.duplicate_sha256,
        "passed": report.passed,
    }
