"""Dataset version and lineage helpers."""

from __future__ import annotations

from pathlib import Path

from roadwork_classifier_v1.runtime.versions import file_sha256


def dataset_version_report(manifest_path: Path | None) -> dict[str, object]:
    if manifest_path is None:
        return {"dataset_version": "builtin", "manifest_path": None, "manifest_sha256": None}
    return {
        "dataset_version": manifest_path.stem,
        "manifest_path": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path) if manifest_path.exists() else None,
    }
