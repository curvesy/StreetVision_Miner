"""Export artifact validation."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from roadwork_classifier_v1.export.manifest import read_export_manifest


REQUIRED_EXPORT_FILES = (
    "weights/model_state.pt",
    "decision/threshold.json",
    "decision/calibration.json",
    "decision/label_schema.json",
    "preprocessing/image_size.json",
    "preprocessing/normalization.json",
    "metadata/metrics.json",
    "metadata/export_manifest.json",
)


def validate_export_tree(export_dir: Path) -> dict[str, object]:
    missing = [rel for rel in REQUIRED_EXPORT_FILES if not (export_dir / rel).exists()]
    manifest = read_export_manifest(export_dir / "metadata" / "export_manifest.json") if not missing else None
    threshold = None
    if (export_dir / "decision" / "threshold.json").exists():
        threshold = json.loads((export_dir / "decision" / "threshold.json").read_text(encoding="utf-8")).get("threshold")
    state = None
    if (export_dir / "weights" / "model_state.pt").exists():
        state = torch.load(export_dir / "weights" / "model_state.pt", weights_only=True, map_location="cpu")
    return {
        "passed": not missing and manifest is not None and isinstance(state, dict),
        "missing_files": missing,
        "threshold": threshold,
        "manifest": manifest.model_dump() if manifest is not None else None,
        "num_state_tensors": len(state) if isinstance(state, dict) else 0,
    }
