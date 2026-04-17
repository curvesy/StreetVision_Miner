"""Deployment validation CLI handlers."""

from __future__ import annotations

from pathlib import Path

from roadwork_classifier_v1.export.validate import validate_export_tree


def handle_validate_export(export_dir: Path) -> None:
    print(validate_export_tree(export_dir))
