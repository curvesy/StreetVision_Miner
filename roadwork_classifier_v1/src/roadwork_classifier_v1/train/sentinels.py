"""Stage sentinel helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def stage_sentinel(run_dir: Path, stage: str) -> Path:
    return run_dir / f"{stage}_complete.json"


def write_stage_sentinel(run_dir: Path, stage: str, payload: dict[str, Any]) -> Path:
    path = stage_sentinel(run_dir, stage)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def read_stage_sentinel(run_dir: Path, stage: str) -> dict[str, Any] | None:
    path = stage_sentinel(run_dir, stage)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
