"""Stage 2 partial unfreeze helpers."""

from __future__ import annotations

from pathlib import Path


def stage2_artifact(run_dir: Path) -> Path:
    return run_dir / "stage2_partial_best" / "full_model.pt"


def assert_stage2_artifact_if_complete(run_dir: Path) -> None:
    sentinel = run_dir / "stage2_complete.json"
    legacy_sentinel = run_dir / "stage2" / "stage2_complete.json"
    artifact = stage2_artifact(run_dir)
    if (sentinel.exists() or legacy_sentinel.exists()) and not artifact.exists():
        raise FileNotFoundError(
            f"Stage 2 sentinel exists but artifact is missing: {artifact}. "
            "Do not silently fall back to Stage 1."
        )
