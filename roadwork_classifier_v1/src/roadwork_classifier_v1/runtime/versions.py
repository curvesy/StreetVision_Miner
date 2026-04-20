"""Version and git metadata."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from roadwork_classifier_v1.runtime.verify_stack import collect_versions


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_run_versions(path: Path, config_path: Path | None = None) -> dict[str, object]:
    report: dict[str, object] = {"git_commit": git_commit(), "packages": collect_versions()}
    if config_path is not None and config_path.exists():
        report["config_sha256"] = file_sha256(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report
