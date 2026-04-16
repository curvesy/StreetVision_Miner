"""Dataset manifest preflight checks."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class ManifestRecord(BaseModel):
    sample_id: str
    image_path: Path
    label: int = Field(ge=0, le=1)
    source: str | None = None
    sequence_id: str | None = None
    timestamp: str | None = None
    sha256: str | None = None


class PreflightReport(BaseModel):
    total: int
    missing_paths: list[str]
    duplicate_sha256: list[str]

    @property
    def passed(self) -> bool:
        return not self.missing_paths and not self.duplicate_sha256


def validate_manifest_records(records: list[ManifestRecord], root: Path | None = None) -> PreflightReport:
    missing: list[str] = []
    seen_hashes: set[str] = set()
    duplicate_hashes: set[str] = set()

    for record in records:
        path = record.image_path if record.image_path.is_absolute() or root is None else root / record.image_path
        if not path.exists():
            missing.append(str(record.image_path))

        if record.sha256:
            if record.sha256 in seen_hashes:
                duplicate_hashes.add(record.sha256)
            seen_hashes.add(record.sha256)

    return PreflightReport(
        total=len(records),
        missing_paths=missing,
        duplicate_sha256=sorted(duplicate_hashes),
    )

