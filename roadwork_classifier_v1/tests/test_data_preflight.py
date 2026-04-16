from __future__ import annotations

from pathlib import Path

from roadwork_classifier_v1.data.preflight import ManifestRecord, validate_manifest_records


def test_manifest_preflight_detects_missing_and_duplicate_hash(tmp_path: Path) -> None:
    image = tmp_path / "ok.jpg"
    image.write_bytes(b"fake")
    records = [
        ManifestRecord(sample_id="a", image_path=image, label=1, sha256="same"),
        ManifestRecord(sample_id="b", image_path=Path("missing.jpg"), label=0, sha256="same"),
    ]

    report = validate_manifest_records(records, root=tmp_path)

    assert not report.passed
    assert report.missing_paths == ["missing.jpg"]
    assert report.duplicate_sha256 == ["same"]

