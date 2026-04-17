"""Prepared dataset creation for v1."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, UTC
from pathlib import Path

from roadwork_classifier_v1.data.sources import HF_DATASET, prepare_natix_records
from roadwork_classifier_v1.runtime.versions import file_sha256


@dataclass(frozen=True)
class PrepareDataResult:
    source: str
    output_dir: Path
    manifest_path: Path
    dataset_info_path: Path
    total: int
    label_counts: dict[str, int]
    manifest_sha256: str


def prepare_dataset(
    *,
    source: str,
    output_dir: Path,
    max_samples: int | None = None,
    threads: int = 8,
    overwrite: bool = False,
) -> PrepareDataResult:
    if source != "natix":
        raise ValueError(f"Unsupported prepare-data source: {source}")
    return prepare_natix_dataset(output_dir, max_samples=max_samples, threads=threads, overwrite=overwrite)


def prepare_natix_dataset(
    output_dir: Path,
    *,
    max_samples: int | None = None,
    threads: int = 8,
    overwrite: bool = False,
) -> PrepareDataResult:
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Pass overwrite=True to replace prepared files."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    dataset_info_path = output_dir / "dataset_info.json"

    records = prepare_natix_records(max_samples=max_samples)
    if not records:
        raise RuntimeError("No NATIX records were prepared.")

    items = list(enumerate(records))
    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        prepared = list(pool.map(lambda pair: _prepare_one(images_dir, pair[0], pair[1]), items))

    prepared.sort(key=lambda item: item["sample_id"])
    manifest_path.write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in prepared),
        encoding="utf-8",
    )

    label_counts = {
        "0": sum(1 for item in prepared if int(item["label"]) == 0),
        "1": sum(1 for item in prepared if int(item["label"]) == 1),
    }
    dataset_info = {
        "prepared_at_utc": datetime.now(UTC).isoformat(),
        "source": "natix",
        "hf_dataset": HF_DATASET,
        "output_dir": str(output_dir),
        "images_dir": str(images_dir),
        "manifest_path": str(manifest_path),
        "total": len(prepared),
        "label_counts": label_counts,
        "max_samples": max_samples,
    }
    dataset_info_path.write_text(json.dumps(dataset_info, indent=2, sort_keys=True), encoding="utf-8")
    manifest_sha = file_sha256(manifest_path)
    persisted_info = {**dataset_info, "manifest_sha256": manifest_sha}
    dataset_info_path.write_text(json.dumps(persisted_info, indent=2, sort_keys=True), encoding="utf-8")

    return PrepareDataResult(
        source="natix",
        output_dir=output_dir,
        manifest_path=manifest_path,
        dataset_info_path=dataset_info_path,
        total=len(prepared),
        label_counts=label_counts,
        manifest_sha256=manifest_sha,
    )


def _prepare_one(images_dir: Path, index: int, record) -> dict[str, object]:
    filename = f"{record.sample_id}_{index:07d}.jpg"
    image_path = images_dir / filename
    record.image.convert("RGB").save(image_path, "JPEG", quality=90)
    return {
        "sample_id": record.sample_id,
        "image_path": str(Path("images") / filename),
        "label": int(record.label),
        "source": record.source,
        "sequence_id": record.sequence_id,
        "timestamp": record.timestamp,
        "sha256": _sha256(image_path),
        **_metadata_subset(record.metadata),
    }


def _metadata_subset(metadata: dict[str, object]) -> dict[str, object]:
    keys = ("travel_alteration", "scene_description")
    return {key: metadata[key] for key in keys if key in metadata and metadata[key] not in (None, "")}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
