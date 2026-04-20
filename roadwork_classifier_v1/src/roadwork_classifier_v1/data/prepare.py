"""Prepared dataset creation for v1."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, UTC
from pathlib import Path

from roadwork_classifier_v1.data.sources import HF_DATASET, iter_natix_records
from roadwork_classifier_v1.data.sources import natix as _natix
from roadwork_classifier_v1.runtime.versions import file_sha256


_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PrepareDataResult:
    source: str
    output_dir: Path
    manifest_path: Path
    dataset_info_path: Path
    total: int
    total_seen: int
    n_duplicates_dropped: int
    label_counts: dict[str, int]
    manifest_sha256: str
    label_out_of_range_count: int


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

    del threads

    _natix.reset_label_out_of_range_counter()

    total_seen = 0
    total_written = 0
    n_duplicates = 0
    seen_sha256: set[str] = set()
    label_counts = {"0": 0, "1": 0}

    with manifest_path.open("w", encoding="utf-8") as handle:
        for index, record in enumerate(iter_natix_records(max_samples=max_samples)):
            total_seen += 1
            prepared = _prepare_one(images_dir, index, record)
            sha = prepared["sha256"]
            if sha in seen_sha256:
                # Drop byte-duplicate: remove the JPEG we just wrote, skip the manifest row.
                dup_path = images_dir / Path(prepared["image_path"]).name
                try:
                    dup_path.unlink(missing_ok=True)
                except OSError:
                    _log.warning("Failed to delete duplicate image %s", dup_path)
                n_duplicates += 1
                continue
            seen_sha256.add(sha)
            handle.write(json.dumps(prepared, sort_keys=True) + "\n")
            label_counts[str(int(prepared["label"]))] += 1
            total_written += 1
            if total_written % 500 == 0:
                print(f"[prepare-data] wrote {total_written} unique records (seen {total_seen})", flush=True)

    if total_written == 0:
        raise RuntimeError("No NATIX records were prepared.")

    oor = int(_natix.LABEL_OUT_OF_RANGE_COUNT)
    _log.info(
        "NATIX prepare complete: %d unique / %d seen (%d duplicates dropped, %d out-of-range labels clamped).",
        total_written, total_seen, n_duplicates, oor,
    )

    dataset_info = {
        "prepared_at_utc": datetime.now(UTC).isoformat(),
        "source": "natix",
        "hf_dataset": HF_DATASET,
        "output_dir": str(output_dir),
        "images_dir": str(images_dir),
        "manifest_path": str(manifest_path),
        "total": total_written,
        "total_seen": total_seen,
        "n_duplicates_dropped": n_duplicates,
        "label_out_of_range_count": oor,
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
        total=total_written,
        total_seen=total_seen,
        n_duplicates_dropped=n_duplicates,
        label_counts=label_counts,
        manifest_sha256=manifest_sha,
        label_out_of_range_count=oor,
    )


def _prepare_one(images_dir: Path, index: int, record) -> dict[str, object]:
    filename = f"{record.sample_id}_{index:07d}.jpg"
    image_path = images_dir / filename
    image = record.image.convert("RGB")
    try:
        image.save(image_path, "JPEG", quality=90)
    finally:
        if hasattr(image, "close"):
            image.close()
        if hasattr(record.image, "close"):
            record.image.close()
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
