"""Data preparation CLI handlers."""

from __future__ import annotations

from pathlib import Path

from roadwork_classifier_v1.data.prepare import prepare_dataset


def handle_prepare_data(
    *,
    source: str,
    output: Path,
    max_samples: int | None,
    threads: int,
    overwrite: bool,
) -> None:
    result = prepare_dataset(
        source=source,
        output_dir=output,
        max_samples=max_samples,
        threads=threads,
        overwrite=overwrite,
    )
    print(
        {
            "source": result.source,
            "output_dir": str(result.output_dir),
            "manifest_path": str(result.manifest_path),
            "dataset_info_path": str(result.dataset_info_path),
            "total": result.total,
            "label_counts": result.label_counts,
            "manifest_sha256": result.manifest_sha256,
        }
    )
