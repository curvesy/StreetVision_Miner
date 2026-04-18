"""One-command GPU smoke helper."""

from __future__ import annotations

from roadwork_classifier_v1.config.load import load_experiment_config
from roadwork_classifier_v1.data.dataset_versions import dataset_version_report
from roadwork_classifier_v1.data.leakage import split_leakage_report
from roadwork_classifier_v1.data.prepare import prepare_dataset
from roadwork_classifier_v1.data.validation import validate_manifest_file
from pathlib import Path

from roadwork_classifier_v1.train.context import expand_path, initialize_run, load_run_datasets, run_dir, write_json
from roadwork_classifier_v1.train.pipeline import run_smoke_stage


def handle_gpu_smoke(
    *,
    config_path: Path,
    prepare_source: str | None,
    prepare_output: Path | None,
    max_samples: int | None,
    threads: int,
    overwrite: bool,
) -> None:
    config = load_experiment_config(config_path)
    if prepare_output is not None:
        prepared = prepare_dataset(
            source=prepare_source or "natix",
            output_dir=prepare_output,
            max_samples=max_samples,
            threads=threads,
            overwrite=overwrite,
        )
        config = config.model_copy(
            update={
                "run": config.run.model_copy(update={"name": f"{config.run.name}_gpu_smoke"}),
                "data": config.data.model_copy(update={"manifest_path": str(prepared.manifest_path)}),
            }
        )

    out = initialize_run(config)
    manifest_path = expand_path(config.data.manifest_path) if config.data.manifest_path else None
    manifest_report = validate_manifest_file(manifest_path) if manifest_path is not None else None
    datasets = load_run_datasets(config, out)
    leakage = split_leakage_report(datasets)
    smoke_metrics = run_smoke_stage(config, datasets)
    summary = {
        "run_dir": str(run_dir(config)),
        "manifest": dataset_version_report(manifest_path),
        "manifest_validation": manifest_report,
        "leakage": leakage,
        "smoke_metrics": smoke_metrics,
        "peft_roundtrip_dir": str(out / "smoke" / "peft_roundtrip"),
        "passed": bool((manifest_report or {"passed": True})["passed"]) and bool(leakage["passed"]),
    }
    write_json(out / "gpu_smoke_summary.json", summary)
    print(summary)
