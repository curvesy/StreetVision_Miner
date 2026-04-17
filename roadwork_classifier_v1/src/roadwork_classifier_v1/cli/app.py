"""CLI application entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from roadwork_classifier_v1.cli.deploy import handle_validate_export
from roadwork_classifier_v1.cli.eval import handle_eval
from roadwork_classifier_v1.cli.export import handle_export
from roadwork_classifier_v1.cli.gpu_smoke import handle_gpu_smoke
from roadwork_classifier_v1.cli.prepare_data import handle_prepare_data
from roadwork_classifier_v1.cli.predict import handle_predict_export
from roadwork_classifier_v1.cli.train import handle_lp, handle_smoke, handle_stage1, handle_stage2, handle_train
from roadwork_classifier_v1.cli.validate_data import handle_validate_data
from roadwork_classifier_v1.config.load import load_experiment_config
from roadwork_classifier_v1.runtime.verify_stack import write_stack_report


def config_check(config_path: Path) -> None:
    config = load_experiment_config(config_path)

    print(f"[config-check] OK: {config_path}")
    print(f"[config-check] model.feature_mode={config.model.feature_mode}")
    print(
        f"[config-check] peft.method={config.peft.method}, "
        f"r={config.peft.r}, targets={len(config.peft.target_modules)}"
    )
    print(
        f"[config-check] train.stage1.scheduler={config.train.stage1.scheduler}, "
        f"epochs={config.train.stage1.epochs}"
    )
    print(f"[config-check] data.dataset={config.data.dataset_name}, tta.views={len(config.tta.views)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="roadwork-v1")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in (
        "config-check",
        "preflight",
        "prepare-data",
        "gpu-smoke",
        "validate-data",
        "validate-export",
        "predict-export",
        "smoke",
        "lp",
        "stage1",
        "stage2",
        "eval",
        "export",
        "train",
    ):
        cmd = sub.add_parser(name)
        cmd.add_argument("--config", type=Path, required=False)
        cmd.add_argument("--run-dir", type=Path, required=False)
        cmd.add_argument("--export-dir", type=Path, required=False)
        cmd.add_argument("--output", type=Path, required=False)
        cmd.add_argument("--source", type=str, required=False)
        cmd.add_argument("--max-samples", type=int, required=False)
        cmd.add_argument("--threads", type=int, required=False, default=8)
        cmd.add_argument("--overwrite", action="store_true")
        cmd.add_argument("--prepare-output", type=Path, required=False)
        cmd.add_argument("--prepare-source", type=str, required=False)
        cmd.add_argument("--image", type=Path, nargs="+", required=False)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "config-check":
        if args.config is None:
            raise SystemExit("--config is required for config-check")
        config_check(args.config)
        return
    if args.command == "preflight":
        out = (args.run_dir or Path("runs_v1/preflight")) / "stack_report.json"
        report = write_stack_report(out)
        print(f"[preflight] wrote {out}")
        print(report)
        return
    if args.command == "prepare-data":
        if args.source is None:
            raise SystemExit("--source is required for prepare-data")
        if args.output is None:
            raise SystemExit("--output is required for prepare-data")
        handle_prepare_data(
            source=args.source,
            output=args.output,
            max_samples=args.max_samples,
            threads=args.threads,
            overwrite=args.overwrite,
        )
        return
    if args.command == "gpu-smoke":
        if args.config is None:
            raise SystemExit("--config is required for gpu-smoke")
        handle_gpu_smoke(
            config_path=args.config,
            prepare_source=args.prepare_source,
            prepare_output=args.prepare_output,
            max_samples=args.max_samples,
            threads=args.threads,
            overwrite=args.overwrite,
        )
        return
    if args.command == "validate-data":
        if args.config is None:
            raise SystemExit("--config is required for validate-data")
        handle_validate_data(args.config)
        return
    if args.command == "validate-export":
        if args.export_dir is None:
            raise SystemExit("--export-dir is required for validate-export")
        handle_validate_export(args.export_dir)
        return
    if args.command == "predict-export":
        if args.export_dir is None:
            raise SystemExit("--export-dir is required for predict-export")
        if not args.image:
            raise SystemExit("--image is required for predict-export")
        handle_predict_export(args.export_dir, args.image)
        return
    if args.command == "smoke":
        if args.config is None:
            raise SystemExit("--config is required for smoke")
        handle_smoke(args.config)
        return
    if args.command == "lp":
        if args.config is None:
            raise SystemExit("--config is required for lp")
        handle_lp(args.config)
        return
    if args.command == "stage1":
        if args.config is None:
            raise SystemExit("--config is required for stage1")
        handle_stage1(args.config)
        return
    if args.command == "stage2":
        if args.config is None:
            raise SystemExit("--config is required for stage2")
        handle_stage2(args.config)
        return
    if args.command == "eval":
        if args.config is None:
            raise SystemExit("--config is required for eval")
        handle_eval(args.config)
        return
    if args.command == "export":
        if args.config is None:
            raise SystemExit("--config is required for export")
        handle_export(args.config)
        return
    if args.command == "train":
        if args.config is None:
            raise SystemExit("--config is required for train")
        handle_train(args.config)
        return

    raise SystemExit(f"Unknown command '{args.command}'")
