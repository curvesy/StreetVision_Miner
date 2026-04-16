"""v1 CLI shell.

This starts as a thin command dispatcher. The old project kept too much logic in
one train runner; v1 routes actions to small stage modules.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from roadwork_classifier_v1.config.load import load_experiment_config
from roadwork_classifier_v1.runtime.verify_stack import write_stack_report
from roadwork_classifier_v1.train.pipeline import (
    calibrate_evaluate_export,
    run_full_pipeline,
    run_lp_stage,
    run_smoke_stage,
    run_stage1_stage,
    run_stage2_stage,
)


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


def main() -> None:
    parser = argparse.ArgumentParser(prog="roadwork-v1")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("config-check", "preflight", "smoke", "lp", "stage1", "stage2", "eval", "export", "train"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--config", type=Path, required=False)
        cmd.add_argument("--run-dir", type=Path, required=False)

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
    if args.command == "smoke":
        if args.config is None:
            raise SystemExit("--config is required for smoke")
        metrics = run_smoke_stage(load_experiment_config(args.config))
        print(metrics)
        return
    if args.command == "lp":
        if args.config is None:
            raise SystemExit("--config is required for lp")
        print(run_lp_stage(load_experiment_config(args.config)))
        return
    if args.command == "stage1":
        if args.config is None:
            raise SystemExit("--config is required for stage1")
        print(run_stage1_stage(load_experiment_config(args.config)))
        return
    if args.command == "stage2":
        if args.config is None:
            raise SystemExit("--config is required for stage2")
        print(run_stage2_stage(load_experiment_config(args.config)))
        return
    if args.command in {"eval", "export"}:
        if args.config is None:
            raise SystemExit(f"--config is required for {args.command}")
        print(calibrate_evaluate_export(load_experiment_config(args.config)))
        return
    if args.command == "train":
        if args.config is None:
            raise SystemExit("--config is required for train")
        print(run_full_pipeline(load_experiment_config(args.config)))
        return

    raise SystemExit(f"Unknown command '{args.command}'")


if __name__ == "__main__":
    main()
