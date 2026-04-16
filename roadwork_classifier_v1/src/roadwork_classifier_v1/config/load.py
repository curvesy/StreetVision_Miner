"""Config loading helpers for v1 YAML presets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from roadwork_classifier_v1.config.schema import (
    CalibrationConfig,
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    PeftConfig,
    RunConfig,
    TTAConfig,
    TrainConfig,
)


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment guard
        msg = "PyYAML is required for v1 YAML config loading."
        raise RuntimeError(msg) from exc

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at {path}")
    return data


def preset_path(experiment_path: Path, section: str, preset: str) -> Path:
    """Resolve `conf/<section>/<preset>.yaml` from an experiment config path."""
    conf_root = experiment_path.parents[1]
    path = conf_root / section / f"{preset}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Missing {section} preset '{preset}': {path}")
    return path


def load_experiment_config(path: Path) -> ExperimentConfig:
    """Load an experiment config and resolve all first-path presets.

    Config-check must fail before GPU rental if an experiment references a bad
    preset, old C-RADIO mode name, invalid WSD ratios, or invalid TTA ordering.
    """
    raw = load_yaml(path)

    model = ModelConfig(**_load_preset(raw, path, "model"))
    data = DataConfig(**_load_preset(raw, path, "data"))
    peft = PeftConfig(**_load_preset(raw, path, "peft"))
    train = TrainConfig(**_load_preset(raw, path, "train"))
    calibration = CalibrationConfig(**_load_preset(raw, path, "calibration"))
    tta = TTAConfig(**_load_preset(raw, path, "tta"))
    run = RunConfig(**raw["run"])
    return ExperimentConfig(run=run, model=model, data=data, peft=peft, train=train, calibration=calibration, tta=tta)


def _load_preset(raw: dict[str, Any], path: Path, section: str) -> dict[str, Any]:
    ref = raw.get(section, {})
    if "preset" not in ref:
        raise ValueError(f"Experiment config must define {section}.preset")
    loaded = load_yaml(preset_path(path, section, ref["preset"]))
    overrides = {key: value for key, value in ref.items() if key != "preset"}
    return {**loaded, **overrides}
