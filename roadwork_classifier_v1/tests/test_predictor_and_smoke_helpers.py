from __future__ import annotations

import json
from types import SimpleNamespace

import torch
from PIL import Image
from torch import nn

from roadwork_classifier_v1.cli.gpu_smoke import handle_gpu_smoke
from roadwork_classifier_v1.cli.validate_data import handle_validate_data
from roadwork_classifier_v1.config.schemas.calibration import CalibrationConfig, TTAConfig
from roadwork_classifier_v1.config.schemas.data import DataConfig
from roadwork_classifier_v1.config.schemas.experiment import ExperimentConfig
from roadwork_classifier_v1.config.schemas.model import ModelConfig
from roadwork_classifier_v1.config.schemas.peft import PeftConfig
from roadwork_classifier_v1.config.schemas.runtime import RunConfig
from roadwork_classifier_v1.config.schemas.train import TrainConfig
from roadwork_classifier_v1.infer.predictor import ExportPredictor
from roadwork_classifier_v1.train.callbacks import EMAArtifactSnapshotCallback
from roadwork_classifier_v1.train.ema import EMA


def test_ema_snapshot_callback_saves_and_prunes(tmp_path) -> None:
    model = nn.Linear(4, 2)
    ema = EMA(model, decay=0.9, update_after_step=0)
    ema.update(model)

    def _save_candidate(model, ema, path):
        path.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path / "full_model.pt")
        torch.save(ema.state_dict(), path / "shadow.pt")
        return path

    callback = EMAArtifactSnapshotCallback(
        ema=ema,
        snapshots_dir=tmp_path / "snapshots",
        save_candidate=_save_candidate,
        stage_name="stage2_partial",
        max_keep=2,
        start_ratio=0.0,
        every_save=1,
    )

    class State:
        def __init__(self, step: int):
            self.global_step = step
            self.max_steps = 10
            self.epoch = float(step)

    callback.on_save(None, State(3), None, model=model)
    callback.on_save(None, State(4), None, model=model)
    callback.on_save(None, State(5), None, model=model)

    snapshots = sorted((tmp_path / "snapshots").glob("ema_step_*"))
    assert len(snapshots) == 2
    assert snapshots[-1].name.endswith("00000005")


def test_export_predictor_validates_and_predicts(tmp_path) -> None:
    export_dir = tmp_path / "export"
    (export_dir / "weights").mkdir(parents=True)
    (export_dir / "decision").mkdir()
    (export_dir / "preprocessing").mkdir()
    (export_dir / "metadata").mkdir()

    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(3 * 8 * 8, 2)

        def forward(self, pixel_values):
            flat = pixel_values.reshape(pixel_values.shape[0], -1)
            return type("Out", (), {"logits": self.linear(flat)})

    model = DummyModel()
    torch.save(model.state_dict(), export_dir / "weights" / "model_state.pt")
    (export_dir / "decision" / "threshold.json").write_text(json.dumps({"threshold": 0.5}), encoding="utf-8")
    (export_dir / "decision" / "calibration.json").write_text("{}", encoding="utf-8")
    (export_dir / "decision" / "label_schema.json").write_text('{"0":"negative","1":"roadwork"}', encoding="utf-8")
    (export_dir / "preprocessing" / "image_size.json").write_text('{"height":8,"width":8}', encoding="utf-8")
    (export_dir / "preprocessing" / "normalization.json").write_text('{"mean":[0,0,0],"std":[1,1,1]}', encoding="utf-8")
    (export_dir / "metadata" / "metrics.json").write_text('{"mcc":0.5}', encoding="utf-8")
    (export_dir / "metadata" / "export_manifest.json").write_text(
        json.dumps(
            {
                "model_version": "v1",
                "run_name": "r",
                "backbone": "cradiov4",
                "feature_mode": "dual",
                "input_resolution": 8,
                "peft_method": "lora",
                "threshold": 0.5,
                "calibration_method": "temperature",
                "metrics": {"mcc": 0.5},
                "export_format": "torch_state_dict",
            }
        ),
        encoding="utf-8",
    )
    image_path = tmp_path / "img.jpg"
    Image.new("RGB", (8, 8), color=(120, 120, 120)).save(image_path)

    predictor = ExportPredictor(export_dir, DummyModel())
    out = predictor.predict_path(image_path)
    assert "probability" in out
    assert out["prediction"].numel() == 1


def test_gpu_smoke_helper_writes_summary(tmp_path, monkeypatch) -> None:
    dummy_manifest = tmp_path / "manifest.jsonl"
    dummy_manifest.write_text(
        json.dumps({"sample_id": "a", "image_path": "x.jpg", "label": 1, "sha256": "h"}) + "\n",
        encoding="utf-8",
    )

    from roadwork_classifier_v1.cli import gpu_smoke as mod

    config = ExperimentConfig(
        run=RunConfig(name="smoke", output_root=str(tmp_path / "runs")),
        model=ModelConfig(backbone_type="cradiov4", model_name_or_path="repo"),
        data=DataConfig(manifest_path=str(dummy_manifest)),
        peft=PeftConfig(),
        train=TrainConfig(),
        calibration=CalibrationConfig(),
        tta=TTAConfig(),
    )
    monkeypatch.setattr(mod, "load_experiment_config", lambda path: config)
    monkeypatch.setattr(
        mod,
        "prepare_dataset",
        lambda **kwargs: SimpleNamespace(manifest_path=dummy_manifest),
    )
    monkeypatch.setattr(mod, "validate_manifest_file", lambda path: {"passed": True, "total": 1})
    monkeypatch.setattr(mod, "split_leakage_report", lambda datasets: {"passed": True, "collisions": []})
    monkeypatch.setattr(mod, "load_run_datasets", lambda config, out: {"train": [], "val_model": []})
    monkeypatch.setattr(mod, "run_smoke_stage", lambda config, datasets: {"mcc": 0.5, "natix_reward": 0.5})

    def _init_run(cfg):
        out = mod.run_dir(cfg)
        out.mkdir(parents=True, exist_ok=True)
        return out

    monkeypatch.setattr(mod, "initialize_run", _init_run)

    handle_gpu_smoke(
        config_path=tmp_path / "dummy.yaml",
        prepare_source="natix",
        prepare_output=tmp_path / "prepared",
        max_samples=8,
        threads=1,
        overwrite=False,
    )
    summary_path = tmp_path / "runs" / "smoke_gpu_smoke" / "gpu_smoke_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["smoke_metrics"]["mcc"] == 0.5


def test_gpu_smoke_expands_manifest_env_var(tmp_path, monkeypatch) -> None:
    manifest_dir = tmp_path / "natix"
    manifest_dir.mkdir()
    manifest_path = manifest_dir / "manifest.jsonl"
    manifest_path.write_text(
        json.dumps({"sample_id": "a", "image_path": "x.jpg", "label": 1, "sha256": "h"}) + "\n",
        encoding="utf-8",
    )

    from roadwork_classifier_v1.cli import gpu_smoke as mod

    monkeypatch.setenv("HOME", str(tmp_path))
    config = ExperimentConfig(
        run=RunConfig(name="smoke", output_root=str(tmp_path / "runs")),
        model=ModelConfig(backbone_type="cradiov4", model_name_or_path="repo"),
        data=DataConfig(manifest_path="$HOME/natix/manifest.jsonl"),
        peft=PeftConfig(),
        train=TrainConfig(),
        calibration=CalibrationConfig(),
        tta=TTAConfig(),
    )
    monkeypatch.setattr(mod, "load_experiment_config", lambda path: config)
    seen: dict[str, object] = {}

    def _validate(path):
        seen["manifest_path"] = path
        return {"passed": True, "total": 1}

    monkeypatch.setattr(mod, "validate_manifest_file", _validate)
    monkeypatch.setattr(mod, "split_leakage_report", lambda datasets: {"passed": True, "collisions": []})
    monkeypatch.setattr(mod, "load_run_datasets", lambda config, out: {"train": [], "val_model": []})
    monkeypatch.setattr(mod, "run_smoke_stage", lambda config, datasets: {"mcc": 0.5})

    def _init_run(cfg):
        out = mod.run_dir(cfg)
        out.mkdir(parents=True, exist_ok=True)
        return out

    monkeypatch.setattr(mod, "initialize_run", _init_run)

    handle_gpu_smoke(
        config_path=tmp_path / "dummy.yaml",
        prepare_source=None,
        prepare_output=None,
        max_samples=None,
        threads=1,
        overwrite=False,
    )

    assert seen["manifest_path"] == manifest_path


def test_validate_data_expands_manifest_env_var(tmp_path, monkeypatch, capsys) -> None:
    manifest_dir = tmp_path / "natix"
    manifest_dir.mkdir()
    manifest_path = manifest_dir / "manifest.jsonl"
    manifest_path.write_text(
        json.dumps({"sample_id": "a", "image_path": "x.jpg", "label": 1, "sha256": "h"}) + "\n",
        encoding="utf-8",
    )

    from roadwork_classifier_v1.cli import validate_data as mod

    monkeypatch.setenv("HOME", str(tmp_path))
    config = ExperimentConfig(
        run=RunConfig(name="validate", output_root=str(tmp_path / "runs")),
        model=ModelConfig(backbone_type="cradiov4", model_name_or_path="repo"),
        data=DataConfig(manifest_path="$HOME/natix/manifest.jsonl"),
        peft=PeftConfig(),
        train=TrainConfig(),
        calibration=CalibrationConfig(),
        tta=TTAConfig(),
    )
    monkeypatch.setattr(mod, "load_experiment_config", lambda path: config)
    monkeypatch.setattr(mod, "load_dataset_dict", lambda config, output_dir=None: {"train": [1], "val_model": [1]})
    monkeypatch.setattr(mod, "split_leakage_report", lambda datasets: {"passed": True, "collisions": []})
    seen: dict[str, object] = {}

    def _validate(path):
        seen["manifest_path"] = path
        return {"passed": True, "total": 1}

    monkeypatch.setattr(mod, "validate_manifest_file", _validate)

    handle_validate_data(tmp_path / "dummy.yaml")

    assert seen["manifest_path"] == manifest_path
    assert str(manifest_path) in capsys.readouterr().out
