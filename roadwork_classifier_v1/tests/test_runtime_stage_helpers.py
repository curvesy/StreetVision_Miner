from __future__ import annotations

import json

import pytest
import torch
from torch import nn

from roadwork_classifier_v1.config.schemas.calibration import CalibrationConfig, TTAConfig
from roadwork_classifier_v1.config.schemas.data import DataConfig
from roadwork_classifier_v1.config.schemas.experiment import ExperimentConfig
from roadwork_classifier_v1.config.schemas.model import ModelConfig
from roadwork_classifier_v1.config.schemas.peft import PeftConfig
from roadwork_classifier_v1.config.schemas.runtime import RunConfig
from roadwork_classifier_v1.config.schemas.train import TrainConfig
from roadwork_classifier_v1.infer.tta import should_run_tta
from roadwork_classifier_v1.runtime.guards import assert_min_free_disk
from roadwork_classifier_v1.runtime.verify_stack import collect_versions
from roadwork_classifier_v1.train.checkpointing import latest_valid_checkpoint
from roadwork_classifier_v1.train.callbacks import rank_collapse_report
from roadwork_classifier_v1.train.trainer_factory import build_trainer
from roadwork_classifier_v1.train.stages.lp import load_head_state, lp_passed, save_head_state
from roadwork_classifier_v1.train.stages.stage2_partial import assert_stage2_artifact_if_complete


class ToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(2, 2)


def test_lp_head_state_roundtrip(tmp_path) -> None:
    model = ToyModel()
    path = save_head_state(model, tmp_path)
    with torch.no_grad():
        model.head.weight.add_(1)
    load_head_state(model, path)
    assert path.exists()


def test_lp_gate() -> None:
    assert lp_passed({"mcc": 0.2, "loss": 1.0})
    assert not lp_passed({"mcc": -0.1, "loss": 1.0})


def test_stage2_missing_artifact_fails(tmp_path) -> None:
    stage2 = tmp_path / "stage2"
    stage2.mkdir()
    (stage2 / "stage2_complete.json").write_text(json.dumps({"ok": True}))
    with pytest.raises(FileNotFoundError):
        assert_stage2_artifact_if_complete(tmp_path)


def test_tta_uncertainty_gate() -> None:
    mask = should_run_tta(torch.tensor([0.99, 0.51]), confidence_skip=0.95)
    assert mask.tolist() == [False, True]


def test_collect_versions_has_torch() -> None:
    assert "torch" in collect_versions()


def test_latest_valid_checkpoint_accepts_optimizer_bin(tmp_path) -> None:
    ckpt = tmp_path / "checkpoint-10"
    ckpt.mkdir()
    (ckpt / "trainer_state.json").write_text("{}")
    (ckpt / "optimizer.bin").write_text("x")
    assert latest_valid_checkpoint(tmp_path) == ckpt


def test_rank_collapse_report_ignores_empty_lora_dicts() -> None:
    class EmptyLoRAModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora_A = nn.ModuleDict()
            self.lora_B = nn.ModuleDict()

    model = EmptyLoRAModule()
    assert rank_collapse_report(model) == {}


def test_build_trainer_enables_best_checkpoint_recovery_for_stage1(tmp_path) -> None:
    from datasets import Dataset

    class DummyConfig:
        use_cache = False

    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = DummyConfig()
            self.backbone = nn.Module()
            self.backbone.lora_A = nn.Parameter(torch.ones(4, 4))
            self.backbone.lora_B = nn.Parameter(torch.ones(4, 4))
            self.head = nn.Linear(4, 2)

        def forward(self, pixel_values=None, labels=None, **kwargs):
            logits = self.head(pixel_values.float())
            loss = None
            if labels is not None:
                loss = nn.CrossEntropyLoss()(logits, labels.long())
            return type("Out", (), {"loss": loss, "logits": logits})

    config = ExperimentConfig(
        run=RunConfig(name="r", output_root=str(tmp_path)),
        model=ModelConfig(backbone_type="cradiov4", model_name_or_path="repo"),
        data=DataConfig(),
        peft=PeftConfig(),
        train=TrainConfig(),
        calibration=CalibrationConfig(),
        tta=TTAConfig(),
    )
    dataset = Dataset.from_dict(
        {
            "pixel_values": [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]],
            "labels": [0, 1],
        }
    )

    trainer = build_trainer(DummyModel(), config, dataset, dataset, stage="stage1")

    assert trainer.args.save_strategy.value == "epoch"
    assert trainer.args.save_total_limit == 2
    assert trainer.args.load_best_model_at_end is True
    assert trainer.args.metric_for_best_model == "eval_mcc"
    assert trainer.args.greater_is_better is True
    assert trainer.args.max_grad_norm == 1.0
    assert trainer.args.auto_find_batch_size is True
    assert trainer.args.torch_empty_cache_steps == 4
    assert trainer.args.eval_accumulation_steps == 1
    assert trainer.args.gradient_checkpointing is True
    assert trainer.args.gradient_checkpointing_kwargs == {"use_reentrant": False}


def test_build_trainer_honors_torch_compile_and_wandb_gate(monkeypatch, tmp_path) -> None:
    from datasets import Dataset
    import roadwork_classifier_v1.train.trainer_factory as trainer_factory

    class DummyConfig:
        use_cache = False

    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = DummyConfig()
            self.backbone = nn.Module()
            self.backbone.lora_A = nn.Parameter(torch.ones(4, 4))
            self.backbone.lora_B = nn.Parameter(torch.ones(4, 4))
            self.head = nn.Linear(4, 2)

        def forward(self, pixel_values=None, labels=None, **kwargs):
            logits = self.head(pixel_values.float())
            loss = None
            if labels is not None:
                loss = nn.CrossEntropyLoss()(logits, labels.long())
            return type("Out", (), {"loss": loss, "logits": logits})

    config = ExperimentConfig(
        run=RunConfig(name="r", output_root=str(tmp_path)),
        model=ModelConfig(backbone_type="cradiov4", model_name_or_path="repo", torch_compile=True),
        data=DataConfig(),
        peft=PeftConfig(),
        train=TrainConfig(),
        calibration=CalibrationConfig(),
        tta=TTAConfig(),
    )
    dataset = Dataset.from_dict(
        {
            "pixel_values": [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]],
            "labels": [0, 1],
        }
    )

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    trainer = build_trainer(DummyModel(), config, dataset, dataset, stage="stage1")
    assert trainer.args.torch_compile is True
    assert trainer.args.report_to == []

    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    monkeypatch.setattr(trainer_factory.importlib.util, "find_spec", lambda name: object() if name == "wandb" else None)
    assert trainer_factory._wandb_enabled() is True


def test_disk_guard_fails_when_free_space_is_too_low(tmp_path, monkeypatch) -> None:
    from collections import namedtuple
    import shutil

    usage = namedtuple("usage", ["total", "used", "free"])
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(total=100, used=95, free=5))
    with pytest.raises(RuntimeError):
        assert_min_free_disk(tmp_path, 1.0)
