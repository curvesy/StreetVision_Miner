from __future__ import annotations

import json

import pytest
import torch
from PIL import Image
from torch import nn

from roadwork_classifier_v1.config.schemas.data import DataConfig
from roadwork_classifier_v1.data.datasets import load_dataset_dict
from roadwork_classifier_v1.data.prepare import prepare_natix_dataset
from roadwork_classifier_v1.data.sources.natix import iter_natix_records, prepare_natix_records
from roadwork_classifier_v1.eval.evaluator import load_model_from_artifact
from roadwork_classifier_v1.train.optimizers import split_stage2_llrd_param_groups


def test_prepare_natix_dataset_writes_manifest_and_dataset_info(tmp_path, monkeypatch) -> None:
    from roadwork_classifier_v1.data.sources import natix

    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_cache"))

    rows = [
        {
            "image": Image.new("RGB", (8, 8), color=(index, index, index)),
            "label": index % 2,
            "sample_id": f"sample_{index}",
            "sequence_id": f"seq_{index // 2}",
        }
        for index in range(40)
    ]

    monkeypatch.setattr(natix, "load_dataset", lambda *args, **kwargs: rows)
    result = prepare_natix_dataset(tmp_path / "natix", threads=1)

    assert result.total == 40
    manifest = result.manifest_path
    dataset_info = json.loads(result.dataset_info_path.read_text(encoding="utf-8"))
    assert manifest.exists()
    assert dataset_info["source"] == "natix"
    assert dataset_info["manifest_sha256"] == result.manifest_sha256

    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assert records[0]["image_path"].startswith("images/")
    assert records[0]["sha256"]

    config = DataConfig(manifest_path=str(manifest), val_model_split=0.10, val_calib_split=0.05, test_split=0.10)
    dsd = load_dataset_dict(config, seed=7)
    train_path = dsd["train"][0]["image_path"]
    assert str(train_path).startswith(str((tmp_path / "natix").resolve()))


def test_iter_natix_records_streams_and_prepare_records_requires_cap(monkeypatch) -> None:
    from roadwork_classifier_v1.data.sources import natix

    rows = [
        {"image": Image.new("RGB", (4, 4), color=(index, index, index)), "label": index % 2, "sample_id": f"s{index}"}
        for index in range(3)
    ]
    monkeypatch.setattr(natix, "load_dataset", lambda *args, **kwargs: rows)

    streamed = list(iter_natix_records(max_samples=2))
    assert len(streamed) == 2

    with pytest.raises(RuntimeError):
        prepare_natix_records()


def test_load_model_from_artifact_is_stage_strict(tmp_path, monkeypatch) -> None:
    from roadwork_classifier_v1.config.schemas.calibration import CalibrationConfig, TTAConfig
    from roadwork_classifier_v1.config.schemas.experiment import ExperimentConfig
    from roadwork_classifier_v1.config.schemas.model import ModelConfig
    from roadwork_classifier_v1.config.schemas.peft import PeftConfig
    from roadwork_classifier_v1.config.schemas.runtime import RunConfig
    from roadwork_classifier_v1.config.schemas.train import TrainConfig
    from roadwork_classifier_v1.eval import evaluator

    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Linear(4, 4)
            self.head = nn.Linear(4, 2)

    monkeypatch.setattr(evaluator, "build_cradiov4", lambda config: (None, DummyModel()))
    monkeypatch.setattr(evaluator, "load_peft_artifact", lambda model, path, merge=False: model)

    artifact = tmp_path / "stage1_artifact"
    artifact.mkdir()
    torch.save({"x": torch.tensor([1.0])}, artifact / "full_model.pt")
    (artifact / "artifact.json").write_text(json.dumps({"stage": "stage1"}), encoding="utf-8")

    config = ExperimentConfig(
        run=RunConfig(name="r"),
        model=ModelConfig(backbone_type="cradiov4", model_name_or_path="repo"),
        data=DataConfig(),
        peft=PeftConfig(),
        train=TrainConfig(),
        calibration=CalibrationConfig(),
        tta=TTAConfig(),
    )

    with pytest.raises(FileNotFoundError):
        load_model_from_artifact(config, artifact, expected_artifact_type="peft", expected_stage="stage1")

    with pytest.raises(ValueError):
        load_model_from_artifact(config, artifact, expected_artifact_type="full", expected_stage="stage2_partial")


def test_split_stage2_llrd_param_groups_applies_decay() -> None:
    class DummyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4)])

    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = DummyBackbone()
            self.head = nn.Linear(4, 2)

    model = DummyModel()
    for param in model.parameters():
        param.requires_grad = False
    for layer in model.backbone.blocks[-2:]:
        for param in layer.parameters():
            param.requires_grad = True
    for param in model.head.parameters():
        param.requires_grad = True

    groups = split_stage2_llrd_param_groups(model, lr=1e-4, llrd_decay=0.9, weight_decay=0.1)
    lrs = sorted({round(group["lr"], 8) for group in groups}, reverse=True)
    assert 0.0001 in lrs
    assert round(0.00009, 8) in lrs
