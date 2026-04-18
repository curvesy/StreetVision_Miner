from __future__ import annotations

import json

import torch

from roadwork_classifier_v1.config.schema import ExperimentConfig
from roadwork_classifier_v1.train.stages import soup as soup_stage


def _config() -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "run": {"name": "r"},
            "model": {},
            "data": {},
            "peft": {},
            "train": {},
            "soup": {"method": "greedy", "top_k": 8},
            "calibration": {},
            "tta": {},
        }
    )


def test_explicit_stage_candidates(tmp_path) -> None:
    (tmp_path / "stage1" / "candidate_raw").mkdir(parents=True)
    (tmp_path / "stage1" / "candidate_ema").mkdir(parents=True)
    found = soup_stage.explicit_stage_candidates(tmp_path, "stage1")
    assert [path.name for path in found] == ["candidate_raw", "candidate_ema"]


def test_greedy_full_model_soup_prefers_improving_candidate(tmp_path, monkeypatch) -> None:
    config = _config()
    a = tmp_path / "a"
    b = tmp_path / "b"
    c = tmp_path / "c"
    for path, weight in ((a, 1.0), (b, 3.0), (c, 2.0)):
        path.mkdir()
        torch.save({"w": torch.tensor([weight])}, path / "full_model.pt")

    def fake_eval(_config, _datasets, artifact, split, threshold=None):
        del _config, _datasets, split, threshold
        value = float(torch.load(artifact / "full_model.pt", weights_only=True)["w"].item())
        return {"natix_reward": -abs(2.0 - value), "mcc": value}

    monkeypatch.setattr(soup_stage, "evaluate_artifact_on_split", fake_eval)
    artifact, metrics, report = soup_stage.run_soup_stage(
        config,
        datasets={},
        candidate_artifacts=[a, b, c],
        output_dir=tmp_path / "soup",
        stage_label="stage2_partial",
    )
    assert artifact.exists()
    assert metrics["natix_reward"] == 0.0
    assert report["included"]
    comparison = json.loads((tmp_path / "soup" / "soup_report.json").read_text())
    assert comparison["method"] == "greedy"


def test_uniform_full_model_soup_averages_candidates(tmp_path, monkeypatch) -> None:
    config = _config()
    config.soup.method = "uniform"
    a = tmp_path / "a"
    b = tmp_path / "b"
    for path, weight in ((a, 1.0), (b, 3.0)):
        path.mkdir()
        torch.save({"w": torch.tensor([weight])}, path / "full_model.pt")

    def fake_eval(_config, _datasets, artifact, split, threshold=None):
        del _config, _datasets, split, threshold
        value = float(torch.load(artifact / "full_model.pt", weights_only=True)["w"].item())
        return {"natix_reward": value, "mcc": value}

    monkeypatch.setattr(soup_stage, "evaluate_artifact_on_split", fake_eval)
    artifact, metrics, _report = soup_stage.run_soup_stage(
        config,
        datasets={},
        candidate_artifacts=[a, b],
        output_dir=tmp_path / "uniform",
        stage_label="stage2_partial",
    )
    assert artifact.exists()
    assert metrics["natix_reward"] == 2.0


def test_similarity_greedy_rejects_low_cosine_candidate(tmp_path, monkeypatch) -> None:
    config = _config()
    config.soup.method = "similarity_greedy"
    config.soup.similarity_min_cosine = 0.5
    a = tmp_path / "a"
    b = tmp_path / "b"
    c = tmp_path / "c"
    for path, weight in ((a, 1.0), (b, 1.1), (c, -3.0)):
        path.mkdir()
        torch.save({"w": torch.tensor([weight])}, path / "full_model.pt")

    def fake_eval(_config, _datasets, artifact, split, threshold=None):
        del _config, _datasets, split, threshold
        value = float(torch.load(artifact / "full_model.pt", weights_only=True)["w"].item())
        return {"natix_reward": value, "mcc": value}

    monkeypatch.setattr(soup_stage, "evaluate_artifact_on_split", fake_eval)
    _artifact, _metrics, report = soup_stage.run_soup_stage(
        config,
        datasets={},
        candidate_artifacts=[a, b, c],
        output_dir=tmp_path / "sim_soup",
        stage_label="stage2_partial",
    )
    rejected_paths = {item["path"] for item in report["similarity_rejected"]}
    assert str(c) in rejected_paths
