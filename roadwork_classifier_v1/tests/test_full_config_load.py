from __future__ import annotations

from pathlib import Path

from roadwork_classifier_v1.config.load import load_experiment_config


def test_loads_full_first_experiment_config() -> None:
    path = Path("roadwork_classifier_v1/conf/experiments/cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml")
    config = load_experiment_config(path)

    assert config.run.name == "cradiov4h_dual_lora_r64_pissa_lpft_wsd"
    assert config.model.feature_mode == "dual"
    assert config.data.dataset_name == "natix"
    assert config.train.stage1.scheduler == "wsd"
    assert config.calibration.method == "temperature"
    assert config.tta.views[0].transform == "identity"


def test_loads_inherited_ablation_config() -> None:
    path = Path("roadwork_classifier_v1/conf/experiments/cradiov4h_best_feature_dora_r32_10ep_ablation.yaml")
    config = load_experiment_config(path)

    assert config.run.name == "cradiov4h_dual_lora_r64_pissa_lpft_wsd"
    assert config.peft.method == "dora"
    assert config.peft.use_dora is True
    assert config.peft.r == 32
    assert config.train.stage1.epochs == 10


def test_loads_a6000_configs_with_soup_overrides() -> None:
    baseline = load_experiment_config(Path("roadwork_classifier_v1/conf/experiments/a6000_natix_baseline.yaml"))
    proof = load_experiment_config(Path("roadwork_classifier_v1/conf/experiments/a6000_natix_proof.yaml"))

    assert baseline.run.name == "a6000_natix_baseline"
    assert baseline.data.manifest_path == "$HOME/data/natix/manifest.jsonl"
    assert baseline.soup.method == "greedy"
    assert baseline.soup.candidate_source == "ema_candidates"
    assert baseline.calibration.method == "enhanced"

    assert proof.run.name == "a6000_natix_proof"
    assert proof.train.stage1.epochs == 4
    assert proof.train.stage2.enabled is False
    assert proof.soup.method == "uniform"
    assert proof.soup.top_k == 4
