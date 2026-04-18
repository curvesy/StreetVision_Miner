from __future__ import annotations

from pathlib import Path

from roadwork_classifier_v1.config.load import load_experiment_config

CONF_ROOT = Path(__file__).resolve().parents[1] / "conf" / "experiments"


def test_loads_full_first_experiment_config() -> None:
    path = CONF_ROOT / "cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml"
    config = load_experiment_config(path)

    assert config.run.name == "cradiov4h_dual_lora_r64_pissa_lpft_wsd"
    assert config.model.feature_mode == "dual"
    assert config.data.dataset_name == "natix"
    assert config.train.stage1.scheduler == "wsd"
    assert config.calibration.method == "temperature"
    assert config.tta.views[0].transform == "identity"


def test_loads_inherited_ablation_config() -> None:
    path = CONF_ROOT / "cradiov4h_best_feature_dora_r32_10ep_ablation.yaml"
    config = load_experiment_config(path)

    assert config.run.name == "cradiov4h_dual_lora_r64_pissa_lpft_wsd"
    assert config.peft.method == "dora"
    assert config.peft.use_dora is True
    assert config.peft.r == 32
    assert config.train.stage1.epochs == 10


def test_loads_a6000_configs_with_soup_overrides() -> None:
    baseline = load_experiment_config(CONF_ROOT / "a6000_natix_baseline.yaml")
    proof = load_experiment_config(CONF_ROOT / "a6000_natix_proof.yaml")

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


def test_loads_a6000_ladder_configs() -> None:
    lr_low = load_experiment_config(CONF_ROOT / "a6000_lr_5e5_r64.yaml")
    lr_mid = load_experiment_config(CONF_ROOT / "a6000_lr_1e4_r64.yaml")
    lr_high = load_experiment_config(CONF_ROOT / "a6000_lr_2e4_r64.yaml")
    rank_r32 = load_experiment_config(CONF_ROOT / "a6000_natix_baseline_r32.yaml")
    dora = load_experiment_config(CONF_ROOT / "a6000_dora_r32.yaml")
    siglip2 = load_experiment_config(CONF_ROOT / "a6000_siglip2.yaml")

    assert lr_low.train.stage1.lr_lora == 0.00005
    assert lr_mid.train.stage1.lr_lora == 0.0001
    assert lr_high.train.stage1.lr_lora == 0.0002

    assert rank_r32.peft.r == 32
    assert rank_r32.peft.method == "lora"

    assert dora.peft.method == "dora"
    assert dora.peft.use_dora is True
    assert dora.peft.r == 32

    assert siglip2.model.feature_mode == "siglip2"
