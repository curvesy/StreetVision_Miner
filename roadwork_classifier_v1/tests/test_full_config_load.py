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

