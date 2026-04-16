from __future__ import annotations

import pytest

from roadwork_classifier_v1.config.schema import ModelConfig


def test_accepts_public_cradio_feature_modes() -> None:
    for mode in ("dual", "siglip2", "blended"):
        assert ModelConfig(feature_mode=mode).feature_mode == mode


def test_rejects_old_invalid_cradio_feature_modes() -> None:
    for mode in ("dual_blend", "siglip_summary", "dinov3_summary_or_pooled"):
        with pytest.raises(ValueError):
            ModelConfig(feature_mode=mode)

