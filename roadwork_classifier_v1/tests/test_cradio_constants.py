from __future__ import annotations

from roadwork_classifier_v1.models.cradio.constants import adaptor_name_candidates, required_adaptors


def test_cradio_required_adaptors() -> None:
    assert required_adaptors("blended") == []
    assert required_adaptors("siglip2") == ["siglip2-g"]
    assert required_adaptors("dual")[0] == "siglip2-g"


def test_cradio_dual_accepts_dinov3_aliases() -> None:
    candidates = adaptor_name_candidates("dual")
    assert ["siglip2-g", "dino_v3_7b"] in candidates
    assert ["siglip2-g", "dino_v3"] in candidates

