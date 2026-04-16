from __future__ import annotations

import json

from roadwork_classifier_v1.analysis.roadwork_validation import evaluate_external_predictions


def test_external_validation_summary(tmp_path) -> None:
    records = [
        {"bucket": "day", "label": 1, "probability": 0.9},
        {"bucket": "day", "label": 0, "probability": 0.2},
        {"bucket": "night", "label": 1, "probability": 0.8},
        {"bucket": "night", "label": 0, "probability": 0.7},
    ]
    out = tmp_path / "external.json"
    summary = evaluate_external_predictions(records, output_path=out)
    assert "overall" in summary
    assert set(summary["buckets"]) == {"day", "night"}
    assert json.loads(out.read_text())["overall"]["accuracy"] >= 0.0
