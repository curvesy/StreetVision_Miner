"""Model card writer."""

from __future__ import annotations

from pathlib import Path

from roadwork_classifier_v1.export.manifest import ExportManifest


def write_model_card(path: Path, manifest: ExportManifest, license_notes: str = "See repository LICENSES.md") -> None:
    text = f"""# Roadwork Classifier v1

## Model

- Backbone: `{manifest.backbone}`
- Feature mode: `{manifest.feature_mode}`
- PEFT method: `{manifest.peft_method}`
- Input resolution: `{manifest.input_resolution}`

## Decision

- Threshold: `{manifest.threshold}`
- Calibration: `{manifest.calibration_method}`

## Metrics

{_metrics_table(manifest.metrics)}

## License And Data Notes

{license_notes}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _metrics_table(metrics: dict[str, float]) -> str:
    lines = ["| Metric | Value |", "|---|---:|"]
    for key, value in sorted(metrics.items()):
        lines.append(f"| `{key}` | {value:.6g} |")
    return "\n".join(lines)

