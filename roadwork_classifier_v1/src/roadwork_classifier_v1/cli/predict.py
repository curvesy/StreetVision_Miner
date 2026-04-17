"""Export-side prediction CLI handlers."""

from __future__ import annotations

from pathlib import Path

from roadwork_classifier_v1.infer.predictor import build_cradio_predictor_from_export


def handle_predict_export(export_dir: Path, images: list[Path]) -> None:
    predictor = build_cradio_predictor_from_export(export_dir)
    rows = []
    for image in images:
        result = predictor.predict_path(image)
        rows.append(
            {
                "image": str(image),
                "prediction": int(result["prediction"].item()),
                "probability": float(result["probability"].item()),
                "threshold": float(predictor.threshold),
                "run_name": predictor.manifest.run_name,
                "feature_mode": predictor.manifest.feature_mode,
            }
        )
    print(rows[0] if len(rows) == 1 else rows)
