"""
Ensemble inference combining multiple backbone predictions.

Combines DINOv3-H + C-RADIOv4-H (or any N models) for maximum accuracy.
Complementary backbones produce orthogonal errors → ensemble reduces both FP and FN.

Usage:
    CLI:
        python -m roadwork_classifier.infer.ensemble \
            --run-dirs runs/dinov3h_apex runs/cradiov4h_apex \
            --images img1.jpg img2.jpg

    Library:
        from roadwork_classifier.infer.ensemble import EnsembleClassifier

        ensemble = EnsembleClassifier([
            "runs/dinov3h_apex",
            "runs/cradiov4h_apex",
        ])
        result = ensemble.predict("image.jpg")
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Union, Optional

import numpy as np
import torch
from PIL import Image

from .predict import RoadworkClassifier


class EnsembleClassifier:
    """Ensemble of multiple RoadworkClassifier models.

    Combines predictions via probability averaging (uniform or weighted).
    Each model runs independently with its own TTA and calibration.

    Args:
        run_dirs: List of run directories (each a trained model)
        weights: Optional weight per model (default: uniform)
        device: Device override (default: auto)
        compile_model: Whether to torch.compile each model
    """

    def __init__(
        self,
        run_dirs: list[str | Path],
        weights: list[float] | None = None,
        device: str | None = None,
        compile_model: bool = False,
    ):
        if len(run_dirs) < 2:
            raise ValueError(f"Ensemble needs at least 2 models, got {len(run_dirs)}")

        self.run_dirs = [Path(d) for d in run_dirs]

        # Normalize weights
        if weights is None:
            self.weights = [1.0 / len(run_dirs)] * len(run_dirs)
        else:
            if len(weights) != len(run_dirs):
                raise ValueError(f"weights length {len(weights)} != run_dirs length {len(run_dirs)}")
            total = sum(weights)
            self.weights = [w / total for w in weights]

        # Load all models
        print(f"Loading ensemble of {len(run_dirs)} models...")
        self.classifiers = []
        for rd in run_dirs:
            clf = RoadworkClassifier(rd, device=device, compile_model=compile_model)
            self.classifiers.append(clf)

        print(f"Ensemble ready: {len(self.classifiers)} models, weights={self.weights}")

    def predict(
        self,
        image: Union[str, Path, Image.Image],
        use_tta: str = "auto",
        threshold: float = 0.5,
    ) -> dict:
        """Predict using ensemble averaging.

        Each model produces a probability. The ensemble averages them
        (weighted) and applies the threshold to the average.

        Args:
            image: Image path or PIL Image
            use_tta: TTA policy for each model
            threshold: Decision threshold on averaged probability

        Returns:
            Prediction dict with per-model and ensemble results
        """
        per_model = []
        for clf in self.classifiers:
            result = clf.predict(image, use_tta=use_tta)
            per_model.append(result)

        # Weighted average of raw probabilities
        raw_probs = [r["prob_roadwork"] for r in per_model]
        ensemble_prob_raw = sum(w * p for w, p in zip(self.weights, raw_probs))

        # Weighted average of calibrated probabilities
        cal_probs = [r["prob_calibrated"] for r in per_model]
        ensemble_prob_cal = sum(w * p for w, p in zip(self.weights, cal_probs))

        # Agreement analysis
        individual_labels = [r["label"] for r in per_model]
        agreement = sum(individual_labels) / len(individual_labels)

        # Final prediction from calibrated ensemble
        use_calibrated = any(r["calibration_method"] != "raw" for r in per_model)
        final_prob = ensemble_prob_cal if use_calibrated else ensemble_prob_raw
        label = 1 if final_prob > threshold else 0

        return {
            "label": label,
            "label_name": "roadwork" if label == 1 else "negative",
            "prob_ensemble_raw": float(ensemble_prob_raw),
            "prob_ensemble_calibrated": float(ensemble_prob_cal),
            "threshold_used": float(threshold),
            "agreement": float(agreement),
            "num_models": len(self.classifiers),
            "weights": self.weights,
            "per_model": [
                {
                    "run_dir": str(r["run_dir"]),
                    "prob_raw": r["prob_roadwork"],
                    "prob_calibrated": r["prob_calibrated"],
                    "label": r["label"],
                    "tta_triggered": r["tta_triggered"],
                }
                for r in per_model
            ],
        }

    def predict_selective(
        self,
        image: Union[str, Path, Image.Image],
        uncertainty_threshold: float = 0.15,
        use_tta: str = "auto",
        threshold: float = 0.5,
    ) -> dict:
        """Selective ensemble: only fire secondary models when primary is uncertain.

        Uses the first model (typically DINOv3) as primary. If its uncertainty
        exceeds the threshold, fires remaining models and averages.
        Saves ~85% of ensemble compute on confident predictions.

        Args:
            image: Image path or PIL Image
            uncertainty_threshold: Fire ensemble when |prob - 0.5| < this
            use_tta: TTA policy
            threshold: Decision threshold

        Returns:
            Prediction dict with selective ensemble results
        """
        # Primary model prediction
        primary = self.classifiers[0]
        primary_result = primary.predict(image, use_tta=use_tta)
        primary_prob = primary_result["prob_roadwork"]

        # Check uncertainty: distance from decision boundary
        uncertainty = abs(primary_prob - 0.5)
        ensemble_triggered = uncertainty < uncertainty_threshold

        if not ensemble_triggered:
            # Confident — trust primary alone
            label = 1 if primary_prob > threshold else 0
            return {
                "label": label,
                "label_name": "roadwork" if label == 1 else "negative",
                "prob_final": float(primary_prob),
                "uncertainty": float(1.0 - 2.0 * uncertainty),
                "ensemble_triggered": False,
                "num_models_used": 1,
                "primary_prob": float(primary_prob),
                "threshold_used": float(threshold),
            }

        # Uncertain — fire all secondary models
        all_probs = [primary_prob]
        all_weights = [self.weights[0]]

        for i, clf in enumerate(self.classifiers[1:], 1):
            result = clf.predict(image, use_tta=use_tta)
            all_probs.append(result["prob_roadwork"])
            all_weights.append(self.weights[i])

        # Weighted average
        total_weight = sum(all_weights)
        ensemble_prob = sum(w * p for w, p in zip(all_weights, all_probs)) / total_weight

        label = 1 if ensemble_prob > threshold else 0
        return {
            "label": label,
            "label_name": "roadwork" if label == 1 else "negative",
            "prob_final": float(ensemble_prob),
            "uncertainty": float(1.0 - 2.0 * uncertainty),
            "ensemble_triggered": True,
            "num_models_used": len(self.classifiers),
            "primary_prob": float(primary_prob),
            "per_model_probs": [float(p) for p in all_probs],
            "threshold_used": float(threshold),
        }

    def predict_batch(
        self,
        images: list[Union[str, Path, Image.Image]],
        use_tta: str = "off",
        threshold: float = 0.5,
        selective: bool = False,
        uncertainty_threshold: float = 0.15,
    ) -> list[dict]:
        """Predict on multiple images.

        Args:
            selective: If True, use selective ensemble (primary-first)
        """
        if selective:
            return [
                self.predict_selective(img, uncertainty_threshold, use_tta, threshold)
                for img in images
            ]
        return [self.predict(img, use_tta=use_tta, threshold=threshold) for img in images]

    def evaluate(
        self,
        images: list[Union[str, Path]],
        labels: list[int],
        threshold: float = 0.5,
    ) -> dict:
        """Evaluate ensemble on labeled data.

        Args:
            images: List of image paths
            labels: Ground truth labels (0 or 1)
            threshold: Decision threshold

        Returns:
            Dict with accuracy, MCC, per-model comparison
        """
        from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score

        predictions = self.predict_batch(images, use_tta="off", threshold=threshold)

        ensemble_probs = [p["prob_ensemble_raw"] for p in predictions]
        ensemble_labels = [p["label"] for p in predictions]

        results = {
            "ensemble": {
                "accuracy": accuracy_score(labels, ensemble_labels),
                "mcc": matthews_corrcoef(labels, ensemble_labels),
                "auroc": roc_auc_score(labels, ensemble_probs),
            },
            "per_model": [],
        }

        # Per-model metrics
        for i, clf in enumerate(self.classifiers):
            model_probs = [p["per_model"][i]["prob_raw"] for p in predictions]
            model_labels = [p["per_model"][i]["label"] for p in predictions]
            results["per_model"].append({
                "run_dir": str(self.run_dirs[i]),
                "accuracy": accuracy_score(labels, model_labels),
                "mcc": matthews_corrcoef(labels, model_labels),
                "auroc": roc_auc_score(labels, model_probs),
            })

        return results


def main():
    """CLI entry point for ensemble inference."""
    parser = argparse.ArgumentParser(
        description="Ensemble Roadwork Classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run-dirs", nargs="+", required=True,
        help="Paths to run directories (one per model)",
    )
    parser.add_argument(
        "--images", nargs="+", required=True,
        help="Image file paths",
    )
    parser.add_argument(
        "--weights", nargs="+", type=float, default=None,
        help="Model weights (default: uniform)",
    )
    parser.add_argument(
        "--tta", type=str, default="auto", choices=["off", "light", "full", "auto"],
        help="TTA policy (default: auto)",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Decision threshold (default: 0.5)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSON file (default: stdout)",
    )

    args = parser.parse_args()

    ensemble = EnsembleClassifier(args.run_dirs, weights=args.weights)

    results = []
    for img_path in args.images:
        result = ensemble.predict(img_path, use_tta=args.tta, threshold=args.threshold)
        result["image"] = str(img_path)
        results.append(result)

    output = {
        "run_dirs": args.run_dirs,
        "weights": ensemble.weights,
        "tta_policy": args.tta,
        "threshold": args.threshold,
        "predictions": results,
    }

    if args.output:
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"Results saved to {args.output}")
    else:
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
