"""
Inference module for production deployment.

Provides:
- Test-Time Augmentation (TTA) with multi-scale and horizontal flip
- Uncertainty-triggered adaptive TTA (only runs TTA on uncertain samples)
- Production prediction API with calibration and conformal validity
"""

from .tta import TTAConfig, ClassificationTTA
from .predict import predict, predict_batch, RoadworkClassifier
from .ensemble import EnsembleClassifier

__all__ = [
    "TTAConfig",
    "ClassificationTTA",
    "predict",
    "predict_batch",
    "RoadworkClassifier",
    "EnsembleClassifier",
]
