"""
Roadwork Classifier — Production-grade binary classifier for dashcam roadwork detection.

Training:
    python -m roadwork_classifier.train.run --experiment dinov3h_apex

Inference:
    from roadwork_classifier.infer import RoadworkClassifier
    clf = RoadworkClassifier("runs/dinov3h_apex")
    result = clf.predict("image.jpg")

Ensemble:
    from roadwork_classifier.infer import EnsembleClassifier
    ensemble = EnsembleClassifier(["runs/dinov3h_apex", "runs/cradiov4h_apex"])
    result = ensemble.predict("image.jpg")
"""

__version__ = "2.0.0"
