"""
Training loop and optimization module.

Provides:
- Metrics computation with threshold sweep
- Domain-aware ensemble calibration (Venn-ABERS + Beta + Platt + ATS-CP)
- HF Trainer factory with loss in model.forward() (Transformers 5.x native)
- Full evaluation matrix (raw/calibrated × no-TTA/TTA)
- Training orchestrator with smoke test, PEFT, partial unfreeze, soup
"""

from .metrics import compute_metrics, compute_slice_metrics
from .trainer_factory import build_trainer
from .evaluator import Evaluator
from .run import train, main

__all__ = [
    "compute_metrics",
    "compute_slice_metrics", 
    "build_trainer",
    "Evaluator",
    "train",
    "main",
]
