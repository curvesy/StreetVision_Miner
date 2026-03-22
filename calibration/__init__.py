"""
Calibration Module (Phase 0.5): Advanced Data Correctness (2026 Ultimate Edition)

Components:
- embedding_extractor.py: DINOv3-H+ (840M) with fallback chain + persistent cache
- duplicate_detector.py: 3-layer detection (MD5 + pHash + DINOv3 cosine)
- threshold_optimizer.py: Interactive labeling UI (250 labels HYBRID mode)
- gps_blocked_splits.py: GPS-blocked train/val/test splits (zero leakage)
- run_calibration.py: Orchestrator with checkpoints + Pydantic validation

Timeline: 2-4 hours (HYBRID mode) | 8-12 hours (ADVANCED mode)

Usage:
    # HYBRID mode (recommended)
    python -m src.data.calibration.run_calibration --mode hybrid

    # ADVANCED mode (multi-objective)
    python -m src.data.calibration.run_calibration --mode advanced

Outputs:
    .cache/embeddings/                    # Persistent embedding cache
    outputs/calibration/thresholds/       # Learned thresholds
    outputs/calibration/duplicates/       # Duplicate clusters
    outputs/calibration/splits/           # GPS-blocked splits
"""

from .embedding_extractor import EmbeddingExtractor, check_gpu_memory
from .duplicate_detector import DuplicateDetector
from .threshold_optimizer import ThresholdOptimizer
from .gps_blocked_splits import GPSBlockedSplitGenerator, load_gps_blocked_splits
from .run_calibration import CalibrationPipeline

__all__ = [
    'EmbeddingExtractor',
    'check_gpu_memory',
    'DuplicateDetector',
    'ThresholdOptimizer',
    'GPSBlockedSplitGenerator',
    'load_gps_blocked_splits',
    'CalibrationPipeline',
]
