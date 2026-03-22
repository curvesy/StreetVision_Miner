"""
Domain-aware ensemble calibration.

Combines Venn-ABERS + Beta + Platt + ATS-CP with per-domain (real/synthetic) routing.
Based on arxiv 2601.19944: Venn-ABERS achieves best log-loss improvement (-14.17%).
"""

from .platt_scaling import PlattScaling
from .ats_cp import ATSCP
from .enhanced_calibrator import EnhancedCalibrator
from .domain_aware_calibrator import DomainAwareCalibrator

__all__ = [
    "PlattScaling",
    "ATSCP", 
    "EnhancedCalibrator",
    "DomainAwareCalibrator",
    "compute_ece",
    "select_best_calibration",
]


def compute_ece(probs, labels, n_bins=15):
    """Expected Calibration Error with equal-mass binning.
    
    Args:
        probs: Predicted probabilities (positive class)
        labels: Ground truth labels (0/1)
        n_bins: Number of bins for calibration measurement
        
    Returns:
        ECE value (lower is better)
    """
    import numpy as np
    
    probs = np.array(probs).flatten()
    labels = np.array(labels).flatten()
    
    # Equal-mass binning (adaptive) - more stable for imbalanced data
    sorted_indices = np.argsort(probs)
    probs_sorted = probs[sorted_indices]
    labels_sorted = labels[sorted_indices]
    
    bin_size = len(probs) // n_bins
    ece = 0.0
    
    for i in range(n_bins):
        start = i * bin_size
        end = start + bin_size if i < n_bins - 1 else len(probs)
        
        bin_probs = probs_sorted[start:end]
        bin_labels = labels_sorted[start:end]
        
        if len(bin_labels) == 0:
            continue
            
        avg_confidence = bin_probs.mean()
        avg_accuracy = bin_labels.mean()
        weight = len(bin_labels) / len(probs)
        
        ece += weight * abs(avg_confidence - avg_accuracy)
    
    return float(ece)


def select_best_calibration(val_probs_raw, val_probs_cal, val_labels):
    """Compare raw vs calibrated using ECE + Brier score.
    
    Returns "calibrated" if both metrics improve, "raw" otherwise.
    This prevents using calibration that accidentally degrades performance.
    
    Args:
        val_probs_raw: Raw probabilities from model
        val_probs_cal: Calibrated probabilities
        val_labels: Ground truth labels
        
    Returns:
        (policy, metrics_dict) where policy is "calibrated" or "raw"
    """
    import numpy as np
    from sklearn.metrics import brier_score_loss
    from loguru import logger
    
    val_labels = np.array(val_labels)
    val_probs_raw = np.array(val_probs_raw).flatten()
    val_probs_cal = np.array(val_probs_cal).flatten()
    
    brier_raw = brier_score_loss(val_labels, val_probs_raw)
    brier_cal = brier_score_loss(val_labels, val_probs_cal)
    ece_raw = compute_ece(val_probs_raw, val_labels)
    ece_cal = compute_ece(val_probs_cal, val_labels)
    
    # Calibrated is better if BOTH Brier and ECE improve
    if brier_cal < brier_raw and ece_cal < ece_raw:
        logger.info(
            f"Calibration improved: Brier {brier_raw:.4f}→{brier_cal:.4f}, "
            f"ECE {ece_raw:.4f}→{ece_cal:.4f}"
        )
        return "calibrated", {
            "brier": float(brier_cal),
            "ece": float(ece_cal),
            "brier_raw": float(brier_raw),
            "ece_raw": float(ece_raw),
        }
    else:
        logger.warning(
            f"Calibration degraded: Brier {brier_raw:.4f}→{brier_cal:.4f}, "
            f"ECE {ece_raw:.4f}→{ece_cal:.4f}. Using raw probabilities."
        )
        return "raw", {
            "brier": float(brier_raw),
            "ece": float(ece_raw),
            "brier_raw": float(brier_raw),
            "ece_raw": float(ece_raw),
        }
