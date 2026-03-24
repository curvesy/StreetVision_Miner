"""
Metrics computation with threshold sweep and per-slice analysis.

2026 best practices:
- Threshold sweep on balanced_accuracy (not accuracy) for imbalanced data
- MCC as primary metric (robust to class imbalance)
- Per-slice metrics for domain analysis (real vs synthetic)
- AUROC for ranking quality
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
)


def _softmax(logits):
    """Numerically stable softmax."""
    exp_shifted = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return exp_shifted / exp_shifted.sum(axis=-1, keepdims=True)


def compute_metrics(eval_pred, threshold_sweep=True):
    """Compute metrics for HF Trainer.
    
    Performs threshold sweep on balanced_accuracy to find optimal threshold,
    then computes all metrics at that threshold.
    
    Args:
        eval_pred: (logits, labels) tuple from Trainer
        threshold_sweep: If True, sweep thresholds 0.05-0.95 on balanced_accuracy
        
    Returns:
        Dict of metrics for HF Trainer logging
    """
    logits, labels = eval_pred
    
    # Convert logits to probabilities
    if logits.ndim == 1:
        # Already probabilities or single logit per sample
        probs = logits
    else:
        probs = _softmax(logits)[:, 1]
    
    labels = labels.flatten()
    
    # Threshold sweep on balanced_accuracy (best practice for imbalanced data)
    if threshold_sweep:
        best_threshold, best_bal_acc = 0.5, 0.0
        for t in np.arange(0.05, 0.95, 0.01):
            preds = (probs > t).astype(int)
            bal_acc = balanced_accuracy_score(labels, preds)
            if bal_acc > best_bal_acc:
                best_bal_acc = bal_acc
                best_threshold = t
    else:
        best_threshold = 0.5
        best_bal_acc = balanced_accuracy_score(labels, (probs > 0.5).astype(int))
    
    # Compute metrics at best threshold
    preds = (probs > best_threshold).astype(int)
    
    # Primary metrics
    acc = accuracy_score(labels, preds)
    bal_acc = best_bal_acc
    mcc = matthews_corrcoef(labels, preds)
    
    # Precision/recall/F1
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    
    # AUROC (ranking quality, threshold-independent)
    try:
        auroc = roc_auc_score(labels, probs)
    except ValueError:
        auroc = 0.0
    
    # Confusion matrix components
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    
    # NATIX validator metrics at fixed 0.50 threshold (actual scoring threshold)
    natix_preds = (probs > 0.50).astype(int)
    natix_acc = float(accuracy_score(labels, natix_preds))
    natix_mcc = float(matthews_corrcoef(labels, natix_preds))
    natix_reward = float(max(0.0, 0.5 * natix_mcc + 0.5 * natix_acc) ** 3)

    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "mcc": float(mcc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "auroc": float(auroc),
        "best_threshold": float(best_threshold),
        # NATIX validator (fixed threshold = 0.50)
        "natix_accuracy": natix_acc,
        "natix_mcc": natix_mcc,
        "natix_reward_approx": natix_reward,
        # Confusion matrix for debugging
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def compute_threshold_sweep(probs, labels, metric_fn=balanced_accuracy_score):
    """Sweep thresholds and return full sweep results.
    
    Args:
        probs: Predicted probabilities
        labels: Ground truth labels
        metric_fn: Metric to optimize (default: balanced_accuracy_score)
        
    Returns:
        Dict with thresholds, metric values, and optimal point
    """
    probs = np.array(probs).flatten()
    labels = np.array(labels).flatten()
    
    thresholds = np.arange(0.05, 0.95, 0.01)
    values = []
    
    for t in thresholds:
        preds = (probs > t).astype(int)
        values.append(metric_fn(labels, preds))
    
    best_idx = np.argmax(values)
    
    return {
        "thresholds": thresholds.tolist(),
        "values": values,
        "best_threshold": float(thresholds[best_idx]),
        "best_value": float(values[best_idx]),
    }


def compute_slice_metrics(probs, labels, sources, threshold):
    """Compute per-source (domain) metrics breakdown.
    
    Args:
        probs: Predicted probabilities
        labels: Ground truth labels
        sources: List of source strings (e.g., 'real', 'synthetic', 'unknown')
        threshold: Classification threshold
        
    Returns:
        Dict of per-source metrics
    """
    probs = np.array(probs).flatten()
    labels = np.array(labels).flatten()
    sources = np.array(sources)
    
    results = {}
    unique_sources = set(sources)
    
    for src in unique_sources:
        mask = sources == src
        src_probs = probs[mask]
        src_labels = labels[mask]
        src_preds = (src_probs > threshold).astype(int)
        
        if len(src_labels) == 0:
            continue
            
        # Compute metrics for this slice
        acc = accuracy_score(src_labels, src_preds)
        bal_acc = balanced_accuracy_score(src_labels, src_preds)
        mcc = matthews_corrcoef(src_labels, src_preds)
        
        # AUROC if we have both classes
        try:
            auroc = roc_auc_score(src_labels, src_probs)
        except ValueError:
            auroc = 0.0
        
        results[src] = {
            "n": int(mask.sum()),
            "accuracy": float(acc),
            "balanced_accuracy": float(bal_acc),
            "mcc": float(mcc),
            "auroc": float(auroc),
            "pos_rate": float(src_labels.mean()),
        }
    
    return results


def compute_conformal_metrics(probs, labels, confidence_level=0.95):
    """Compute conformal prediction coverage metrics.
    
    For binary classification, this measures whether the true label
    is contained in the prediction set at the desired confidence level.
    
    Args:
        probs: Predicted probabilities
        labels: Ground truth labels
        confidence_level: Target coverage (e.g., 0.95)
        
    Returns:
        Dict with coverage metrics
    """
    probs = np.array(probs).flatten()
    labels = np.array(labels).flatten()
    
    # Find threshold that achieves target coverage
    # For binary: include class 1 if prob > 1 - confidence, else include class 0
    # This gives us prediction sets of size 1 or 2
    
    # APS-style: cumulative probability until confidence reached
    n = len(labels)
    coverage_count = 0
    set_sizes = []
    
    for prob, label in zip(probs, labels):
        # Binary APS: if label=1, need prob > threshold; if label=0, need 1-prob > threshold
        if label == 1:
            in_set = prob >= (1 - confidence_level)
        else:
            in_set = (1 - prob) >= (1 - confidence_level)
        
        coverage_count += in_set
        set_sizes.append(1 if in_set else 2)  # Size 2 means we need both classes
    
    coverage = coverage_count / n
    avg_set_size = np.mean(set_sizes)
    
    return {
        "target_coverage": confidence_level,
        "actual_coverage": float(coverage),
        "coverage_valid": coverage >= confidence_level - 0.05,  # Allow 5% tolerance
        "avg_prediction_set_size": float(avg_set_size),
    }
