"""
Error mining and sample export.

Identifies and exports:
- False positives (high-confidence wrong predictions)
- False negatives (missed detections)
- Uncertain predictions (near threshold)
- High-loss samples (for retraining)

2026 features:
- Confidence-based ranking
- Metadata preservation (source, domain)
- Export to JSON/CSV for further analysis
"""

import json
import csv
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass

import numpy as np


@dataclass
class ErrorSample:
    """Single error sample with metadata."""
    idx: int
    prob: float
    label: int
    pred: int
    loss: Optional[float] = None
    source: str = "unknown"
    domain: str = "unknown"
    image_path: Optional[str] = None


class ErrorMiner:
    """Mine and export error samples for analysis.
    
    Example:
        >>> miner = ErrorMiner(probs, labels, threshold=0.5)
        >>> fps = miner.get_false_positives(top_n=50)
        >>> fns = miner.get_false_negatives(top_n=50)
        >>> uncertain = miner.get_uncertain_samples(margin=0.1)
        >>> miner.export_json(output_dir, fps, fns, uncertain)
    """
    
    def __init__(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        threshold: float = 0.5,
        dataset=None,
    ):
        """Initialize error miner.
        
        Args:
            probs: Predicted probabilities (positive class)
            labels: Ground truth labels
            threshold: Classification threshold
            dataset: Optional dataset for metadata extraction
        """
        self.probs = np.asarray(probs).flatten()
        self.labels = np.asarray(labels).flatten()
        self.threshold = threshold
        self.dataset = dataset
        
        # Compute predictions
        self.preds = (self.probs > threshold).astype(int)
        
        # Compute binary cross-entropy loss per sample
        # Loss = -[y*log(p) + (1-y)*log(1-p)]
        eps = 1e-10
        p = np.clip(self.probs, eps, 1 - eps)
        self.losses = -(
            self.labels * np.log(p) +
            (1 - self.labels) * np.log(1 - p)
        )
    
    def get_false_positives(self, top_n: int = 50) -> List[ErrorSample]:
        """Get false positives (predicted 1, actual 0).
        
        Sorted by confidence (highest first) - these are the
        most confident wrong predictions.
        
        Args:
            top_n: Number of samples to return
            
        Returns:
            List of ErrorSample objects
        """
        fp_mask = (self.preds == 1) & (self.labels == 0)
        fp_indices = np.where(fp_mask)[0]
        
        # Sort by probability (descending)
        fp_probs = self.probs[fp_indices]
        sorted_idx = np.argsort(-fp_probs)
        
        return self._create_samples(fp_indices[sorted_idx[:top_n]])
    
    def get_false_negatives(self, top_n: int = 50) -> List[ErrorSample]:
        """Get false negatives (predicted 0, actual 1).
        
        Sorted by confidence (lowest first) - these are the
        missed detections that the model was most confident about.
        
        Args:
            top_n: Number of samples to return
            
        Returns:
            List of ErrorSample objects
        """
        fn_mask = (self.preds == 0) & (self.labels == 1)
        fn_indices = np.where(fn_mask)[0]
        
        # Sort by probability (ascending)
        fn_probs = self.probs[fn_indices]
        sorted_idx = np.argsort(fn_probs)
        
        return self._create_samples(fn_indices[sorted_idx[:top_n]])
    
    def get_uncertain_samples(
        self,
        margin: float = 0.1,
        top_n: int = 50,
    ) -> List[ErrorSample]:
        """Get uncertain predictions (within margin of threshold).
        
        Args:
            margin: Distance from threshold to be considered uncertain
            top_n: Number of samples to return
            
        Returns:
            List of ErrorSample objects
        """
        dist_from_thresh = np.abs(self.probs - self.threshold)
        uncertain_mask = dist_from_thresh < margin
        uncertain_indices = np.where(uncertain_mask)[0]
        
        # Sort by distance from threshold (closest first)
        uncertain_dists = dist_from_thresh[uncertain_indices]
        sorted_idx = np.argsort(uncertain_dists)
        
        return self._create_samples(uncertain_indices[sorted_idx[:top_n]])
    
    def get_high_loss_samples(self, top_n: int = 50) -> List[ErrorSample]:
        """Get highest loss samples (for retraining).
        
        Args:
            top_n: Number of samples to return
            
        Returns:
            List of ErrorSample objects
        """
        sorted_idx = np.argsort(-self.losses)
        return self._create_samples(sorted_idx[:top_n])
    
    def get_calibration_errors(self, top_n: int = 50) -> List[ErrorSample]:
        """Get samples where model is overconfident but wrong.
        
        These are samples with high predicted probability but wrong label.
        Useful for identifying calibration issues.
        
        Args:
            top_n: Number of samples to return
            
        Returns:
            List of ErrorSample objects
        """
        # Wrong predictions
        wrong_mask = self.preds != self.labels
        wrong_indices = np.where(wrong_mask)[0]
        
        # Sort by confidence (highest first)
        wrong_probs = self.probs[wrong_indices]
        # For negatives, use 1-prob as confidence
        wrong_confs = np.where(
            self.labels[wrong_indices] == 0,
            wrong_probs,
            1 - wrong_probs
        )
        sorted_idx = np.argsort(-wrong_confs)
        
        return self._create_samples(wrong_indices[sorted_idx[:top_n]])
    
    def _create_samples(self, indices: np.ndarray) -> List[ErrorSample]:
        """Create ErrorSample objects from indices."""
        samples = []
        for idx in indices:
            idx = int(idx)
            
            sample = ErrorSample(
                idx=idx,
                prob=float(self.probs[idx]),
                label=int(self.labels[idx]),
                pred=int(self.preds[idx]),
                loss=float(self.losses[idx]),
            )
            
            # Extract metadata from dataset if available
            if self.dataset is not None:
                try:
                    ds_sample = self.dataset[idx]
                    sample.source = ds_sample.get("source", "unknown")
                    sample.domain = ds_sample.get("domain_type", "unknown")
                except Exception:
                    pass
            
            samples.append(sample)
        
        return samples
    
    def export_json(
        self,
        output_dir: Union[str, Path],
        fps: Optional[List[ErrorSample]] = None,
        fns: Optional[List[ErrorSample]] = None,
        uncertain: Optional[List[ErrorSample]] = None,
        high_loss: Optional[List[ErrorSample]] = None,
    ) -> Dict[str, Path]:
        """Export error samples to JSON files.
        
        Args:
            output_dir: Directory to save files
            fps: False positives to export
            fns: False negatives to export
            uncertain: Uncertain samples to export
            high_loss: High loss samples to export
            
        Returns:
            Dictionary mapping category to file path
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        paths = {}
        
        def save_samples(samples, name):
            if not samples:
                return
            
            data = {
                "category": name,
                "threshold": self.threshold,
                "count": len(samples),
                "samples": [
                    {
                        "idx": s.idx,
                        "prob": s.prob,
                        "label": s.label,
                        "pred": s.pred,
                        "loss": s.loss,
                        "source": s.source,
                        "domain": s.domain,
                    }
                    for s in samples
                ],
            }
            
            path = output_dir / f"{name}.json"
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            
            paths[name] = path
        
        if fps is not None:
            save_samples(fps, "false_positives")
        if fns is not None:
            save_samples(fns, "false_negatives")
        if uncertain is not None:
            save_samples(uncertain, "uncertain_samples")
        if high_loss is not None:
            save_samples(high_loss, "high_loss_samples")
        
        return paths
    
    def export_csv(
        self,
        output_path: Union[str, Path],
        samples: List[ErrorSample],
    ) -> Path:
        """Export samples to CSV for Excel/analysis.
        
        Args:
            output_path: Path to CSV file
            samples: Samples to export
            
        Returns:
            Path to CSV file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "idx", "prob", "label", "pred", "correct",
                "loss", "source", "domain"
            ])
            
            for s in samples:
                writer.writerow([
                    s.idx,
                    f"{s.prob:.4f}",
                    s.label,
                    s.pred,
                    "✓" if s.label == s.pred else "✗",
                    f"{s.loss:.4f}",
                    s.source,
                    s.domain,
                ])
        
        return output_path


def export_errors(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    output_dir: Union[str, Path],
    dataset=None,
    top_n: int = 50,
) -> Dict[str, int]:
    """Convenience function to export all error types.
    
    Args:
        probs: Predicted probabilities
        labels: Ground truth labels
        threshold: Classification threshold
        output_dir: Directory to save files
        dataset: Optional dataset for metadata
        top_n: Number of samples per category
        
    Returns:
        Dictionary with counts of each error type
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    miner = ErrorMiner(probs, labels, threshold, dataset)
    
    # Mine all error types
    fps = miner.get_false_positives(top_n)
    fns = miner.get_false_negatives(top_n)
    uncertain = miner.get_uncertain_samples(top_n=top_n)
    high_loss = miner.get_high_loss_samples(top_n)
    
    # Export
    miner.export_json(
        output_dir,
        fps=fps,
        fns=fns,
        uncertain=uncertain,
        high_loss=high_loss,
    )
    
    return {
        "num_fp": len(np.where((miner.preds == 1) & (miner.labels == 0))[0]),
        "num_fn": len(np.where((miner.preds == 0) & (miner.labels == 1))[0]),
        "num_uncertain": len(np.where(np.abs(miner.probs - threshold) < 0.1)[0]),
        "num_high_loss": len(high_loss),
        "exported_fp": len(fps),
        "exported_fn": len(fns),
    }
