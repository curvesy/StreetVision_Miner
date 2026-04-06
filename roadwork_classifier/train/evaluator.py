"""
Full evaluation with TTA, calibration, and per-slice metrics.

Evaluation matrix:
- Raw vs Calibrated probabilities
- No-TTA vs TTA inference
- Per-domain (real/synthetic) slice metrics
- Conformal prediction coverage
"""

import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .metrics import compute_slice_metrics, _softmax, compute_metrics
from .calibration import compute_ece, select_best_calibration

# NATIX validator hard threshold — never changed
NATIX_THRESHOLD = 0.50


class Evaluator:
    """Full evaluation pipeline with calibration and TTA.
    
    Runs comprehensive evaluation matrix:
    1. Raw logits collection
    2. Calibration fitting (if calibrator provided)
    3. TTA inference (if TTA provided)
    4. Metrics computation at optimal thresholds
    5. Per-slice (domain) analysis
    """
    
    def __init__(
        self,
        model,
        processor,
        config,
        calibrator=None,
        tta=None,
    ):
        """Initialize evaluator.
        
        Args:
            model: Model to evaluate
            processor: Image processor
            config: TrainConfig
            calibrator: Optional calibrator (DomainAwareCalibrator, etc.)
            tta: Optional TTA handler
        """
        self.model = model
        self.processor = processor
        self.config = config
        self.calibrator = calibrator
        self.tta = tta
    
    @torch.inference_mode()
    def collect_logits(
        self,
        dataset,
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Collect all logits, labels, and domains from a dataset.

        Args:
            dataset: HF dataset with pixel_values and labels
            batch_size: Batch size for inference

        Returns:
            (logits, labels, domains) tuple
        """
        self.model.eval()
        device = next(self.model.parameters()).device

        all_logits = []
        all_labels = []
        all_domains = []

        for i in range(0, len(dataset), batch_size):
            batch = dataset[i:i + batch_size]

            pixel_values = torch.stack([
                pv if isinstance(pv, torch.Tensor) else torch.as_tensor(np.asarray(pv))
                for pv in batch["pixel_values"]
            ]).to(device)

            outputs = self.model(pixel_values=pixel_values)
            logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits

            all_logits.append(logits.cpu().numpy())
            all_labels.extend(batch["label"])
            all_domains.extend(batch.get("domain_type", ["unknown"] * len(batch["label"])))

        return (
            np.concatenate(all_logits, axis=0),
            np.array(all_labels),
            all_domains,
        )
    
    @torch.inference_mode()
    def collect_logits_tta(
        self,
        dataset,
        batch_size: int = 8,  # Smaller for TTA memory (views multiply it)
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Collect logits with Test-Time Augmentation (batched).

        Args:
            dataset: HF dataset with pixel_values and labels
            batch_size: Batch size (smaller due to TTA memory)

        Returns:
            (logits, labels, domains) tuple
        """
        if self.tta is None:
            return self.collect_logits(dataset, batch_size)

        self.model.eval()

        all_logits = []
        all_labels = []
        all_domains = []

        for i in range(0, len(dataset), batch_size):
            batch = dataset[i:i + batch_size]

            pixel_values = torch.stack([
                pv if isinstance(pv, torch.Tensor) else torch.as_tensor(np.asarray(pv))
                for pv in batch["pixel_values"]
            ]).to(next(self.model.parameters()).device)

            # TTA predict accepts [B, C, H, W] and returns aggregated [B, num_classes]
            agg_logits, _ = self.tta.predict(self.model, pixel_values)
            all_logits.append(agg_logits.cpu().numpy())

            all_labels.extend(batch["label"])
            all_domains.extend(batch.get("domain_type", ["unknown"] * len(batch["label"])))

        return (
            np.concatenate(all_logits, axis=0),
            np.array(all_labels),
            all_domains,
        )
    
    def _eval_at(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        domains: List[str],
        name: str,
    ) -> Dict[str, Any]:
        """Evaluate at given probabilities.
        
        Args:
            probs: Positive class probabilities
            labels: Ground truth labels
            domains: Domain for each sample
            name: Evaluation name for logging
            
        Returns:
            Metrics dictionary
        """
        # Find best threshold on MCC (consistent with metric_for_best_model="eval_mcc")
        best_t, best_mcc_val = 0.5, -1.0
        for t in np.arange(0.05, 0.95, 0.01):
            preds = (probs > t).astype(int)
            mcc_val = matthews_corrcoef(labels, preds)
            if mcc_val > best_mcc_val:
                best_mcc_val = mcc_val
                best_t = t

        # Compute metrics at best threshold
        preds = (probs > best_t).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            labels, preds, average="binary", zero_division=0
        )

        metrics = {
            "name": name,
            "threshold": float(best_t),
            "accuracy": float(accuracy_score(labels, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
            "mcc": float(matthews_corrcoef(labels, preds)),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1),
            "auroc": float(roc_auc_score(labels, probs)),
            "ece": compute_ece(probs, labels),
            "brier": float(brier_score_loss(labels, probs)),
            "n_samples": len(labels),
        }

        # NATIX-fixed metrics at threshold=0.50 (the actual scoring threshold)
        natix_preds = (probs > NATIX_THRESHOLD).astype(int)
        natix_acc = float(accuracy_score(labels, natix_preds))
        natix_mcc = float(matthews_corrcoef(labels, natix_preds))
        natix_f1 = float(f1_score(labels, natix_preds, zero_division=0))
        natix_reward = max(0.0, 0.5 * natix_mcc + 0.5 * natix_acc) ** 3
        metrics["natix_accuracy"] = natix_acc
        metrics["natix_mcc"] = natix_mcc
        metrics["natix_f1"] = natix_f1
        metrics["natix_reward_approx"] = float(natix_reward)

        # Per-slice metrics
        metrics["slices"] = compute_slice_metrics(probs, labels, domains, best_t)

        return metrics
    
    def run_eval_matrix(
        self,
        dataset,
        output_dir: str,
        fit_calibrator: bool = True,
    ) -> Dict[str, Any]:
        """Run full evaluation matrix.
        
        Evaluates:
        - Raw, no TTA
        - Raw, with TTA (if available)
        - Calibrated, no TTA (if calibrator available)
        - Calibrated, with TTA (if both available)
        
        Args:
            dataset: Validation dataset
            output_dir: Directory to save results
            fit_calibrator: Whether to fit calibrator on this dataset
            
        Returns:
            Evaluation results dictionary
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = {}
        
        # Collect raw logits (no TTA)
        print("Collecting raw logits...")
        logits, labels, domains = self.collect_logits(dataset)
        probs = _softmax(logits)[:, 1]
        
        # Raw, no TTA
        results["raw_no_tta"] = self._eval_at(probs, labels, domains, "raw_no_tta")
        
        # Raw, with TTA
        if self.tta is not None:
            print("Collecting TTA logits...")
            logits_tta, _, _ = self.collect_logits_tta(dataset)
            probs_tta = _softmax(logits_tta)[:, 1]
            results["raw_tta"] = self._eval_at(probs_tta, labels, domains, "raw_tta")
        
        # Calibration
        if self.calibrator is not None and fit_calibrator:
            print("Fitting calibrator...")
            
            # Fit on current data
            if hasattr(self.calibrator, 'fit'):
                try:
                    # EnhancedCalibrator.fit(probs, labels, logits=) — no domains
                    # DomainAwareCalibrator.fit(probs, labels, domains, logits=) — needs domains
                    from .calibration.enhanced_calibrator import EnhancedCalibrator as _EC
                    if isinstance(self.calibrator, _EC):
                        self.calibrator.fit(probs, labels, logits=logits)
                    else:
                        self.calibrator.fit(probs, labels, domains, logits=logits)
                    
                    # Calibrated, no TTA
                    if isinstance(self.calibrator, _EC):
                        cal_probs = self.calibrator.predict_proba(probs, logits=logits)[:, 1]
                    else:
                        cal_probs = self.calibrator.predict_proba(probs, domains, logits=logits)[:, 1]
                    results["cal_no_tta"] = self._eval_at(
                        cal_probs, labels, domains, "cal_no_tta"
                    )

                    # Calibration comparison
                    policy, cal_metrics = select_best_calibration(probs, cal_probs, labels)
                    results["calibration_policy"] = policy
                    results["calibration_comparison"] = cal_metrics

                    # Calibrated, with TTA
                    if self.tta is not None:
                        if isinstance(self.calibrator, _EC):
                            cal_probs_tta = self.calibrator.predict_proba(probs_tta, logits=logits_tta)[:, 1]
                        else:
                            cal_probs_tta = self.calibrator.predict_proba(
                                probs_tta, domains, logits=logits_tta
                            )[:, 1]
                        results["cal_tta"] = self._eval_at(
                            cal_probs_tta, labels, domains, "cal_tta"
                        )
                    
                except Exception as e:
                    print(f"Calibration failed: {e}")
                    results["calibration_error"] = str(e)
        
        # Save results
        results_path = output_dir / "eval_matrix.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        
        print(f"Evaluation results saved to {results_path}")
        return results
    
    def evaluate_split(
        self,
        dataset,
        split_name: str,
        output_dir: str,
    ) -> Dict[str, Any]:
        """Evaluate a single split and save metrics.
        
        Args:
            dataset: Dataset to evaluate
            split_name: Name of split (e.g., 'val_model', 'test')
            output_dir: Directory to save results
            
        Returns:
            Metrics dictionary
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Collect logits
        logits, labels, domains = self.collect_logits(dataset)
        
        # Compute metrics
        eval_pred = (logits, labels)
        metrics = compute_metrics(eval_pred, threshold_sweep=True)
        
        # Add split name
        metrics["split"] = split_name
        
        # Per-slice metrics
        probs = _softmax(logits)[:, 1]
        best_t = metrics["best_threshold"]
        metrics["slices"] = compute_slice_metrics(probs, labels, domains, best_t)
        
        # Save
        output_path = output_dir / f"{split_name}_metrics.json"
        with open(output_path, "w") as f:
            json.dump(metrics, f, indent=2)
        
        return metrics
