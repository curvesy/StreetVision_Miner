"""Enhanced Calibrator — Venn-ABERS + Beta + Platt + ATS-CP Ensemble

2026 SOTA calibration combining 4 methods:
- Venn-ABERS: Best log-loss (-14.17%), finite-sample validity
- Beta Calibration: Better than Platt for well-separated classes
- Platt Scaling: Classic sigmoid calibration
- ATS-CP: Adaptive temperature scaling with conformal prediction

Weights learned offline via grid search on validation set.
"""

import numpy as np
from typing import Optional, Tuple
from sklearn.linear_model import LogisticRegression
from loguru import logger

from .ats_cp import ATSCP
from .platt_scaling import PlattScaling


class EnhancedCalibrator:
    """
    Enhanced calibration ensemble with Venn-ABERS + Beta + Platt + ATS-CP.
    
    Based on arxiv 2601.19944: Venn-ABERS decreases log-loss by -14.17%
    compared to other methods, with fewer instances of extreme degradation.
    """
    
    def __init__(
        self,
        use_venn_abers: bool = True,
        use_beta: bool = True,
        use_platt: bool = True,
        use_atscp: bool = True,
        confidence_level: float = 0.95,
    ):
        """Initialize enhanced calibrator.
        
        Args:
            use_venn_abers: Include Venn-ABERS calibration
            use_beta: Include Beta calibration
            use_platt: Include Platt scaling
            use_atscp: Include ATS-CP calibration
            confidence_level: Confidence level for conformal prediction
        """
        self.use_venn_abers = use_venn_abers
        self.use_beta = use_beta
        self.use_platt = use_platt
        self.use_atscp = use_atscp
        
        # Initialize calibrators
        self.atscp = ATSCP(confidence_level=confidence_level) if use_atscp else None
        self.platt = PlattScaling() if use_platt else None
        
        # Venn-ABERS (ip200/venn-abers v1.5.0)
        self.venn_abers = None
        if use_venn_abers:
            try:
                from venn_abers import VennAbersCalibrator
                self.venn_abers = VennAbersCalibrator(
                    estimator=LogisticRegression(),
                    inductive=True,
                    cal_size=0.2,
                    random_state=42
                )
            except ImportError:
                logger.warning("venn-abers not installed, skipping Venn-ABERS")
                self.use_venn_abers = False
        
        # Beta calibration
        self.beta_cal = None
        if use_beta:
            try:
                from betacal import BetaCalibration
                self.beta_cal = BetaCalibration()
            except ImportError:
                logger.warning("betacal not installed, skipping Beta calibration")
                self.use_beta = False
        
        # Learned weights (initialized to equal, updated via grid search)
        self.weights = self._init_weights()
        self.calibrated = False
        
        # Store calibration data for Venn-ABERS uncertainty
        self.calibration_probs = None
        self.calibration_labels = None
    
    def _init_weights(self) -> dict:
        """Initialize equal weights for all enabled methods."""
        methods = []
        if self.use_venn_abers:
            methods.append('venn_abers')
        if self.use_beta:
            methods.append('beta')
        if self.use_platt:
            methods.append('platt')
        if self.use_atscp:
            methods.append('atscp')
        
        n = len(methods)
        return {m: 1.0 / n for m in methods} if n > 0 else {}
    
    def fit(self, val_probs: np.ndarray, val_labels: np.ndarray) -> 'EnhancedCalibrator':
        """Fit all calibrators on validation data.
        
        Args:
            val_probs: Raw probabilities from ensemble [n_samples]
            val_labels: Ground truth labels (0 or 1) [n_samples]
            
        Returns:
            Self for method chaining
        """
        val_probs = np.asarray(val_probs).reshape(-1)
        val_labels = np.asarray(val_labels).reshape(-1)
        
        # Store for Venn-ABERS uncertainty estimation
        self.calibration_probs = val_probs.copy()
        self.calibration_labels = val_labels.copy()
        
        # Convert to logits for ATS-CP and Platt
        # Avoid log(0) by clipping
        clipped_probs = np.clip(val_probs, 1e-10, 1 - 1e-10)
        logits = np.log(clipped_probs / (1 - clipped_probs))
        logits_2d = np.column_stack([logits, -logits])  # [n_samples, 2]
        
        # Fit ATS-CP
        if self.use_atscp and self.atscp:
            self.atscp.fit(logits_2d, val_labels)
            logger.info("Fitted ATS-CP calibrator")
        
        # Fit Platt
        if self.use_platt and self.platt:
            self.platt.fit(logits_2d, val_labels)
            logger.info("Fitted Platt calibrator")
        
        # Fit Venn-ABERS (uses 1D features: the raw probabilities)
        if self.use_venn_abers and self.venn_abers:
            X = val_probs.reshape(-1, 1)
            self.venn_abers.fit(X, val_labels)
            logger.info("Fitted Venn-ABERS calibrator")
        
        # Fit Beta calibration
        if self.use_beta and self.beta_cal:
            self.beta_cal.fit(val_probs, val_labels)
            logger.info("Fitted Beta calibrator")
        
        # Optimize ensemble weights via grid search
        self._optimize_weights(val_probs, val_labels)
        
        self.calibrated = True
        logger.info(f"Enhanced calibrator fitted with weights: {self.weights}")
        
        return self
    
    def _optimize_weights(self, val_probs: np.ndarray, val_labels: np.ndarray):
        """Optimize ensemble weights via grid search."""
        from sklearn.metrics import brier_score_loss, log_loss
        
        # Get predictions from each calibrator
        predictions = {}
        
        if self.use_atscp and self.atscp:
            logits = np.log(np.clip(val_probs, 1e-10, 1 - 1e-10) / (1 - np.clip(val_probs, 1e-10, 1 - 1e-10)))
            logits_2d = np.column_stack([logits, -logits])
            predictions['atscp'] = self.atscp.predict_proba(logits_2d)[:, 1]
        
        if self.use_platt and self.platt:
            logits = np.log(np.clip(val_probs, 1e-10, 1 - 1e-10) / (1 - np.clip(val_probs, 1e-10, 1 - 1e-10)))
            logits_2d = np.column_stack([logits, -logits])
            predictions['platt'] = self.platt.predict_proba(logits_2d)[:, 1]
        
        if self.use_venn_abers and self.venn_abers:
            X = val_probs.reshape(-1, 1)
            predictions['venn_abers'] = self.venn_abers.predict_proba(X)[:, 1]
        
        if self.use_beta and self.beta_cal:
            predictions['beta'] = self.beta_cal.predict(val_probs)
        
        if len(predictions) == 0:
            return
        
        # Grid search for weights (simplex search)
        best_weights = None
        best_score = float('inf')
        
        method_names = list(predictions.keys())
        n_methods = len(method_names)
        
        # Try random weight combinations
        np.random.seed(42)
        for _ in range(1000):
            # Random weights that sum to 1
            weights = np.random.dirichlet(np.ones(n_methods))
            
            # Weighted ensemble
            ensemble = sum(
                weights[i] * predictions[name]
                for i, name in enumerate(method_names)
            )
            
            # Score (negative log-loss, lower is better)
            try:
                score = log_loss(val_labels, np.clip(ensemble, 1e-10, 1 - 1e-10))
                if score < best_score:
                    best_score = score
                    best_weights = weights
            except:
                continue
        
        if best_weights is not None:
            self.weights = {
                name: best_weights[i]
                for i, name in enumerate(method_names)
            }
    
    def calibrate(self, prob: float) -> float:
        """Calibrate a single probability.
        
        Args:
            prob: Raw probability [0, 1]
            
        Returns:
            Calibrated probability [0, 1]
        """
        if not self.calibrated:
            logger.warning("Calibrator not fitted, returning raw probability")
            return prob
        
        probs = []
        weights = []
        
        # ATS-CP
        if self.use_atscp and self.atscp:
            logit = np.log(max(prob, 1e-10) / max(1 - prob, 1e-10))
            logits_2d = np.array([[logit, -logit]])
            p = self.atscp.predict_proba(logits_2d)[0, 1]
            probs.append(p)
            weights.append(self.weights.get('atscp', 0))
        
        # Platt
        if self.use_platt and self.platt:
            logit = np.log(max(prob, 1e-10) / max(1 - prob, 1e-10))
            logits_2d = np.array([[logit, -logit]])
            p = self.platt.predict_proba(logits_2d)[0, 1]
            probs.append(p)
            weights.append(self.weights.get('platt', 0))
        
        # Venn-ABERS
        if self.use_venn_abers and self.venn_abers:
            X = np.array([[prob]])
            p = self.venn_abers.predict_proba(X)[0, 1]
            probs.append(p)
            weights.append(self.weights.get('venn_abers', 0))
        
        # Beta
        if self.use_beta and self.beta_cal:
            p = self.beta_cal.predict(np.array([prob]))[0]
            probs.append(p)
            weights.append(self.weights.get('beta', 0))
        
        # Weighted average
        if len(probs) == 0:
            return prob
        
        total_weight = sum(weights)
        if total_weight == 0:
            return prob
        
        calibrated = sum(p * w for p, w in zip(probs, weights)) / total_weight
        return float(np.clip(calibrated, 0.0, 1.0))
    
    def get_uncertainty(self, prob: float) -> Tuple[float, float]:
        """Get Venn-ABERS prediction interval (p0, p1).
        
        Args:
            prob: Raw probability
            
        Returns:
            (p0, p1) interval bounds
        """
        if not self.use_venn_abers or self.venn_abers is None:
            return (prob, prob)
        
        X = np.array([[prob]])
        proba = self.venn_abers.predict_proba(X)
        
        # p0 and p1 are the lower and upper bounds
        p0 = proba[0, 0] if proba.shape[1] > 0 else prob
        p1 = proba[0, 1] if proba.shape[1] > 1 else prob
        
        return (float(p0), float(p1))
    
    def should_trigger_tta(self, prob: float, threshold: float = 0.15) -> bool:
        """Check if TTA should be triggered based on uncertainty.
        
        Args:
            prob: Raw probability
            threshold: Uncertainty threshold (width of Venn-ABERS interval)
            
        Returns:
            True if TTA should be triggered
        """
        p0, p1 = self.get_uncertainty(prob)
        uncertainty = p1 - p0
        return uncertainty > threshold


# Singleton for global access
_global_calibrator = None


def get_calibrator() -> EnhancedCalibrator:
    """Get or create global calibrator instance."""
    global _global_calibrator
    if _global_calibrator is None:
        _global_calibrator = EnhancedCalibrator()
    return _global_calibrator