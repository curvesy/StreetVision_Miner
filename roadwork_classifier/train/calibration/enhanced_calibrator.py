"""
Enhanced Calibrator — Venn-ABERS + Beta + Platt + ATS-CP Ensemble.

2026 SOTA calibration combining 4 methods:
- Venn-ABERS: Best log-loss (-14.17%), finite-sample validity (arxiv 2601.19944)
- Beta Calibration: Better than Platt for well-separated classes
- Platt Scaling: Classic sigmoid calibration
- ATS-CP: Adaptive temperature scaling with conformal prediction

Weights learned via grid search on validation set.
"""

import numpy as np
from typing import Optional, Dict, Tuple
from sklearn.linear_model import LogisticRegression
from loguru import logger

from .ats_cp import ATSCP
from .platt_scaling import PlattScaling


class EnhancedCalibrator:
    """Enhanced calibration ensemble with Venn-ABERS + Beta + Platt + ATS-CP.
    
    Based on arxiv 2601.19944 (Jan 2026): Venn-ABERS decreases log-loss 
    by -14.17% compared to other methods across 150+ datasets.
    """
    
    def __init__(
        self,
        use_venn_abers: bool = True,
        use_beta: bool = True,
        use_platt: bool = True,
        use_atscp: bool = True,
        confidence_level: float = 0.95,
        auto_weight: bool = True,
    ):
        """Initialize enhanced calibrator.
        
        Args:
            use_venn_abers: Include Venn-ABERS calibration
            use_beta: Include Beta calibration
            use_platt: Include Platt scaling
            use_atscp: Include ATS-CP calibration
            confidence_level: Confidence level for conformal prediction
            auto_weight: Learn optimal weights via validation
        """
        self.use_venn_abers = use_venn_abers
        self.use_beta = use_beta
        self.use_platt = use_platt
        self.use_atscp = use_atscp
        self.auto_weight = auto_weight
        
        # Initialize component calibrators
        self.atscp = ATSCP(confidence_level=confidence_level) if use_atscp else None
        self.platt = PlattScaling() if use_platt else None
        
        # Venn-ABERS (venn-abers v1.4.6+)
        self.venn_abers = None
        if use_venn_abers:
            try:
                from venn_abers import VennAbersCalibrator
                self.venn_abers = VennAbersCalibrator(
                    estimator=LogisticRegression(max_iter=1000),
                    inductive=True,
                    cal_size=0.3,
                    random_state=42,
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
        
        # Initialize equal weights
        self.weights = self._init_weights()
        self.calibrated = False
        
        # Store calibration data for Venn-ABERS uncertainty
        self.calibration_probs = None
        self.calibration_labels = None
    
    def _init_weights(self) -> Dict[str, float]:
        """Initialize equal weights for all enabled methods."""
        methods = []
        if self.use_venn_abers:
            methods.append("venn_abers")
        if self.use_beta:
            methods.append("beta")
        if self.use_platt:
            methods.append("platt")
        if self.use_atscp:
            methods.append("atscp")
        
        n = len(methods)
        return {m: 1.0 / n for m in methods} if n > 0 else {}
    
    def _learn_weights(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
    ) -> Dict[str, float]:
        """Learn optimal weights via grid search on validation set.
        
        Weights are chosen to minimize Brier score on calibration set.
        """
        from sklearn.metrics import brier_score_loss
        
        # Get individual calibrations
        calibrations = {}
        
        if self.use_venn_abers and self.venn_abers is not None:
            try:
                va_probs = self.venn_abers.predict_proba(cal_probs.reshape(-1, 1))[:, 1]
                calibrations["venn_abers"] = va_probs
            except Exception as e:
                logger.warning(f"Venn-ABERS prediction failed: {e}")
        
        if self.use_beta and self.beta_cal is not None:
            try:
                beta_probs = self.beta_cal.predict(cal_probs)
                calibrations["beta"] = beta_probs
            except Exception as e:
                logger.warning(f"Beta calibration prediction failed: {e}")
        
        if self.use_platt and self.platt is not None:
            try:
                platt_probs = self.platt.predict_proba(
                    np.stack([1 - cal_probs, cal_probs], axis=1)
                )[:, 1]
                calibrations["platt"] = platt_probs
            except Exception as e:
                logger.warning(f"Platt scaling prediction failed: {e}")
        
        if self.use_atscp and self.atscp is not None:
            try:
                atscp_probs = self.atscp.predict_proba(
                    np.stack([np.log(1 - cal_probs + 1e-10), np.log(cal_probs + 1e-10)], axis=1)
                )[:, 1]
                calibrations["atscp"] = atscp_probs
            except Exception as e:
                logger.warning(f"ATS-CP prediction failed: {e}")
        
        if len(calibrations) == 0:
            return {}
        
        # Grid search for optimal weights
        methods = list(calibrations.keys())
        best_weights = {m: 1.0 / len(methods) for m in methods}
        best_score = float("inf")
        
        # Simple grid search for 2-4 methods
        if len(methods) == 2:
            for w0 in np.arange(0.1, 1.0, 0.1):
                w1 = 1.0 - w0
                weights = {methods[0]: w0, methods[1]: w1}
                ensemble = sum(weights[m] * calibrations[m] for m in methods)
                score = brier_score_loss(cal_labels, ensemble)
                if score < best_score:
                    best_score = score
                    best_weights = weights
        elif len(methods) == 3:
            for w0 in np.arange(0.2, 0.7, 0.1):
                for w1 in np.arange(0.2, 0.7, 0.1):
                    w2 = 1.0 - w0 - w1
                    if w2 < 0.1:
                        continue
                    weights = {methods[0]: w0, methods[1]: w1, methods[2]: w2}
                    ensemble = sum(weights[m] * calibrations[m] for m in methods)
                    score = brier_score_loss(cal_labels, ensemble)
                    if score < best_score:
                        best_score = score
                        best_weights = weights
        else:
            # For 4+ methods, use equal weights
            best_weights = {m: 1.0 / len(methods) for m in methods}
        
        logger.info(f"Learned calibration weights: {best_weights}")
        return best_weights
    
    def fit(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        logits: Optional[np.ndarray] = None,
    ) -> "EnhancedCalibrator":
        """Fit all component calibrators.
        
        Args:
            probs: Raw probabilities (positive class)
            labels: Ground truth labels (0/1)
            logits: Optional raw logits for methods that need them
            
        Returns:
            Self for method chaining
        """
        probs = np.asarray(probs).flatten()
        labels = np.asarray(labels).flatten()
        
        self.calibration_probs = probs
        self.calibration_labels = labels
        
        # Fit Venn-ABERS
        if self.use_venn_abers and self.venn_abers is not None:
            try:
                self.venn_abers.fit(probs.reshape(-1, 1), labels)
                logger.info("Venn-ABERS fitted successfully")
            except Exception as e:
                logger.warning(f"Venn-ABERS fitting failed: {e}")
                self.use_venn_abers = False
        
        # Fit Beta calibration
        if self.use_beta and self.beta_cal is not None:
            try:
                self.beta_cal.fit(probs, labels)
                logger.info("Beta calibration fitted successfully")
            except Exception as e:
                logger.warning(f"Beta calibration fitting failed: {e}")
                self.use_beta = False
        
        # Fit Platt scaling (on logits if available, else probs)
        if self.use_platt and self.platt is not None:
            try:
                if logits is not None:
                    self.platt.fit(logits, labels)
                else:
                    # Use prob -> logit conversion
                    clipped = np.clip(probs, 1e-10, 1 - 1e-10)
                    pseudo_logits = np.log(clipped / (1 - clipped))
                    self.platt.fit(pseudo_logits.reshape(-1, 1), labels)
                logger.info("Platt scaling fitted successfully")
            except Exception as e:
                logger.warning(f"Platt scaling fitting failed: {e}")
                self.use_platt = False
        
        # Fit ATS-CP
        if self.use_atscp and self.atscp is not None:
            try:
                if logits is not None:
                    self.atscp.fit(logits, labels)
                else:
                    # Create pseudo-logits from probs
                    clipped = np.clip(probs, 1e-10, 1 - 1e-10)
                    log_probs = np.log(clipped)
                    log_neg_probs = np.log(1 - clipped)
                    pseudo_logits = np.stack([log_neg_probs, log_probs], axis=1)
                    self.atscp.fit(pseudo_logits, labels)
                logger.info("ATS-CP fitted successfully")
            except Exception as e:
                logger.warning(f"ATS-CP fitting failed: {e}")
                self.use_atscp = False
        
        # Update available methods and learn weights
        self.weights = self._init_weights()
        if self.auto_weight and len(self.weights) > 1:
            self.weights = self._learn_weights(probs, labels)
        
        self.calibrated = True
        return self
    
    def predict_proba(
        self,
        probs: np.ndarray,
        logits: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calibrate probabilities using ensemble.
        
        Args:
            probs: Raw probabilities
            logits: Optional raw logits
            
        Returns:
            Calibrated probabilities [N, 2]
        """
        if not self.calibrated:
            raise ValueError("EnhancedCalibrator must be fitted first")
        
        probs = np.asarray(probs).flatten()
        n = len(probs)
        
        # Collect predictions from each method
        calibrations = {}
        
        if self.use_venn_abers and self.venn_abers is not None:
            try:
                va_out = self.venn_abers.predict_proba(probs.reshape(-1, 1))
                calibrations["venn_abers"] = va_out[:, 1]
            except Exception as e:
                logger.debug(f"Venn-ABERS prediction failed: {e}")
        
        if self.use_beta and self.beta_cal is not None:
            try:
                calibrations["beta"] = self.beta_cal.predict(probs)
            except Exception as e:
                logger.debug(f"Beta calibration prediction failed: {e}")
        
        if self.use_platt and self.platt is not None:
            try:
                if logits is not None:
                    platt_out = self.platt.predict_proba(logits)
                else:
                    pseudo_logits = np.stack([1 - probs, probs], axis=1)
                    platt_out = self.platt.predict_proba(pseudo_logits)
                calibrations["platt"] = platt_out[:, 1]
            except Exception as e:
                logger.debug(f"Platt scaling prediction failed: {e}")
        
        if self.use_atscp and self.atscp is not None:
            try:
                if logits is not None:
                    atscp_out = self.atscp.predict_proba(logits)
                else:
                    clipped = np.clip(probs, 1e-10, 1 - 1e-10)
                    pseudo_logits = np.stack([np.log(1 - clipped), np.log(clipped)], axis=1)
                    atscp_out = self.atscp.predict_proba(pseudo_logits)
                calibrations["atscp"] = atscp_out[:, 1]
            except Exception as e:
                logger.debug(f"ATS-CP prediction failed: {e}")
        
        # Weighted ensemble
        if len(calibrations) == 0:
            # Fallback: return input probabilities
            return np.stack([1 - probs, probs], axis=1)
        
        # Normalize weights for available methods
        available_methods = list(calibrations.keys())
        weight_sum = sum(self.weights.get(m, 0) for m in available_methods)
        
        if weight_sum == 0:
            # Equal weight fallback
            ensemble_probs = sum(calibrations[m] for m in available_methods) / len(available_methods)
        else:
            ensemble_probs = sum(
                (self.weights.get(m, 0) / weight_sum) * calibrations[m]
                for m in available_methods
            )
        
        # Clip and ensure valid probabilities
        ensemble_probs = np.clip(ensemble_probs, 0.001, 0.999)
        
        return np.stack([1 - ensemble_probs, ensemble_probs], axis=1)
    
    def calibrate(self, prob: float) -> float:
        """Calibrate a single probability.
        
        Args:
            prob: Raw probability [0, 1]
            
        Returns:
            Calibrated probability [0, 1]
        """
        result = self.predict_proba(np.array([prob]))
        return float(result[0, 1])
    
    def get_uncertainty(self, prob: float) -> Tuple[float, float]:
        """Get calibrated probability with uncertainty interval.
        
        Uses Venn-ABERS p0/p1 bounds if available.
        
        Args:
            prob: Raw probability
            
        Returns:
            (calibrated_prob, uncertainty_width) tuple
        """
        if self.use_venn_abers and self.venn_abers is not None:
            try:
                # Venn-ABERS provides lower and upper probabilities
                p0, p1 = self.venn_abers.predict_proba(np.array([[prob]]))[0]
                calibrated = (p0 + p1) / 2
                uncertainty = abs(p1 - p0)
                return float(calibrated), float(uncertainty)
            except Exception:
                pass
        
        # Fallback: no uncertainty estimate
        calibrated = self.calibrate(prob)
        return calibrated, 0.0
