"""
ATS-CP: Adaptive Temperature Scaling with Conformal Prediction.

Combines temperature scaling for calibration with conformal prediction
for statistical coverage guarantees. Provides well-calibrated probabilities
with uncertainty quantification.

2026 update: Includes isotonic regression refinement and APS-style
conformal calibration for improved efficiency.
"""

import numpy as np
from typing import Tuple, Optional
from sklearn.isotonic import IsotonicRegression
from scipy.optimize import minimize_scalar
import scipy.stats as stats


class ATSCP:
    """Adaptive Temperature Scaling with Conformal Prediction.
    
    Two-stage calibration:
    1. Temperature scaling to calibrate confidence levels
    2. Isotonic regression for fine-grained calibration
    3. Conformal prediction for coverage guarantees
    """
    
    def __init__(
        self,
        confidence_level: float = 0.95,
        n_bins: int = 10,
        use_isotonic: bool = True,
    ):
        """Initialize ATS-CP calibrator.
        
        Args:
            confidence_level: Desired confidence level (1 - alpha)
            n_bins: Number of bins for histogram binning
            use_isotonic: Whether to use isotonic regression refinement
        """
        self.confidence_level = confidence_level
        self.n_bins = n_bins
        self.use_isotonic = use_isotonic
        
        self.temperature = 1.0
        self.iso_regressor = IsotonicRegression(out_of_bounds="clip")
        self.calibrated = False
        self.conformal_threshold = None
        self.nll_before = None
        self.nll_after = None
    
    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        exp_shifted = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        return exp_shifted / exp_shifted.sum(axis=-1, keepdims=True)
    
    def _nll_loss(self, logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
        """Negative log-likelihood loss for temperature tuning."""
        scaled_logits = logits / temperature
        probs = self._softmax(scaled_logits)
        
        # Gather probabilities for true labels
        n = len(labels)
        nll = 0.0
        for i in range(n):
            prob_true = probs[i, labels[i]]
            nll -= np.log(max(prob_true, 1e-10))
        
        return nll / n
    
    def _fit_temperature_scaling(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
    ) -> float:
        """Find optimal temperature using NLL minimization."""
        result = minimize_scalar(
            lambda t: self._nll_loss(logits, labels, t),
            bounds=(0.1, 10.0),
            method="bounded",
        )
        return result.x
    
    def _calculate_conformal_threshold(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
    ) -> float:
        """Calculate conformal prediction threshold for coverage guarantee.
        
        Uses APS (Adaptive Prediction Sets) style calibration.
        """
        n = len(labels)
        n_classes = probs.shape[1]
        
        # Compute non-conformity scores (cumulative probability to include true class)
        scores = []
        for i in range(n):
            # Sort probabilities in descending order
            sorted_probs = np.sort(probs[i])[::-1]
            sorted_indices = np.argsort(probs[i])[::-1]
            
            # Find position of true label
            true_label_pos = np.where(sorted_indices == labels[i])[0][0]
            
            # Cumulative probability including true label
            cumsum = np.cumsum(sorted_probs)
            score = cumsum[true_label_pos]
            scores.append(score)
        
        scores = np.array(scores)
        
        # Quantile for desired coverage
        # Add 1/(n+1) for finite-sample correction
        q = np.ceil((n + 1) * self.confidence_level) / n
        q = min(q, 1.0)
        
        threshold = np.quantile(scores, q)
        return threshold
    
    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "ATSCP":
        """Fit ATS-CP on calibration data.
        
        Args:
            logits: Raw model outputs [N, n_classes]
            labels: Ground truth labels [N]
            
        Returns:
            Self for method chaining
        """
        logits = np.asarray(logits)
        labels = np.asarray(labels).astype(int)
        
        # Store NLL before calibration
        self.nll_before = self._nll_loss(logits, labels, 1.0)
        
        # Temperature scaling
        self.temperature = self._fit_temperature_scaling(logits, labels)
        
        # Apply temperature scaling
        scaled_logits = logits / self.temperature
        scaled_probs = self._softmax(scaled_logits)
        
        # Isotonic regression refinement (optional)
        if self.use_isotonic:
            n_classes = scaled_probs.shape[1]
            if n_classes == 2:
                # Binary: calibrate positive class probability
                pos_probs = scaled_probs[:, 1]
                self.iso_regressor.fit(pos_probs, labels)
            else:
                # Multi-class: calibrate max probability vs correctness
                max_probs = np.max(scaled_probs, axis=1)
                correct = (np.argmax(scaled_probs, axis=1) == labels).astype(int)
                self.iso_regressor.fit(max_probs, correct)
        
        # Conformal threshold
        self.conformal_threshold = self._calculate_conformal_threshold(
            scaled_probs, labels
        )
        
        # Store NLL after calibration
        self.nll_after = self._nll_loss(logits, labels, self.temperature)
        
        self.calibrated = True
        return self
    
    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Calibrate logits to probabilities.
        
        Args:
            logits: Raw model outputs [N, n_classes]
            
        Returns:
            Calibrated probabilities [N, n_classes]
        """
        if not self.calibrated:
            raise ValueError("ATSCP must be fitted before calling predict_proba")
        
        logits = np.asarray(logits)
        
        # Apply temperature scaling
        scaled_logits = logits / self.temperature
        scaled_probs = self._softmax(scaled_logits)
        
        # Isotonic refinement
        if self.use_isotonic:
            n_classes = scaled_probs.shape[1]
            if n_classes == 2:
                pos_probs = scaled_probs[:, 1]
                refined_pos = self.iso_regressor.transform(pos_probs)
                refined_pos = np.clip(refined_pos, 0.001, 0.999)
                refined = np.stack([1 - refined_pos, refined_pos], axis=1)
                return refined
            else:
                max_probs = np.max(scaled_probs, axis=1)
                refined_max = self.iso_regressor.transform(max_probs)
                # Scale all probs proportionally
                scale = refined_max / max_probs
                refined = scaled_probs * scale[:, np.newaxis]
                refined = np.clip(refined, 0.001, 0.999)
                refined = refined / refined.sum(axis=1, keepdims=True)
                return refined
        
        return scaled_probs
    
    def predict_set(
        self,
        logits: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate conformal prediction sets with coverage guarantee.
        
        Args:
            logits: Raw model outputs [N, n_classes]
            
        Returns:
            (prediction_sets, set_sizes) where prediction_sets is a boolean
            array [N, n_classes] indicating which classes are in each set
        """
        if not self.calibrated:
            raise ValueError("ATSCP must be fitted before calling predict_set")
        
        probs = self.predict_proba(logits)
        n = len(probs)
        n_classes = probs.shape[1]
        
        prediction_sets = np.zeros((n, n_classes), dtype=bool)
        
        for i in range(n):
            # Sort probabilities in descending order
            sorted_indices = np.argsort(probs[i])[::-1]
            sorted_probs = probs[i][sorted_indices]
            
            # Include classes until cumulative prob exceeds threshold
            cumsum = 0.0
            for j, idx in enumerate(sorted_indices):
                cumsum += sorted_probs[j]
                prediction_sets[i, idx] = True
                if cumsum >= self.conformal_threshold:
                    break
        
        set_sizes = prediction_sets.sum(axis=1)
        
        return prediction_sets, set_sizes
    
    def calibrate(self, prob: float) -> float:
        """Calibrate a single probability (positive class).
        
        Args:
            prob: Raw probability [0, 1]
            
        Returns:
            Calibrated probability [0, 1]
        """
        # Convert to logit, apply temperature, convert back
        prob = np.clip(prob, 1e-10, 1 - 1e-10)
        logit = np.log(prob / (1 - prob))
        
        # Apply temperature scaling
        scaled_logit = logit / self.temperature
        scaled_prob = 1 / (1 + np.exp(-scaled_logit))
        
        # Isotonic refinement
        if self.use_isotonic:
            scaled_prob = self.iso_regressor.transform([scaled_prob])[0]
        
        return float(np.clip(scaled_prob, 0.001, 0.999))
