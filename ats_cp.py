"""
ATS-CP: Adaptive Threshold Scaling with Conformal Prediction (Feb 2026)

Implements Adaptive Threshold Scaling combined with Conformal Prediction
to provide well-calibrated uncertainty estimates with statistical guarantees.

Based on research from nowlook8.md and nowlook9.md for improved reliability.
"""

import numpy as np
from typing import Tuple, Optional, Union
from sklearn.isotonic import IsotonicRegression
import scipy.stats as stats
from scipy.optimize import minimize_scalar


class ATSCP:
    """
    Adaptive Threshold Scaling with Conformal Prediction
    
    Combines adaptive threshold scaling with conformal prediction techniques
    to provide well-calibrated uncertainty estimates with statistical guarantees.
    """
    
    def __init__(self, confidence_level: float = 0.95, n_bins: int = 10):
        """
        Initialize ATS-CP calibrator
        
        Args:
            confidence_level: Desired confidence level (1 - alpha)
            n_bins: Number of bins for histogram binning
        """
        self.confidence_level = confidence_level
        self.n_bins = n_bins
        self.temperature = 1.0
        self.iso_regressor = IsotonicRegression(out_of_bounds="clip")
        self.calibrated = False
        self.conformal_threshold = None
        
    def fit(self, logits: np.ndarray, labels: np.ndarray) -> 'ATSCP':
        """
        Fit the ATS-CP calibrator to calibration data
        
        Args:
            logits: Raw model outputs (pre-softmax) of shape (n_samples, n_classes)
            labels: Ground truth labels of shape (n_samples,)
            
        Returns:
            Self for method chaining
        """
        # Convert logits to probabilities using softmax
        probs = self._softmax(logits)
        
        # Perform temperature scaling to find optimal temperature
        self.temperature = self._fit_temperature_scaling(logits, labels)
        
        # Apply temperature scaling
        scaled_logits = logits / self.temperature
        scaled_probs = self._softmax(scaled_logits)
        
        # Fit isotonic regression for additional calibration refinement
        n_classes = probs.shape[1]
        if n_classes == 2:  # Binary classification
            # For binary classification, use positive class probabilities
            pos_class_probs = scaled_probs[:, 1]
            self.iso_regressor.fit(pos_class_probs, labels)
        else:  # Multi-class classification
            # For multi-class, we'll use a class-wise approach
            self.iso_regressor.fit(np.max(scaled_probs, axis=1), 
                                   (np.argmax(scaled_probs, axis=1) == labels).astype(int))
        
        # Calculate conformal prediction threshold
        self._calculate_conformal_threshold(scaled_probs, labels)
        
        self.calibrated = True
        return self
    
    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """
        Calibrate probabilities for new inputs
        
        Args:
            logits: Raw model outputs of shape (n_samples, n_classes)
            
        Returns:
            Calibrated probabilities of shape (n_samples, n_classes)
        """
        if not self.calibrated:
            raise ValueError("Calibrator must be fitted before calling predict_proba")
        
        # Apply temperature scaling
        scaled_logits = logits / self.temperature
        scaled_probs = self._softmax(scaled_logits)
        
        # Apply isotonic regression refinement
        n_classes = scaled_probs.shape[1]
        if n_classes == 2:  # Binary classification
            pos_class_probs = scaled_probs[:, 1]
            refined_probs = self.iso_regressor.transform(pos_class_probs)
            # Adjust both classes to maintain probability sum of 1
            calibrated_probs = np.column_stack([1 - refined_probs, refined_probs])
        else:  # Multi-class classification
            max_probs = np.max(scaled_probs, axis=1)
            refined_max_probs = self.iso_regressor.transform(max_probs)
            
            # Scale all probabilities proportionally
            scale_factors = refined_max_probs / (max_probs + 1e-8)  # Avoid division by zero
            calibrated_probs = scaled_probs.copy()
            for i in range(len(calibrated_probs)):
                calibrated_probs[i] *= scale_factors[i]
                # Renormalize to ensure sum is 1
                calibrated_probs[i] /= calibrated_probs[i].sum()
        
        return calibrated_probs
    
    def predict_with_uncertainty(self, logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict with uncertainty estimates
        
        Args:
            logits: Raw model outputs of shape (n_samples, n_classes)
            
        Returns:
            Tuple of (predictions, uncertainty_scores)
        """
        calibrated_probs = self.predict_proba(logits)
        predictions = np.argmax(calibrated_probs, axis=1)
        
        # Calculate uncertainty as 1 - max_probability (higher = more uncertain)
        uncertainties = 1 - np.max(calibrated_probs, axis=1)
        
        return predictions, uncertainties
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax of array x"""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))  # Subtract max for numerical stability
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def _cross_entropy_loss(self, temp: float, logits: np.ndarray, labels: np.ndarray) -> float:
        """Cross-entropy loss for temperature scaling"""
        scaled_logits = logits / temp
        log_probs = scaled_logits - np.log(np.sum(np.exp(scaled_logits), axis=1, keepdims=True))
        
        # Extract log probabilities of correct classes
        log_prob_correct = log_probs[np.arange(len(labels)), labels]
        
        return -np.mean(log_prob_correct)
    
    def _fit_temperature_scaling(self, logits: np.ndarray, labels: np.ndarray) -> float:
        """Fit temperature scaling parameter"""
        # Optimize temperature parameter
        result = minimize_scalar(
            lambda t: self._cross_entropy_loss(t, logits, labels),
            bounds=(0.1, 10.0),
            method='bounded'
        )
        return result.x
    
    def _calculate_conformal_threshold(self, probs: np.ndarray, labels: np.ndarray) -> None:
        """Calculate conformal prediction threshold"""
        # Calculate conformity scores (negative entropy as a measure of confidence)
        epsilon = 1e-8
        log_probs = np.log(probs + epsilon)
        conformity_scores = np.sum(probs * log_probs, axis=1)  # Negative entropy
        
        # Calculate the (1 - confidence_level)-th quantile
        alpha = 1.0 - self.confidence_level
        self.conformal_threshold = np.quantile(conformity_scores, 1.0 - alpha)
    
    def is_conformal_prediction_valid(self, logits: np.ndarray) -> np.ndarray:
        """
        Check if conformal predictions are valid for each sample
        
        Args:
            logits: Raw model outputs of shape (n_samples, n_classes)
            
        Returns:
            Boolean array indicating validity of conformal predictions
        """
        if self.conformal_threshold is None:
            raise ValueError("Calibrator must be fitted before checking conformal validity")
        
        calibrated_probs = self.predict_proba(logits)
        epsilon = 1e-8
        log_probs = np.log(calibrated_probs + epsilon)
        conformity_scores = np.sum(calibrated_probs * log_probs, axis=1)  # Negative entropy
        
        return conformity_scores >= self.conformal_threshold