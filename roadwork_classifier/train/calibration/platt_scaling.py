"""
Platt Scaling: Sigmoid calibration for binary classification.

Classic method that fits a logistic regression on raw logits.
Used as a baseline and component in the enhanced calibrator ensemble.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattScaling:
    """Platt scaling for probability calibration.
    
    Fits a logistic regression model to raw logits:
        P(y=1|x) = 1 / (1 + exp(A * logit + B))
    
    Where A and B are learned parameters that rescale and shift the logits.
    """
    
    def __init__(self, C: float = 1.0, max_iter: int = 1000):
        """Initialize Platt scaling.
        
        Args:
            C: Inverse regularization strength for LogisticRegression
            max_iter: Maximum iterations for solver
        """
        self.C = C
        self.max_iter = max_iter
        self.lr = LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter)
        self.fitted = False
    
    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "PlattScaling":
        """Fit Platt scaling on calibration data.
        
        Args:
            logits: Raw logits of shape [N, 2] or [N, 1] or [N]
            labels: Ground truth labels of shape [N]
            
        Returns:
            Self for method chaining
        """
        logits = np.asarray(logits)
        labels = np.asarray(labels)
        
        # Handle different input shapes
        if logits.ndim == 1:
            # Single logit per sample - use as feature
            logits_2d = logits.reshape(-1, 1)
        elif logits.shape[1] == 2:
            # Two-class logits - use difference
            logits_2d = (logits[:, 1] - logits[:, 0]).reshape(-1, 1)
        else:
            logits_2d = logits
        
        self.lr.fit(logits_2d, labels)
        self.fitted = True
        return self
    
    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Calibrate logits to probabilities.
        
        Args:
            logits: Raw logits of shape [N, 2] or [N, 1] or [N]
            
        Returns:
            Calibrated probabilities of shape [N, 2]
        """
        if not self.fitted:
            raise ValueError("PlattScaling must be fitted before calling predict_proba")
        
        logits = np.asarray(logits)
        
        # Handle different input shapes
        if logits.ndim == 1:
            logits_2d = logits.reshape(-1, 1)
        elif logits.shape[1] == 2:
            logits_2d = (logits[:, 1] - logits[:, 0]).reshape(-1, 1)
        else:
            logits_2d = logits
        
        return self.lr.predict_proba(logits_2d)
    
    def calibrate(self, prob: float) -> float:
        """Calibrate a single probability.
        
        Args:
            prob: Raw probability [0, 1]
            
        Returns:
            Calibrated probability [0, 1]
        """
        # Convert prob to logit, then apply scaling
        # Avoid log(0) by clipping
        prob = np.clip(prob, 1e-10, 1 - 1e-10)
        logit = np.log(prob / (1 - prob))
        
        # Apply learned scaling
        proba = self.predict_proba(np.array([[logit]]))
        return float(proba[0, 1])
