"""
Domain-Aware Calibrator — Separate Calibrators for Real vs Synthetic Images

~50% of NATIX validator images are SDXL synthetic. Real and synthetic images
have different confidence distributions, so a single calibrator is suboptimal.

Uses a domain detector to route to the appropriate calibrator at inference.
"""

import numpy as np
from typing import Optional, Tuple
from loguru import logger


class DomainAwareCalibrator:
    """Detect if image is synthetic, use domain-specific calibrator.
    
    Maintains separate EnhancedCalibrator instances for real and synthetic
    images. At inference, routes through domain detection first.
    """
    
    def __init__(self):
        from calibration.enhanced_calibrator import EnhancedCalibrator
        
        self.cal_real = EnhancedCalibrator()
        self.cal_synthetic = EnhancedCalibrator()
        self.domain_detector = None
        self.fitted = False
    
    def fit(
        self,
        real_probs: np.ndarray,
        real_labels: np.ndarray,
        synthetic_probs: np.ndarray,
        synthetic_labels: np.ndarray,
    ) -> 'DomainAwareCalibrator':
        """Fit separate calibrators for each domain.
        
        Args:
            real_probs: Raw probabilities from real validation images
            real_labels: Labels for real images (0/1)
            synthetic_probs: Raw probabilities from synthetic validation images
            synthetic_labels: Labels for synthetic images (0/1)
        """
        logger.info(
            f"Fitting domain-aware calibrator: "
            f"real={len(real_probs)}, synthetic={len(synthetic_probs)}"
        )
        
        self.cal_real.fit(real_probs, real_labels)
        self.cal_synthetic.fit(synthetic_probs, synthetic_labels)
        
        self.fitted = True
        return self
    
    def set_domain_detector(self, detector):
        """Set the domain detector model.
        
        Args:
            detector: Model with predict(features) -> bool (True=synthetic)
        """
        self.domain_detector = detector
    
    def calibrate(
        self,
        prob: float,
        is_synthetic: Optional[bool] = None,
        image_features: Optional[np.ndarray] = None,
    ) -> float:
        """Calibrate a single probability with domain awareness.
        
        Args:
            prob: Raw probability [0, 1]
            is_synthetic: If known, skip domain detection
            image_features: Features for domain detection (if is_synthetic unknown)
            
        Returns:
            Calibrated probability [0, 1]
        """
        if not self.fitted:
            logger.warning("Domain-aware calibrator not fitted, returning raw prob")
            return prob
        
        # Determine domain
        if is_synthetic is None:
            if self.domain_detector is not None and image_features is not None:
                is_synthetic = bool(self.domain_detector.predict(image_features))
            else:
                # Default to real calibrator if domain unknown
                is_synthetic = False
        
        if is_synthetic:
            return self.cal_synthetic.calibrate(prob)
        return self.cal_real.calibrate(prob)
    
    def get_uncertainty(
        self,
        prob: float,
        is_synthetic: Optional[bool] = None,
    ) -> Tuple[float, float]:
        """Get Venn-ABERS uncertainty interval for the appropriate domain."""
        if not self.fitted:
            return (prob, prob)
        
        if is_synthetic:
            return self.cal_synthetic.get_uncertainty(prob)
        return self.cal_real.get_uncertainty(prob)
