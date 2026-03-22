"""
Domain-Aware Calibrator — Separate Calibrators for Real vs Synthetic Images.

~50% of NATIX validator images are SDXL synthetic. Real and synthetic images
have systematically different confidence distributions, so a single calibrator
is suboptimal.

Uses domain metadata to route to the appropriate calibrator at inference.
"""

import numpy as np
from typing import Optional, Dict, List
from loguru import logger

from .enhanced_calibrator import EnhancedCalibrator


class DomainAwareCalibrator:
    """Domain-aware calibration with separate calibrators for real/synthetic.
    
    Maintains separate EnhancedCalibrator instances for real and synthetic
    images. At inference, routes through domain metadata.
    """
    
    def __init__(
        self,
        confidence_level: float = 0.95,
        use_venn_abers: bool = True,
        use_beta: bool = True,
        use_platt: bool = True,
        use_atscp: bool = True,
    ):
        """Initialize domain-aware calibrator.
        
        Args:
            confidence_level: Confidence level for conformal prediction
            use_venn_abers: Include Venn-ABERS in each domain calibrator
            use_beta: Include Beta calibration
            use_platt: Include Platt scaling
            use_atscp: Include ATS-CP
        """
        self.cal_real = EnhancedCalibrator(
            use_venn_abers=use_venn_abers,
            use_beta=use_beta,
            use_platt=use_platt,
            use_atscp=use_atscp,
            confidence_level=confidence_level,
        )
        self.cal_synthetic = EnhancedCalibrator(
            use_venn_abers=use_venn_abers,
            use_beta=use_beta,
            use_platt=use_platt,
            use_atscp=use_atscp,
            confidence_level=confidence_level,
        )
        
        self.domain_detector = None
        self.fitted = False
        
        # Statistics
        self.n_real = 0
        self.n_synthetic = 0
        self.n_unknown = 0
    
    def fit(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        domains: List[str],
        logits: Optional[np.ndarray] = None,
    ) -> "DomainAwareCalibrator":
        """Fit separate calibrators for each domain.
        
        Args:
            probs: Raw probabilities
            labels: Ground truth labels
            domains: List of domain strings ('real', 'synthetic', 'unknown')
            logits: Optional raw logits
            
        Returns:
            Self for method chaining
        """
        probs = np.asarray(probs).flatten()
        labels = np.asarray(labels).flatten()
        domains = np.asarray(domains)
        
        # Split by domain
        real_mask = domains == "real"
        synthetic_mask = domains == "synthetic"
        
        self.n_real = int(real_mask.sum())
        self.n_synthetic = int(synthetic_mask.sum())
        self.n_unknown = len(domains) - self.n_real - self.n_synthetic
        
        logger.info(
            f"Fitting domain-aware calibrator: "
            f"real={self.n_real}, synthetic={self.n_synthetic}, unknown={self.n_unknown}"
        )
        
        # Fit real calibrator
        if self.n_real >= 50:  # Minimum samples for calibration
            real_logits = logits[real_mask] if logits is not None else None
            self.cal_real.fit(probs[real_mask], labels[real_mask], real_logits)
            logger.info("Real calibrator fitted")
        else:
            logger.warning(f"Too few real samples ({self.n_real}), using synthetic calibrator for all")
            self.cal_real = self.cal_synthetic
        
        # Fit synthetic calibrator
        if self.n_synthetic >= 50:
            synthetic_logits = logits[synthetic_mask] if logits is not None else None
            self.cal_synthetic.fit(probs[synthetic_mask], labels[synthetic_mask], synthetic_logits)
            logger.info("Synthetic calibrator fitted")
        elif self.n_real >= 50:
            logger.warning(f"Too few synthetic samples ({self.n_synthetic}), using real calibrator for all")
            self.cal_synthetic = self.cal_real
        
        self.fitted = True
        return self
    
    def set_domain_detector(self, detector):
        """Set an optional domain detector for unknown domains.
        
        Args:
            detector: Callable that takes features and returns bool (True=synthetic)
        """
        self.domain_detector = detector
    
    def predict_proba(
        self,
        probs: np.ndarray,
        domains: List[str],
        logits: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calibrate probabilities with domain awareness.
        
        Args:
            probs: Raw probabilities
            domains: Domain for each sample
            logits: Optional raw logits
            
        Returns:
            Calibrated probabilities [N, 2]
        """
        if not self.fitted:
            logger.warning("DomainAwareCalibrator not fitted, returning raw probs")
            probs_arr = np.asarray(probs).flatten()
            return np.stack([1 - probs_arr, probs_arr], axis=1)
        
        probs = np.asarray(probs).flatten()
        domains = np.asarray(domains)
        n = len(probs)
        
        result = np.zeros((n, 2))
        
        # Route to appropriate calibrator
        real_mask = domains == "real"
        synthetic_mask = domains == "synthetic"
        unknown_mask = ~(real_mask | synthetic_mask)
        
        if real_mask.any():
            real_logits = logits[real_mask] if logits is not None else None
            result[real_mask] = self.cal_real.predict_proba(probs[real_mask], real_logits)
        
        if synthetic_mask.any():
            synthetic_logits = logits[synthetic_mask] if logits is not None else None
            result[synthetic_mask] = self.cal_synthetic.predict_proba(
                probs[synthetic_mask], synthetic_logits
            )
        
        if unknown_mask.any():
            # For unknown domains, use real calibrator as default
            # (conservative choice - real is usually harder)
            unknown_logits = logits[unknown_mask] if logits is not None else None
            result[unknown_mask] = self.cal_real.predict_proba(
                probs[unknown_mask], unknown_logits
            )
        
        return result
    
    def calibrate(
        self,
        prob: float,
        is_synthetic: Optional[bool] = None,
        image_features: Optional[np.ndarray] = None,
    ) -> float:
        """Calibrate a single probability with domain awareness.
        
        Args:
            prob: Raw probability [0, 1]
            is_synthetic: If known, use specific calibrator
            image_features: Optional features for domain detection
            
        Returns:
            Calibrated probability [0, 1]
        """
        if not self.fitted:
            return prob
        
        # Determine domain
        if is_synthetic is None:
            if self.domain_detector is not None and image_features is not None:
                is_synthetic = bool(self.domain_detector(image_features))
            else:
                # Default to real (conservative)
                is_synthetic = False
        
        # Route to appropriate calibrator
        if is_synthetic:
            return self.cal_synthetic.calibrate(prob)
        else:
            return self.cal_real.calibrate(prob)
    
    def get_uncertainty(
        self,
        prob: float,
        is_synthetic: Optional[bool] = None,
    ):
        """Get calibrated probability with uncertainty.
        
        Args:
            prob: Raw probability
            is_synthetic: Domain indicator
            
        Returns:
            (calibrated_prob, uncertainty_width) tuple
        """
        if not self.fitted:
            return prob, 0.0
        
        if is_synthetic is None:
            is_synthetic = False
        
        if is_synthetic:
            return self.cal_synthetic.get_uncertainty(prob)
        else:
            return self.cal_real.get_uncertainty(prob)
    
    def get_domain_stats(self) -> Dict:
        """Get statistics about domain distribution in training data."""
        return {
            "n_real": self.n_real,
            "n_synthetic": self.n_synthetic,
            "n_unknown": self.n_unknown,
            "real_ratio": self.n_real / (self.n_real + self.n_synthetic + self.n_unknown)
            if (self.n_real + self.n_synthetic + self.n_unknown) > 0 else 0,
        }
