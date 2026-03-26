"""
Domain metadata tagging for roadwork classification.

This module provides heuristics for tagging images as real, synthetic, or unknown
based on available metadata (filename, description, etc.).

Domain tagging enables:
    - Per-domain evaluation (real vs synthetic performance gap)
    - Domain-aware calibration (separate calibrators per domain)
    - Understanding distribution shift
"""

from __future__ import annotations

import re
from typing import Any


# Keywords that indicate synthetic/generated images
SYNTHETIC_KEYWORDS = [
    "sdxl",
    "sd-",
    "stable_diffusion",
    "stable-diffusion",
    "generated",
    "synthetic",
    "dalle",
    "dall-e",
    "midjourney",
    "mj_",
    "ai_generated",
    "ai-generated",
    "artificial",
    "render",
    "3d_render",
    "simulation",
    "fake",
    "gan_",
    "diffusion",
]

# Keywords that indicate real/captured images
REAL_KEYWORDS = [
    "dashcam",
    "dashboard",
    "real_photo",
    "real_image",
    "camera_captured",
    "raw_",
    " footage",
    "recording",
    "video_frame",
    "frame_",
    "gopro",
    "dvr",
    "dash_cam",
    "traffic_cam",
    "street_view",
    "cctv",
    "surveillance",
    "live_feed",
    "actual_",
    "authentic",
    "on_site",
    "onsite",
]


def tag_domain(sample: dict[str, Any]) -> dict[str, str]:
    """Tag a sample with its domain type (real/synthetic/unknown).
    
    Uses heuristics based on filename and description to infer domain.
    These heuristics should be improved as more is learned about the dataset.
    
    Args:
        sample: Dataset sample with potential "filename", "description", 
                "image_id", or "source" fields
                
    Returns:
        Dict with "domain_type" key
        
    Example:
        >>> sample = {
        ...     "filename": "sdxl_roadwork_001.png",
        ...     "description": "Generated roadwork scene"
        ... }
        >>> tag_domain(sample)
        {'domain_type': 'synthetic'}
    """
    # Check source field first (set by attach_metadata or dataset loader)
    source = str(sample.get("source", "")).lower()
    if source in ("natix", "zod"):
        return {"domain_type": "real"}

    # Fall back to keyword matching for other datasets
    text_parts = []

    # Check various possible fields
    for key in ["filename", "description", "image_id", "name", "path", "text"]:
        if key in sample and sample[key]:
            text_parts.append(str(sample[key]).lower())

    combined_text = " ".join(text_parts)

    return {"domain_type": infer_domain_from_text(combined_text)}


def infer_domain_from_text(text: str) -> str:
    """Infer domain type from text using keyword matching.
    
    Args:
        text: Text to analyze (lowercase)
        
    Returns:
        "real", "synthetic", or "unknown"
        
    Example:
        >>> infer_domain_from_text("sdxl generated roadwork")
        'synthetic'
        >>> infer_domain_from_text("dashcam footage")
        'real'
    """
    text_lower = text.lower()
    
    # Check for synthetic indicators
    for keyword in SYNTHETIC_KEYWORDS:
        if keyword in text_lower:
            return "synthetic"
    
    # Check for real indicators
    for keyword in REAL_KEYWORDS:
        if keyword in text_lower:
            return "real"
    
    # Default if no clear indicators
    return "unknown"


def get_domain_confidence(text: str) -> tuple[str, float]:
    """Get domain type with confidence score.
    
    More sophisticated version that provides confidence based on
    strength of keyword matches.
    
    Args:
        text: Text to analyze
        
    Returns:
        Tuple of (domain_type, confidence)
        
    Example:
        >>> get_domain_confidence("sdxl_stable_diffusion_generated.png")
        ('synthetic', 0.9)
    """
    text_lower = text.lower()
    
    # Strong synthetic indicators (high confidence)
    strong_synthetic = ["sdxl", "stable_diffusion", "stable-diffusion", "dalle", "midjourney"]
    for keyword in strong_synthetic:
        if keyword in text_lower:
            return "synthetic", 0.9
    
    # Medium synthetic indicators
    medium_synthetic = ["generated", "synthetic", "ai_generated", "ai-generated", "diffusion"]
    for keyword in medium_synthetic:
        if keyword in text_lower:
            return "synthetic", 0.7
    
    # Weak synthetic indicators
    weak_synthetic = ["render", "artificial", "fake", "gan_"]
    for keyword in weak_synthetic:
        if keyword in text_lower:
            return "synthetic", 0.5
    
    # Strong real indicators
    strong_real = ["dashcam", "dashboard", "real_photo", "real_image", "camera_captured"]
    for keyword in strong_real:
        if keyword in text_lower:
            return "real", 0.9
    
    # Medium real indicators
    medium_real = ["raw_footage", "live_recording", "actual_footage"]
    for keyword in medium_real:
        if keyword in text_lower:
            return "real", 0.7
    
    # Weak real indicators
    weak_real = ["gopro", "dvr", "surveillance"]
    for keyword in weak_real:
        if keyword in text_lower:
            return "real", 0.5
    
    # No indicators found
    return "unknown", 0.0


def analyze_domain_distribution(ds: Any) -> dict[str, int]:
    """Analyze domain type distribution in a dataset.
    
    Args:
        ds: HuggingFace dataset or dataset split
        
    Returns:
        Dictionary with counts per domain
        
    Example:
        >>> analyze_domain_distribution(ds["train"])
        {'real': 3500, 'synthetic': 1200, 'unknown': 180}
    """
    if "domain_type" not in ds.features:
        return {"error": "dataset has no domain_type column"}
    
    domains = ds["domain_type"]
    distribution = {}
    
    for domain in set(domains):
        distribution[domain] = domains.count(domain)
    
    return distribution


def add_domain_column(ds: Any) -> Any:
    """Add domain_type column to dataset if not present.
    
    Args:
        ds: HuggingFace dataset
        
    Returns:
        Dataset with added domain_type column
    """
    if "domain_type" in ds.features:
        return ds
    
    return ds.map(tag_domain, desc="Tagging domains")
