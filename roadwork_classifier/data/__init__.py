"""
Roadwork Classifier Data Pipeline

A professional-grade data processing module for image classification.
Provides dataset loading, preprocessing, augmentation, and quality control.

Example:
    >>> from roadwork_classifier.data import load_natix_dataset
    >>> from roadwork_classifier.config import get_experiment
    >>> 
    >>> config = get_experiment("dinov3_lora_baseline")
    >>> ds = load_natix_dataset(config)
    >>> print(ds)
    DatasetDict({
        train: Dataset({
            features: ['image', 'label', 'source', 'domain_type'],
            num_rows: 5880
        })
        val_model: Dataset({
            features: ['image', 'label', 'source', 'domain_type'],
            num_rows: 840
        })
        ...
    })
"""

from .datasets import load_natix_dataset, normalize_labels, attach_metadata, create_stratified_splits
from .splits import save_split_manifest, load_split_manifest
from .transforms import build_train_transform, build_eval_transform, make_transform_fn
from .collators import CutMixMixUpCollator
from .metadata import tag_domain, infer_domain_from_text
from .quality import (
    find_exact_duplicates,
    find_near_duplicates,
    check_cross_split_leakage,
    run_cleanlab,
    mine_hard_negatives,
    save_quality_report,
)

__all__ = [
    # Datasets
    "load_natix_dataset",
    "normalize_labels",
    "attach_metadata",
    # Splits
    "create_stratified_splits",
    "save_split_manifest",
    "load_split_manifest",
    # Transforms
    "build_train_transform",
    "build_eval_transform",
    "make_transform_fn",
    # Collators
    "CutMixMixUpCollator",
    # Metadata
    "tag_domain",
    "infer_domain_from_text",
    # Quality
    "find_exact_duplicates",
    "find_near_duplicates",
    "check_cross_split_leakage",
    "run_cleanlab",
    "mine_hard_negatives",
    "save_quality_report",
]

__version__ = "1.0.0"
