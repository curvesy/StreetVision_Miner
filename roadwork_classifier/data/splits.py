"""
Split manifest management for reproducible experiments.

This module handles saving and loading of dataset split information
to ensure experiments are fully reproducible. Never silently regenerate
splits between runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from datasets import DatasetDict


def save_split_manifest(
    ds: DatasetDict,
    output_dir: Union[str, Path],
    include_indices: bool = True
) -> Path:
    """Save split manifest with sample counts and indices.
    
    The manifest ensures reproducibility by recording:
    - Number of samples per split
    - Label distribution per split
    - Source distribution per split
    - (Optional) Sample indices for exact reconstruction
    
    Args:
        ds: DatasetDict with splits
        output_dir: Directory to save manifest
        include_indices: If True, save exact indices for reconstruction
        
    Returns:
        Path to saved manifest file
        
    Example:
        >>> from roadwork_classifier.data.splits import save_split_manifest
        >>> save_split_manifest(ds, "runs/experiment1")
        PosixPath('runs/experiment1/split_manifest.json')
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    manifest = {
        "_version": "1.0",
        "splits": {},
    }
    
    for split_name, split_ds in ds.items():
        # Count labels
        labels = split_ds["label"]
        label_counts = {}
        for label in sorted(set(labels)):
            label_counts[str(label)] = int(labels.count(label))
        
        # Count sources
        if "source" in split_ds.features:
            sources = split_ds["source"]
            source_counts = {}
            for source in set(sources):
                source_counts[source] = int(sources.count(source))
        else:
            source_counts = {"unknown": len(split_ds)}
        
        # Count domains
        if "domain_type" in split_ds.features:
            domains = split_ds["domain_type"]
            domain_counts = {}
            for domain in set(domains):
                domain_counts[domain] = int(domains.count(domain))
        else:
            domain_counts = {}
        
        split_info = {
            "num_samples": len(split_ds),
            "label_counts": label_counts,
            "source_counts": source_counts,
            "domain_counts": domain_counts,
        }
        
        # Save indices for exact reconstruction
        if include_indices and getattr(split_ds, "_indices", None) is not None:
            idx = split_ds._indices
            if hasattr(idx, "tolist"):
                split_info["indices"] = idx.tolist()
            elif hasattr(idx, "to_pylist"):
                split_info["indices"] = idx.to_pylist()
            elif hasattr(idx, "column"):
                split_info["indices"] = idx.column(0).to_pylist()
        
        manifest["splits"][split_name] = split_info
    
    # Save to JSON
    manifest_path = output_dir / "split_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    
    return manifest_path


def load_split_manifest(output_dir: Union[str, Path]) -> dict:
    """Load split manifest from disk.
    
    Args:
        output_dir: Directory containing split_manifest.json
        
    Returns:
        Manifest dictionary
        
    Raises:
        FileNotFoundError: If manifest doesn't exist
        
    Example:
        >>> from roadwork_classifier.data.splits import load_split_manifest
        >>> manifest = load_split_manifest("runs/experiment1")
        >>> print(manifest["splits"]["train"]["num_samples"])
        5880
    """
    output_dir = Path(output_dir)
    manifest_path = output_dir / "split_manifest.json"
    
    if not manifest_path.exists():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")
    
    with open(manifest_path, "r") as f:
        return json.load(f)


def compare_manifests(manifest1: dict, manifest2: dict) -> dict:
    """Compare two split manifests to check for inconsistencies.
    
    Useful for verifying reproducibility between runs.
    
    Args:
        manifest1: First manifest
        manifest2: Second manifest
        
    Returns:
        Dictionary with comparison results
    """
    differences = {}
    
    splits1 = set(manifest1.get("splits", {}).keys())
    splits2 = set(manifest2.get("splits", {}).keys())
    
    if splits1 != splits2:
        differences["split_names"] = {
            "manifest1": list(splits1),
            "manifest2": list(splits2),
        }
    
    for split_name in splits1 & splits2:
        split1 = manifest1["splits"][split_name]
        split2 = manifest2["splits"][split_name]
        
        split_diffs = {}
        
        # Compare sample counts
        if split1["num_samples"] != split2["num_samples"]:
            split_diffs["num_samples"] = (split1["num_samples"], split2["num_samples"])
        
        # Compare label distributions
        if split1["label_counts"] != split2["label_counts"]:
            split_diffs["label_counts"] = (split1["label_counts"], split2["label_counts"])
        
        if split_diffs:
            differences[split_name] = split_diffs
    
    return {
        "identical": len(differences) == 0,
        "differences": differences,
    }


def verify_no_leakage(manifest: dict) -> dict:
    """Verify that there is no train/test index overlap in manifest.
    
    Args:
        manifest: Split manifest
        
    Returns:
        Verification results with any detected leakage
    """
    results = {
        "leakage_detected": False,
        "overlaps": {},
    }
    
    splits = manifest.get("splits", {})
    
    # Check for index overlaps between train and val/test
    if "train" in splits and "indices" in splits["train"]:
        train_indices = set(splits["train"]["indices"])
        
        for other_split in ["val_model", "val_calib", "test"]:
            if other_split in splits and "indices" in splits[other_split]:
                other_indices = set(splits[other_split]["indices"])
                overlap = train_indices & other_indices
                
                if overlap:
                    results["leakage_detected"] = True
                    results["overlaps"][f"train_vs_{other_split}"] = len(overlap)
    
    return results
