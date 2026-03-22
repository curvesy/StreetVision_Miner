"""
Data quality analysis for roadwork classification.

This is a CRITICAL module for reaching 99% accuracy. It provides:
    - Exact duplicate detection (MD5 hash)
    - Near-duplicate detection (pHash)
    - Cross-split leakage detection
    - Label noise detection (Cleanlab)
    - Hard negative mining
    - Uncertain sample export

Design Principles:
    - Use out-of-fold predictions for Cleanlab (critical!)
    - Two-phase Cleanlab scan for best recall
    - Save all quality reports for manual review
"""

from __future__ import annotations

import hashlib
import io
import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

if TYPE_CHECKING:
    import torch
    from datasets import Dataset, DatasetDict
    
    from ..config.base import TrainConfig


def find_exact_duplicates(
    dataset: Dataset,
    progress_bar: bool = True
) -> list[dict[str, Any]]:
    """Find exact duplicates using MD5 hash of raw image bytes.
    
    Args:
        dataset: HuggingFace dataset with 'image' column
        progress_bar: Whether to show progress bar
        
    Returns:
        List of duplicate pairs: [{"idx_a": int, "idx_b": int, "hash": str}]
        
    Example:
        >>> dups = find_exact_duplicates(ds["train"])
        >>> print(f"Found {len(dups)} exact duplicates")
    """
    hashes: dict[str, int] = {}
    duplicates = []
    
    iterator = enumerate(dataset)
    if progress_bar:
        try:
            from tqdm import tqdm
            iterator = tqdm(list(iterator), desc="Hashing for exact duplicates")
        except ImportError:
            pass
    
    for i, sample in iterator:
        img = sample["image"]
        
        # Get raw bytes
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        img_bytes = buf.getvalue()
        
        # Compute MD5
        h = hashlib.md5(img_bytes).hexdigest()
        
        if h in hashes:
            duplicates.append({
                "idx_a": hashes[h],
                "idx_b": i,
                "hash": h,
            })
        else:
            hashes[h] = i
    
    return duplicates


def find_near_duplicates(
    dataset: Dataset,
    threshold: int = 5,
    hash_size: int = 8,
    progress_bar: bool = True
) -> list[dict[str, Any]]:
    """Find near-duplicates using perceptual hash (pHash).
    
    Uses imagehash library to compute pHash for each image.
    Images with Hamming distance <= threshold are considered near-duplicates.
    
    Args:
        dataset: HuggingFace dataset with 'image' column
        threshold: Hamming distance threshold (default 5)
        hash_size: pHash size (larger = more precise but slower)
        progress_bar: Whether to show progress bar
        
    Returns:
        List of near-duplicate pairs with distances
        
    Example:
        >>> near_dups = find_near_duplicates(ds["train"], threshold=5)
        >>> print(f"Found {len(near_dups)} near-duplicates")
    """
    try:
        import imagehash
    except ImportError:
        raise ImportError(
            "imagehash is required for near-duplicate detection. "
            "Install with: pip install imagehash==4.3.2"
        )
    
    hashes: dict[int, Any] = {}
    near_dupes = []
    
    iterator = enumerate(dataset)
    if progress_bar:
        try:
            from tqdm import tqdm
            iterator = tqdm(list(iterator), desc="Computing pHashes")
        except ImportError:
            pass
    
    for i, sample in iterator:
        img = sample["image"]
        
        # Compute pHash
        h = imagehash.phash(img, hash_size=hash_size)
        
        # Check against previous hashes
        for j, prev_h in hashes.items():
            distance = abs(h - prev_h)
            if distance <= threshold:
                near_dupes.append({
                    "idx_a": j,
                    "idx_b": i,
                    "distance": int(distance),
                })
        
        hashes[i] = h
    
    return near_dupes


def check_cross_split_leakage(
    ds: DatasetDict,
    threshold: int = 5,
    hash_size: int = 8
) -> list[dict[str, Any]]:
    """Flag near-duplicates that span train/val or train/test splits.
    
    This is critical for detecting data leakage that would inflate metrics.
    
    Args:
        ds: DatasetDict with splits
        threshold: Hamming distance threshold
        hash_size: pHash size
        
    Returns:
        List of leakage instances with split names and indices
    """
    try:
        import imagehash
    except ImportError:
        raise ImportError("imagehash is required")
    
    leaks = []
    
    # Pairs to check
    pairs_to_check = [
        ("train", "val_model"),
        ("train", "val_calib"),
        ("train", "test"),
        ("val_model", "test"),
        ("val_calib", "test"),
    ]
    
    for split_a, split_b in pairs_to_check:
        if split_a not in ds or split_b not in ds:
            continue
        
        print(f"Checking {split_a} vs {split_b}...")
        
        # Precompute hashes for split_a
        hashes_a = []
        for i, sample in enumerate(ds[split_a]):
            h = imagehash.phash(sample["image"], hash_size=hash_size)
            hashes_a.append((i, h))
        
        # Check each sample in split_b
        for j, sample in enumerate(ds[split_b]):
            h_b = imagehash.phash(sample["image"], hash_size=hash_size)
            
            # Check against all in split_a
            for i, h_a in hashes_a:
                distance = abs(h_a - h_b)
                if distance <= threshold:
                    leaks.append({
                        "split_a": split_a,
                        "idx_a": i,
                        "split_b": split_b,
                        "idx_b": j,
                        "distance": int(distance),
                    })
    
    return leaks


def run_cleanlab(
    labels: np.ndarray,
    pred_probs: np.ndarray,
    verbose: bool = True
) -> dict[str, Any]:
    """Run Cleanlab label noise detection with two-phase scan.
    
    CRITICAL: pred_probs must be out-of-fold predictions!
    Using in-distribution train probs gives garbage results.
    
    Two-phase scan (catches more issues):
        Phase 1: prune_by_noise_rate (aggressive)
        Phase 2: both (conservative)
        Result: Union of both
    
    Args:
        labels: Array of int labels [N]
        pred_probs: Array of OOF softmax probs [N, num_classes]
        verbose: Whether to print progress
        
    Returns:
        Dict with label_issues indices and quality scores
        
    Example:
        >>> # Get OOF predictions via 5-fold CV first!
        >>> pred_probs = get_out_of_fold_predictions(model, dataset)
        >>> results = run_cleanlab(labels, pred_probs)
        >>> print(f"Found {results['num_issues']} potential label issues")
    """
    try:
        from cleanlab.filter import find_label_issues
        from cleanlab.rank import get_label_quality_scores
    except ImportError:
        raise ImportError(
            "cleanlab is required. Install with: pip install cleanlab==2.6.8"
        )
    
    # Validate inputs
    labels = np.asarray(labels)
    pred_probs = np.asarray(pred_probs)
    
    if pred_probs.ndim != 2:
        raise ValueError(
            f"pred_probs must be 2D shape (N, num_classes), got {pred_probs.shape}. "
            f"Do NOT slice to [:, 1] - Cleanlab needs full probability matrix."
        )
    
    if len(labels) != len(pred_probs):
        raise ValueError(
            f"labels and pred_probs must have same length, "
            f"got {len(labels)} and {len(pred_probs)}"
        )
    
    if verbose:
        print("Running Cleanlab two-phase scan...")
    
    # Phase 1: prune_by_noise_rate (aggressive)
    if verbose:
        print("  Phase 1: prune_by_noise_rate...")
    issues_noise = find_label_issues(
        labels=labels,
        pred_probs=pred_probs,
        filter_by="prune_by_noise_rate",
        return_indices_ranked_by="self_confidence",
    )
    
    # Phase 2: both (conservative)
    if verbose:
        print("  Phase 2: both...")
    issues_both = find_label_issues(
        labels=labels,
        pred_probs=pred_probs,
        filter_by="both",
        return_indices_ranked_by="self_confidence",
    )
    
    # Union of both (preserves order from noise scan)
    issues_set = set(issues_noise.tolist()) | set(issues_both.tolist())
    issues_idx = np.array(sorted(issues_set), dtype=int)
    
    if verbose:
        print(f"  Phase 1 found: {len(issues_noise)}")
        print(f"  Phase 2 found: {len(issues_both)}")
        print(f"  Union total: {len(issues_idx)}")
    
    # Get quality scores
    quality_scores = get_label_quality_scores(
        labels=labels,
        pred_probs=pred_probs,
    )
    
    return {
        "label_issues_indices": issues_idx.tolist(),
        "quality_scores": quality_scores.tolist(),
        "num_issues": len(issues_idx),
        "dataset_health": float(np.mean(quality_scores)),
        "phase1_count": len(issues_noise),
        "phase2_count": len(issues_both),
    }


def run_cleanlab_oof(
    dataset: Dataset,
    model_fn: callable,
    train_fn: callable,
    n_folds: int = 5,
    seed: int = 42,
    verbose: bool = True
) -> dict[str, Any]:
    """Run Cleanlab with proper 5-fold cross-validation for OOF predictions.
    
    This is the RECOMMENDED approach for train-set label cleaning.
    
    Args:
        dataset: HF dataset with 'label' column
        model_fn: Callable() -> (processor, model) - builds fresh model
        train_fn: Callable(model, train_ds, val_ds) -> trained model
        n_folds: Number of CV folds
        seed: Random seed
        verbose: Whether to print progress
        
    Returns:
        Cleanlab results dict
    """
    from sklearn.model_selection import StratifiedKFold
    
    labels = np.array(dataset["label"])
    oof_probs = np.zeros((len(labels), 2))  # Assuming binary
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(labels, labels)):
        if verbose:
            print(f"Cleanlab OOF fold {fold + 1}/{n_folds}")
        
        train_ds = dataset.select(train_idx.tolist())
        val_ds = dataset.select(val_idx.tolist())
        
        processor, model = model_fn()
        model = train_fn(model, train_ds, val_ds)
        
        # Collect OOF predictions
        model.eval()
        device = next(model.parameters()).device
        
        import torch
        with torch.no_grad():
            for i, idx in enumerate(val_idx):
                sample = dataset[int(idx)]
                pv = sample["pixel_values"].unsqueeze(0).to(device)
                outputs = model(pv)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
                probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
                oof_probs[idx] = probs
    
    return run_cleanlab(labels, oof_probs, verbose=verbose)


def mine_hard_negatives(
    model: Any,
    dataset: Dataset,
    threshold: float = 0.3,
    top_n: int = 200,
    batch_size: int = 32,
    device: str = "cuda"
) -> list[dict[str, Any]]:
    """Find hard negative images where model predicts roadwork with high confidence.
    
    These are the hardest false positives - images labeled as negative
    but visually similar to roadwork.
    
    Args:
        model: Trained model in eval mode
        dataset: Dataset split with 'label' column
        threshold: Min probability to be considered hard negative
        top_n: Number of top samples to return
        batch_size: Inference batch size
        device: Device for inference
        
    Returns:
        List of hard negative dicts with indices and probabilities
        
    Example:
        >>> hard_negs = mine_hard_negatives(model, ds["train"], threshold=0.3)
        >>> # In retraining: oversample these 2-3x
    """
    import torch
    
    model.eval()
    model.to(device)
    
    hard_neg = []
    
    # Process in batches for efficiency
    from torch.utils.data import DataLoader
    
    # Simple dataset wrapper
    class SimpleDataset:
        def __init__(self, ds):
            self.ds = ds
        def __len__(self):
            return len(self.ds)
        def __getitem__(self, idx):
            sample = self.ds[idx]
            return sample["pixel_values"], sample["label"], idx
    
    loader = DataLoader(
        SimpleDataset(dataset),
        batch_size=batch_size,
        shuffle=False,
    )
    
    with torch.no_grad():
        for batch_pixels, batch_labels, batch_indices in loader:
            batch_pixels = batch_pixels.to(device)
            outputs = model(batch_pixels)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
            probs = torch.softmax(logits, dim=-1)
            
            # Check only negative-labeled images
            for i in range(len(batch_labels)):
                if batch_labels[i] == 0:  # Negative label
                    prob_roadwork = probs[i, 1].item()
                    if prob_roadwork > threshold:
                        hard_neg.append({
                            "idx": int(batch_indices[i]),
                            "prob_roadwork": prob_roadwork,
                        })
    
    # Sort by confidence descending
    hard_neg.sort(key=lambda x: x["prob_roadwork"], reverse=True)
    
    return hard_neg[:top_n]


def find_uncertain_samples(
    pred_probs: np.ndarray,
    threshold: float = 0.5,
    margin: float = 0.1
) -> list[dict[str, Any]]:
    """Find predictions within margin of the decision threshold.
    
    These are samples where the model is uncertain - good for active learning.
    
    Args:
        pred_probs: Predicted probabilities [N, 2] or [N] (positive class)
        threshold: Decision threshold
        margin: Uncertainty margin around threshold
        
    Returns:
        List of uncertain sample dicts
    """
    # Handle both 2D and 1D prob arrays
    if pred_probs.ndim == 2:
        probs = pred_probs[:, 1]  # Positive class prob
    else:
        probs = pred_probs
    
    uncertain = []
    for i, prob in enumerate(probs):
        if abs(prob - threshold) < margin:
            uncertain.append({
                "idx": i,
                "prob": float(prob),
                "distance_to_threshold": float(abs(prob - threshold)),
            })
    
    # Sort by distance to threshold (closest first)
    uncertain.sort(key=lambda x: x["distance_to_threshold"])
    
    return uncertain


def save_quality_report(
    output_dir: str | Path,
    exact_duplicates: Optional[list] = None,
    near_duplicates: Optional[list] = None,
    cross_split_leaks: Optional[list] = None,
    cleanlab_results: Optional[dict] = None,
    hard_negatives: Optional[list] = None,
    uncertain_samples: Optional[list] = None,
) -> Path:
    """Save all data quality reports to JSON files.
    
    Args:
        output_dir: Directory to save reports
        exact_duplicates: Results from find_exact_duplicates
        near_duplicates: Results from find_near_duplicates
        cross_split_leaks: Results from check_cross_split_leakage
        cleanlab_results: Results from run_cleanlab
        hard_negatives: Results from mine_hard_negatives
        uncertain_samples: Results from find_uncertain_samples
        
    Returns:
        Path to quality reports directory
    """
    output_dir = Path(output_dir) / "data_quality"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    files_saved = []
    
    if exact_duplicates is not None:
        path = output_dir / "exact_duplicates.json"
        with open(path, "w") as f:
            json.dump(exact_duplicates, f, indent=2)
        files_saved.append(path)
    
    if near_duplicates is not None:
        path = output_dir / "near_duplicates.json"
        with open(path, "w") as f:
            json.dump(near_duplicates, f, indent=2)
        files_saved.append(path)
    
    if cross_split_leaks is not None:
        path = output_dir / "cross_split_leakage.json"
        with open(path, "w") as f:
            json.dump(cross_split_leaks, f, indent=2)
        files_saved.append(path)
    
    if cleanlab_results is not None:
        path = output_dir / "label_issues.json"
        with open(path, "w") as f:
            json.dump(cleanlab_results, f, indent=2)
        files_saved.append(path)
    
    if hard_negatives is not None:
        path = output_dir / "hard_negatives.json"
        with open(path, "w") as f:
            json.dump(hard_negatives, f, indent=2)
        files_saved.append(path)
    
    if uncertain_samples is not None:
        path = output_dir / "uncertain_samples.json"
        with open(path, "w") as f:
            json.dump(uncertain_samples, f, indent=2)
        files_saved.append(path)
    
    print(f"Saved {len(files_saved)} quality reports to {output_dir}")
    return output_dir
