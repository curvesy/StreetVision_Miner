"""
Dataset loading and preprocessing for roadwork classification.

This module handles:
    - Loading Natix dataset from HuggingFace Hub
    - Loading ZOD (Zenseact Open Dataset) from local directory
    - Creating reproducible train/val/test splits
    - Attaching metadata (source, domain type)
    - Lazy transform application via with_transform()

Design Principles:
    1. Lazy loading - transforms applied on-the-fly, no disk materialization
    2. Reproducibility - fixed seeds, saved split manifests
    3. Memory efficiency - use HuggingFace datasets memory mapping
    4. 3-way validation split to prevent data leakage
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset
from sklearn.model_selection import train_test_split

if TYPE_CHECKING:
    from ..config.base import TrainConfig


def load_natix_dataset(config: TrainConfig) -> DatasetDict:
    """Load and prepare the Natix roadwork dataset.

    This is the main entry point for dataset loading. It:
    1. Loads the Natix dataset from HuggingFace Hub
    2. Creates stratified train/val_model/val_calib/test splits
    3. Attaches source metadata
    4. Optionally merges ZOD into training set only

    Args:
        config: Training configuration with dataset parameters

    Returns:
        DatasetDict with splits: train, val_model, val_calib, test

    Example:
        >>> from roadwork_classifier.config import get_experiment
        >>> from roadwork_classifier.data import load_natix_dataset
        >>>
        >>> config = get_experiment("dinov3_lora_baseline")
        >>> ds = load_natix_dataset(config)
        >>> print(f"Train: {len(ds['train'])}, Test: {len(ds['test'])}")
    """
    # Load dataset — local imagefolder or HuggingFace Hub
    if getattr(config, "local_data_dir", None):
        print(f"Loading local dataset from {config.local_data_dir}")
        ds = load_dataset("imagefolder", data_dir=str(config.local_data_dir))
    else:
        ds = load_dataset(config.hf_dataset)

    # When test_split=0.0, merge all HF splits into one for max training data
    if config.test_split == 0.0 and "test" in ds and "val_model" not in ds:
        print("test_split=0.0: merging HF test split into train for max data")
        merged = concatenate_datasets([ds["train"], ds["test"]])
        ds = DatasetDict({"train": merged})

    # Attach source metadata BEFORE splitting so domain_type is available
    # for domain×label stratified splits (prevents val/test skew by domain)
    source = "zod" if getattr(config, "use_zod", False) else "natix"
    ds = attach_metadata(ds, source=source)

    # Create stratified splits using sklearn + .select() (no .map() = no pyarrow overflow)
    if "val_model" in ds and "val_calib" in ds and "test" in ds:
        pass
    elif "test" not in ds and "validation" not in ds:
        ds = create_stratified_splits(ds["train"], config)
    elif "validation" in ds and "test" not in ds:
        ds = _split_validation(ds, config)
    elif "test" in ds and "val_model" not in ds:
        ds = _split_train_with_test(ds, config)

    # Optionally merge ZOD into training only
    if config.use_zod:
        ds = _merge_zod(ds, config)

    # Save split manifest for reproducibility
    from .splits import save_split_manifest

    output_dir = Path(config.output_root) / config.run_name
    save_split_manifest(ds, str(output_dir))

    return ds


def normalize_labels(ds: DatasetDict) -> DatasetDict:
    """Normalize label column to integers 0/1.

    Handles various label formats:
    - String labels ("roadwork"/"negative")
    - Float labels (0.0/1.0)
    - Bool labels (True/False)
    - Already int (pass through)

    Args:
        ds: DatasetDict with 'label' column

    Returns:
        DatasetDict with normalized integer labels
    """

    def _normalize(example: dict) -> dict:
        label = example["label"]

        # Handle different types
        if isinstance(label, str):
            label_lower = label.lower().strip()
            if label_lower in ("roadwork", "positive", "1", "true", "yes"):
                example["label"] = 1
            elif label_lower in ("negative", "neg", "0", "false", "no", "none"):
                example["label"] = 0
            else:
                raise ValueError(f"Unknown string label: {label}")
        elif isinstance(label, bool):
            example["label"] = int(label)
        elif isinstance(label, (int, float)):
            example["label"] = int(label)
        else:
            raise ValueError(f"Unknown label type: {type(label)}")

        return example

    return ds.map(_normalize, writer_batch_size=100, desc="Normalizing labels")


def attach_metadata(ds: DatasetDict, source: str) -> DatasetDict:
    """Attach source and domain metadata to dataset.

    Args:
        ds: DatasetDict
        source: Source identifier ("natix" or "zod")

    Returns:
        DatasetDict with added 'source' and 'domain_type' columns
    """
    from .metadata import tag_domain

    def _attach(example: dict) -> dict:
        example["source"] = source
        domain_info = tag_domain(example)
        example.update(domain_info)
        return example

    # Use remove_columns=[] trick: only process non-image columns to avoid
    # decoding/rewriting large image blobs which causes offset overflow and slowness
    return ds.map(
        _attach,
        writer_batch_size=100,
        load_from_cache_file=False,
        desc=f"Attaching {source} metadata",
    )


def create_stratified_splits(dataset: Dataset, config: TrainConfig) -> DatasetDict:
    """Create 3-way stratified train/val_model/val_calib/test splits.

    Stratifies by domain×label when domain_type column is available,
    falling back to label-only if domain info is missing or has too few
    samples per combination.

    Uses sklearn + .select() to avoid pyarrow offset overflow.
    """
    total = len(dataset)
    labels = np.array(dataset["label"])
    indices = np.arange(total)
    holdout_size = config.val_model_split + config.val_calib_split + config.test_split

    # Build stratification key: domain×label if available, else label only
    if "domain_type" in dataset.features:
        domains = np.array(dataset["domain_type"])
        strat_key = np.array([f"{d}_{l}" for d, l in zip(domains, labels)])
        unique, counts = np.unique(strat_key, return_counts=True)
        min_count = counts.min()
        if min_count < 2:
            print(f"  Domain×label strat: {len(unique)} combos, min count={min_count} — falling back to label-only")
            strat_key = labels
        else:
            print(f"  Domain×label strat: {len(unique)} combos, min count={min_count}")
    else:
        strat_key = labels

    # Split: train vs holdout
    train_idx, holdout_idx = train_test_split(
        indices, test_size=holdout_size, stratify=strat_key, random_state=config.seed
    )

    # Split holdout: val_model vs (val_calib + test)
    holdout_labels = labels[holdout_idx]
    vct_ratio = (config.val_calib_split + config.test_split) / holdout_size
    vm_idx, vct_idx = train_test_split(
        holdout_idx, test_size=vct_ratio, stratify=holdout_labels, random_state=config.seed
    )

    # Split: val_calib vs test (skip when test_split=0.0)
    if config.test_split == 0.0:
        vc_idx = vct_idx
        test_idx = np.array([], dtype=int)
    else:
        vct_labels = labels[vct_idx]
        test_ratio = config.test_split / (config.val_calib_split + config.test_split)
        vc_idx, test_idx = train_test_split(
            vct_idx, test_size=test_ratio, stratify=vct_labels, random_state=config.seed
        )

    train_ds = dataset.select(train_idx)
    val_model_ds = dataset.select(vm_idx)
    val_calib_ds = dataset.select(vc_idx)
    test_ds = dataset.select(test_idx)

    print(f"Created splits:")
    print(f"  Train:      {len(train_ds):5d} ({len(train_ds) / total:.1%})")
    print(f"  Val Model:  {len(val_model_ds):5d} ({len(val_model_ds) / total:.1%})")
    print(f"  Val Calib:  {len(val_calib_ds):5d} ({len(val_calib_ds) / total:.1%})")
    print(f"  Test:       {len(test_ds):5d} ({len(test_ds) / total:.1%})")

    return DatasetDict(
        {
            "train": train_ds,
            "val_model": val_model_ds,
            "val_calib": val_calib_ds,
            "test": test_ds,
        }
    )


def _split_validation(ds: DatasetDict, config: TrainConfig) -> DatasetDict:
    """Split single validation into val_model/val_calib/test.

    Uses sklearn + .select() to avoid pyarrow offset overflow.
    """
    val_ds = ds["validation"]
    labels = np.array(val_ds["label"])
    indices = np.arange(len(val_ds))

    # val_model (50%) vs (val_calib + test) (50%)
    vm_idx, rest_idx = train_test_split(indices, test_size=0.5, stratify=labels, random_state=config.seed)

    # val_calib (50%) vs test (50%) of remaining
    rest_labels = labels[rest_idx]
    vc_idx, test_idx = train_test_split(rest_idx, test_size=0.5, stratify=rest_labels, random_state=config.seed)

    return DatasetDict(
        {
            "train": ds["train"],
            "val_model": val_ds.select(vm_idx),
            "val_calib": val_ds.select(vc_idx),
            "test": val_ds.select(test_idx),
        }
    )


def _split_train_with_test(ds: DatasetDict, config: TrainConfig) -> DatasetDict:
    """Split train into train/val_model/val_calib, keep existing test.

    Uses sklearn for stratified splitting + HF .select() to avoid
    rewriting the Arrow table (which causes pyarrow offset overflow
    on datasets with large image columns).
    """
    train_ds = ds["train"]
    test_ds = ds["test"]
    labels = np.array(train_ds["label"])
    indices = np.arange(len(train_ds))

    # Split: train vs (val_model + val_calib)
    val_ratio = config.val_model_split + config.val_calib_split
    train_idx, val_idx = train_test_split(indices, test_size=val_ratio, stratify=labels, random_state=config.seed)

    # Split val into val_model and val_calib
    val_labels = labels[val_idx]
    calib_ratio = config.val_calib_split / (config.val_model_split + config.val_calib_split)
    vm_idx, vc_idx = train_test_split(val_idx, test_size=calib_ratio, stratify=val_labels, random_state=config.seed)

    new_train = train_ds.select(train_idx)
    val_model_ds = train_ds.select(vm_idx)
    val_calib_ds = train_ds.select(vc_idx)

    total = len(train_ds) + len(test_ds)
    print(f"Created splits (from train + existing test):")
    print(f"  Train:      {len(new_train):5d} ({len(new_train) / total:.1%})")
    print(f"  Val Model:  {len(val_model_ds):5d} ({len(val_model_ds) / total:.1%})")
    print(f"  Val Calib:  {len(val_calib_ds):5d} ({len(val_calib_ds) / total:.1%})")
    print(f"  Test:       {len(test_ds):5d} ({len(test_ds) / total:.1%})")

    return DatasetDict(
        {
            "train": new_train,
            "val_model": val_model_ds,
            "val_calib": val_calib_ds,
            "test": test_ds,
        }
    )


def _merge_zod(ds: DatasetDict, config: TrainConfig) -> DatasetDict:
    """Merge ZOD dataset into training split only.

    ZOD is loaded via imagefolder and merged into train ONLY.
    Val and test remain Natix-only for fair evaluation.

    Args:
        ds: DatasetDict with Natix data
        config: Configuration with zod_data_dir

    Returns:
        DatasetDict with ZOD merged into train
    """
    zod_path = Path(config.zod_data_dir)

    if not zod_path.exists():
        warnings.warn(
            f"ZOD data directory not found: {zod_path}. Skipping ZOD merge. Set use_zod=False to suppress this warning."
        )
        return ds

    # Load ZOD as imagefolder
    zod = load_dataset("imagefolder", data_dir=str(zod_path))

    # Normalize and attach metadata
    zod = normalize_labels(zod)
    zod = attach_metadata(zod, source="zod")

    # Merge into train only
    original_train_size = len(ds["train"])
    ds["train"] = concatenate_datasets([ds["train"], zod["train"]])

    print(f"Merged ZOD into training:")
    print(f"  Original train: {original_train_size}")
    print(f"  ZOD train:      {len(zod['train'])}")
    print(f"  Combined:       {len(ds['train'])}")

    return ds


def get_dataset_info(ds: DatasetDict) -> dict:
    """Get summary statistics about the dataset.

    Args:
        ds: DatasetDict

    Returns:
        Dictionary with statistics per split
    """
    info = {}

    for split_name, split_ds in ds.items():
        labels = split_ds["label"]
        label_counts = {}
        for label in set(labels):
            label_counts[str(label)] = labels.count(label)

        # Domain distribution
        if "domain_type" in split_ds.features:
            domains = split_ds["domain_type"]
            domain_counts = {}
            for domain in set(domains):
                domain_counts[domain] = domains.count(domain)
        else:
            domain_counts = {}

        info[split_name] = {
            "num_samples": len(split_ds),
            "label_counts": label_counts,
            "domain_counts": domain_counts,
        }

    return info
