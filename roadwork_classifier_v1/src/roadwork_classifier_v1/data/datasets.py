"""Dataset loading for v1."""

from __future__ import annotations

import os
from pathlib import Path

from roadwork_classifier_v1.config.schema import DataConfig
from roadwork_classifier_v1.data.metadata import tag_domain
from roadwork_classifier_v1.data.samples import attach_transforms
from roadwork_classifier_v1.data.splits import create_stratified_splits, save_split_manifest


def load_dataset_dict(config: DataConfig, output_dir: Path | None = None, seed: int = 42):
    """Load NATIX/local manifest data and return canonical splits."""
    from datasets import DatasetDict, load_dataset

    if config.manifest_path:
        path = Path(os.path.expandvars(config.manifest_path)).expanduser()
        if path.suffix == ".jsonl":
            ds = load_dataset("json", data_files=str(path))["train"]
        elif path.suffix == ".json":
            ds = load_dataset("json", data_files=str(path))["train"]
        else:
            raise ValueError(f"Unsupported manifest file: {path}")
        ds = _resolve_manifest_image_paths(ds, path.parent, config.image_column)
        dsd = create_stratified_splits(ds, config, seed=seed)
    else:
        loaded = load_dataset(config.dataset_name)
        if isinstance(loaded, DatasetDict) and {"train", "val_model", "val_calib", "test"} <= set(loaded.keys()):
            dsd = loaded
        elif "train" in loaded:
            dsd = create_stratified_splits(loaded["train"], config, seed=seed)
        else:
            raise ValueError(f"Dataset {config.dataset_name} has no train split")

    dsd = dsd.map(_attach_domain, desc="Tagging domains")
    if output_dir is not None:
        save_split_manifest(dsd, output_dir)
    return dsd


def _attach_domain(example: dict) -> dict:
    if "domain_type" not in example:
        example.update(tag_domain(example))
    return example


def load_dataset_with_transforms(
    config: DataConfig,
    train_transform,
    eval_transform,
    output_dir: Path | None = None,
    seed: int = 42,
):
    ds = load_dataset_dict(config, output_dir=output_dir, seed=seed)
    return attach_transforms(ds, train_transform, eval_transform, config.image_column, config.label_column)


def _resolve_manifest_image_paths(dataset, root: Path, image_column: str):
    if image_column not in dataset.column_names:
        return dataset

    def _resolve(example: dict) -> dict:
        path = Path(example[image_column])
        if not path.is_absolute():
            example[image_column] = str((root / path).resolve())
        return example

    return dataset.map(_resolve, desc="Resolving manifest image paths")
