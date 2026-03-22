"""
Configuration utilities for serialization and manipulation.

This module provides functions for:
    - Saving/loading configs to/from JSON
    - Converting between config formats
    - Config diff/comparison
    - Environment variable override
    - Command-line argument integration
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Optional, Union

from .base import TrainConfig


def save_config_to_json(
    config: TrainConfig,
    path: Union[str, Path],
    indent: int = 2,
    extra_metadata: Optional[dict[str, Any]] = None
) -> Path:
    """Save a configuration to JSON file.
    
    Saves the complete configuration including all default values,
    ensuring full reproducibility. Optionally includes extra metadata
    like git commit, timestamp, etc.
    
    Args:
        config: TrainConfig instance to save
        path: Output file path (will create directories if needed)
        indent: JSON indentation level
        extra_metadata: Additional fields to include in JSON
        
    Returns:
        Path object to saved file
        
    Example:
        >>> config = TrainConfig(run_name="my_exp")
        >>> save_config_to_json(
        ...     config,
        ...     "runs/my_exp/config.json",
        ...     extra_metadata={"git_commit": "abc123"}
        ... )
        PosixPath('runs/my_exp/config.json')
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to dict
    config_dict = config.to_dict()
    
    # Add metadata if provided
    if extra_metadata:
        config_dict["_metadata"] = extra_metadata
    
    # Add schema version for future compatibility
    config_dict["_schema_version"] = "1.0"
    
    # Write with nice formatting
    with open(path, "w") as f:
        json.dump(config_dict, f, indent=indent, sort_keys=True, default=str)
    
    return path


def load_config_from_json(path: Union[str, Path]) -> TrainConfig:
    """Load a configuration from JSON file.
    
    Args:
        path: Path to JSON config file
        
    Returns:
        TrainConfig instance
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If JSON is invalid or missing required fields
        
    Example:
        >>> config = load_config_from_json("runs/my_exp/config.json")
        >>> print(config.run_name)
        'my_exp'
    """
    path = Path(path)
    
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    
    with open(path, "r") as f:
        data = json.load(f)
    
    # Remove metadata fields
    data.pop("_metadata", None)
    data.pop("_schema_version", None)
    
    # Create config (validation happens in __post_init__)
    return TrainConfig.from_dict(data)


def config_to_flat_dict(
    config: TrainConfig,
    prefix: str = "",
    separator: str = "."
) -> dict[str, Any]:
    """Convert nested config to flat dictionary.
    
    Useful for logging to experiment tracking systems (W&B, MLflow)
    that prefer flat structures.
    
    Args:
        config: TrainConfig instance
        prefix: Prefix for all keys
        separator: Key separator (default: '.')
        
    Returns:
        Flat dictionary with dotted keys
        
    Example:
        >>> config = TrainConfig(run_name="test")
        >>> flat = config_to_flat_dict(config)
        >>> flat["model.name"]
        'facebook/dinov3-vitl16-pretrain-lvd1689m'
    """
    result = {}
    nested = config.to_dict()
    
    def _flatten(d: dict[str, Any], parent_key: str = "") -> None:
        for key, value in d.items():
            new_key = f"{parent_key}{separator}{key}" if parent_key else key
            if isinstance(value, dict):
                _flatten(value, new_key)
            else:
                result[new_key] = value
    
    _flatten(nested)
    return result


def config_diff(
    config1: TrainConfig,
    config2: TrainConfig,
    ignore_fields: Optional[set[str]] = None
) -> dict[str, tuple[Any, Any]]:
    """Compare two configurations and find differences.
    
    Args:
        config1: First config
        config2: Second config
        ignore_fields: Set of field names to ignore in comparison
        
    Returns:
        Dictionary of {field_name: (value1, value2)} for differing fields
        
    Example:
        >>> c1 = TrainConfig(lora_r=8)
        >>> c2 = TrainConfig(lora_r=16)
        >>> config_diff(c1, c2)
        {'lora_r': (8, 16)}
    """
    ignore_fields = ignore_fields or set()
    
    dict1 = config1.to_dict()
    dict2 = config2.to_dict()
    
    differences = {}
    all_keys = set(dict1.keys()) | set(dict2.keys())
    
    for key in all_keys:
        if key in ignore_fields:
            continue
        
        val1 = dict1.get(key)
        val2 = dict2.get(key)
        
        if val1 != val2:
            differences[key] = (val1, val2)
    
    return differences


def merge_configs(
    base: TrainConfig,
    overrides: dict[str, Any],
    strict: bool = True
) -> TrainConfig:
    """Create new config by applying overrides to base.
    
    Args:
        base: Base configuration
        overrides: Dictionary of field overrides
        strict: If True, raise error on unknown fields
        
    Returns:
        New TrainConfig with overrides applied
        
    Example:
        >>> base = TrainConfig(run_name="baseline")
        >>> new = merge_configs(base, {"lora_r": 16, "epochs_peft": 50})
        >>> new.lora_r
        16
    """
    config_dict = base.to_dict()
    
    if strict:
        # Validate all override keys exist
        valid_keys = set(config_dict.keys())
        unknown = set(overrides.keys()) - valid_keys
        if unknown:
            raise ValueError(
                f"Unknown config fields: {sorted(unknown)}. "
                f"Valid fields: {sorted(valid_keys)}"
            )
    
    config_dict.update(overrides)
    return TrainConfig.from_dict(config_dict)


def override_from_env(config: TrainConfig, prefix: str = "RW_") -> TrainConfig:
    """Override config values from environment variables.
    
    Environment variables are parsed as JSON for type safety.
    
    Args:
        config: Base configuration
        prefix: Environment variable prefix (default: RW_)
        
    Returns:
        New TrainConfig with env overrides applied
        
    Example:
        >>> import os
        >>> os.environ["RW_LORA_R"] = "16"
        >>> os.environ["RW_LEARNING_RATE"] = "2e-5"
        >>> 
        >>> base = TrainConfig()
        >>> overridden = override_from_env(base)
        >>> overridden.lora_r
        16
    """
    overrides = {}
    
    for field_name in config.to_dict().keys():
        env_var = f"{prefix}{field_name.upper()}"
        if env_var in os.environ:
            value_str = os.environ[env_var]
            try:
                # Try JSON parsing for type safety
                value = json.loads(value_str)
            except json.JSONDecodeError:
                # Fall back to string
                value = value_str
            overrides[field_name] = value
    
    if overrides:
        return merge_configs(config, overrides)
    return config


def create_config_summary(config: TrainConfig) -> str:
    """Create a human-readable summary of the configuration.
    
    Args:
        config: TrainConfig instance
        
    Returns:
        Multi-line string summary
        
    Example:
        >>> config = TrainConfig(run_name="test")
        >>> print(create_config_summary(config))
        Configuration Summary
        =====================
        Run Name: test
        Model: facebook/dinov3-vitl16-pretrain-lvd1689m
        ...
    """
    lines = [
        "Configuration Summary",
        "=" * 50,
        f"Run Name:          {config.run_name}",
        f"Model:             {config.model_name}",
        f"Backbone Type:     {config.backbone_type}",
        f"Adapter:           {config.adapter_method}",
        f"Image Size:        {config.image_size}x{config.image_size}",
        "",
        "Training:",
        f"  Epochs (PEFT):   {config.epochs_peft}",
        f"  Epochs (Partial): {config.epochs_partial}",
        f"  Total Epochs:    {config.total_epochs()}",
        f"  Batch Size:      {config.batch_size}",
        f"  Effective Batch: {config.effective_batch_size()}",
        f"  Learning Rate:   {config.lr_peft:.2e}",
        "",
        "LoRA (if PEFT):",
    ]
    
    if config.is_peft():
        lines.extend([
            f"  Rank (r):        {config.lora_r}",
            f"  Alpha:           {config.lora_alpha}",
            f"  Scaling:         {config.get_lora_scaling():.2f}",
            f"  Dropout:         {config.lora_dropout}",
        ])
    else:
        lines.append("  (Not using PEFT)")
    
    lines.extend([
        "",
        "Optimization:",
        f"  Loss:            {config.loss_type}",
        f"  Mixing:          {config.mixing_mode}",
        f"  EMA:             {config.use_ema} (decay={config.ema_decay})",
        f"  Soup:            {config.soup_strategy}",
        "",
        "Evaluation:",
        f"  Calibration:     {config.use_calibration}",
        f"  TTA Eval:        {config.tta_eval}",
        f"  TTA Infer:       {config.tta_infer}",
        "",
        "Output:",
        f"  Directory:       {config.get_output_dir()}",
    ])
    
    return "\n".join(lines)


def validate_config_combination(config: TrainConfig) -> list[str]:
    """Validate that config field combinations are sensible.
    
    This performs cross-field validation that can't be done in __post_init__
    because it requires understanding relationships between fields.
    
    Args:
        config: TrainConfig to validate
        
    Returns:
        List of warning messages (empty if no issues)
        
    Example:
        >>> config = TrainConfig(
        ...     adapter_method="none",
        ...     lora_r=8  # Won't be used
        ... )
        >>> validate_config_combination(config)
        ['lora_r=8 but adapter_method=none - lora_r will be ignored']
    """
    warnings = []
    
    # Check for ignored LoRA settings
    if not config.is_peft():
        lora_fields = ["lora_r", "lora_alpha", "lora_dropout", "target_modules"]
        for field_name in lora_fields:
            default_value = getattr(TrainConfig(), field_name)
            current_value = getattr(config, field_name)
            if current_value != default_value:
                warnings.append(
                    f"{field_name}={current_value} but adapter_method='none' - "
                    f"this setting will be ignored"
                )
    
    # Check for partial unfreeze without PEFT
    if config.epochs_partial > 0 and not config.is_peft():
        warnings.append(
            "epochs_partial > 0 but adapter_method='none' - "
            "partial unfreeze is intended for PEFT models"
        )
    
    # Check for TTA without calibration
    if config.tta_infer == "auto" and not config.use_calibration:
        warnings.append(
            "tta_infer='auto' but use_calibration=False - "
            "auto TTA requires calibrator for uncertainty estimation"
        )
    
    # Check for calibration method consistency
    if config.calibration_method != "none" and not config.use_calibration:
        warnings.append(
            f"calibration_method='{config.calibration_method}' but "
            f"use_calibration=False - calibration will not be performed"
        )
    
    # Check for soup without saving checkpoints
    if config.soup_strategy != "none" and config.save_top_k < 2:
        warnings.append(
            f"soup_strategy='{config.soup_strategy}' but save_top_k={config.save_top_k} "
            f"- need at least 2 checkpoints for soup"
        )
    
    # Check ZOD usage
    if config.use_zod and not config.zod_data_dir:
        warnings.append(
            "use_zod=True but zod_data_dir is empty - ZOD will not be loaded"
        )
    
    return warnings


def estimate_memory_usage(config: TrainConfig) -> dict[str, str]:
    """Estimate memory requirements for a configuration.
    
    Provides rough estimates for VRAM usage. Actual usage varies
    based on implementation details and GPU architecture.
    
    Args:
        config: TrainConfig instance
        
    Returns:
        Dictionary with memory estimates in GB
        
    Example:
        >>> config = TrainConfig()
        >>> estimate_memory_usage(config)
        {'training': '~14GB', 'inference': '~4GB'}
    """
    # Base estimates by model (very approximate)
    base_memory = {
        "dinov3": {"l16": 12, "b16": 6, "g14": 32},
        "cradiov4": {"h": 40, "l": 20},
    }
    
    # Determine model variant
    model_key = config.model_name.lower()
    backbone = config.backbone_type
    
    variant = None
    for v in ["l16", "b16", "g14", "h", "l"]:
        if v in model_key:
            variant = v
            break
    
    # Get base memory
    if backbone in base_memory and variant in base_memory[backbone]:
        base = base_memory[backbone][variant]
    else:
        base = 16  # Default estimate
    
    # Adjust for PEFT (saves memory during training)
    if config.is_peft():
        train_memory = base * 0.6  # PEFT uses less memory
    else:
        train_memory = base
    
    # Adjust for batch size
    batch_multiplier = config.batch_size / 16  # Normalize to batch 16
    train_memory *= max(0.5, min(2.0, batch_multiplier))
    
    # Adjust for gradient checkpointing
    if config.gradient_checkpointing:
        train_memory *= 0.7
    
    # Inference uses much less
    infer_memory = base * 0.3
    
    return {
        "training": f"~{int(train_memory)}GB",
        "inference": f"~{int(infer_memory)}GB",
        "base_model": f"~{base}GB",
    }
