"""
Experiment artifact export.

Comprehensive export of:
- All metrics (val, test, calibration)
- Configuration snapshots
- Error summaries
- Model checkpoints list
- Version information

2026 features:
- Structured JSON export for MLflow/WandB integration
- Artifact manifest for reproducibility
- Experiment comparison utilities
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
from datetime import datetime
from dataclasses import asdict

import numpy as np


def save_run_artifacts(
    run_dir: Union[str, Path],
    config: Optional[Any] = None,
    val_metrics: Optional[Dict] = None,
    test_metrics: Optional[Dict] = None,
    calibration_metrics: Optional[Dict] = None,
    error_summary: Optional[Dict] = None,
    split_manifest: Optional[Dict] = None,
    **extra_artifacts,
) -> Dict[str, Path]:
    """Save all artifacts for a training run.
    
    Args:
        run_dir: Run directory
        config: Training configuration
        val_metrics: Validation metrics
        test_metrics: Test metrics
        calibration_metrics: Calibration metrics
        error_summary: Error analysis summary
        split_manifest: Data split information
        **extra_artifacts: Additional artifacts to save
        
    Returns:
        Dictionary mapping artifact names to file paths
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    
    saved = {}
    
    # Configuration
    if config is not None:
        if hasattr(config, '__dataclass_fields__'):
            config_dict = asdict(config) if hasattr(config, '__dataclass__') else vars(config)
        else:
            config_dict = config
        
        path = run_dir / "config_resolved.json"
        with open(path, "w") as f:
            json.dump(config_dict, f, indent=2)
        saved["config"] = path
    
    # Metrics
    if val_metrics is not None:
        path = run_dir / "val_metrics.json"
        with open(path, "w") as f:
            json.dump(val_metrics, f, indent=2)
        saved["val_metrics"] = path
    
    if test_metrics is not None:
        path = run_dir / "test_metrics.json"
        with open(path, "w") as f:
            json.dump(test_metrics, f, indent=2)
        saved["test_metrics"] = path
    
    if calibration_metrics is not None:
        path = run_dir / "calibration_metrics.json"
        with open(path, "w") as f:
            json.dump(calibration_metrics, f, indent=2)
        saved["calibration_metrics"] = path
    
    # Error summary
    if error_summary is not None:
        path = run_dir / "error_summary.json"
        with open(path, "w") as f:
            json.dump(error_summary, f, indent=2)
        saved["error_summary"] = path
    
    # Split manifest
    if split_manifest is not None:
        path = run_dir / "split_manifest.json"
        with open(path, "w") as f:
            json.dump(split_manifest, f, indent=2)
        saved["split_manifest"] = path
    
    # Extra artifacts
    for name, data in extra_artifacts.items():
        path = run_dir / f"{name}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        saved[name] = path
    
    # Create artifact manifest
    manifest = {
        "run_dir": str(run_dir),
        "created_at": datetime.now().isoformat(),
        "artifacts": {k: str(v) for k, v in saved.items()},
    }
    
    manifest_path = run_dir / "artifact_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    saved["manifest"] = manifest_path
    
    return saved


def export_experiment_summary(
    run_dirs: List[Path],
    output_path: Union[str, Path],
    include_configs: bool = False,
):
    """Export summary of multiple experiments.
    
    Args:
        run_dirs: List of run directories
        output_path: Output JSON file
        include_configs: Whether to include full configs
    """
    output_path = Path(output_path)
    
    experiments = []
    
    for run_dir in run_dirs:
        exp = {
            "run_name": run_dir.name,
            "run_dir": str(run_dir),
        }
        
        # Load config
        config_path = run_dir / "config_resolved.json"
        if config_path.exists():
            with open(config_path) as f:
                config = json.load(f)
            exp["model_name"] = config.get("model_name", "N/A")
            exp["backbone_type"] = config.get("backbone_type", "N/A")
            exp["adapter_method"] = config.get("adapter_method", "N/A")
            
            if include_configs:
                exp["config"] = config
        
        # Load test metrics
        test_metrics_path = run_dir / "test_metrics.json"
        if test_metrics_path.exists():
            with open(test_metrics_path) as f:
                metrics = json.load(f)
            
            exp["metrics"] = {
                "accuracy": metrics.get("eval_accuracy"),
                "balanced_accuracy": metrics.get("eval_balanced_accuracy"),
                "mcc": metrics.get("eval_mcc"),
                "f1": metrics.get("eval_f1"),
                "precision": metrics.get("eval_precision"),
                "recall": metrics.get("eval_recall"),
                "auroc": metrics.get("eval_auroc"),
            }
        
        experiments.append(exp)
    
    # Sort by balanced accuracy
    experiments.sort(
        key=lambda x: x.get("metrics", {}).get("balanced_accuracy", 0),
        reverse=True,
    )
    
    summary = {
        "experiments": experiments,
        "best_run": experiments[0]["run_name"] if experiments else None,
        "count": len(experiments),
    }
    
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    return output_path


def export_mlflow_format(
    run_dir: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Export run in MLflow format for easy import.
    
    Args:
        run_dir: Run directory
        output_path: Output file (default: mlflow_export.json)
        
    Returns:
        Path to exported file
    """
    run_dir = Path(run_dir)
    
    if output_path is None:
        output_path = run_dir / "mlflow_export.json"
    else:
        output_path = Path(output_path)
    
    export = {
        "run_name": run_dir.name,
        "params": {},
        "metrics": {},
        "artifacts": [],
    }
    
    # Load config as params
    config_path = run_dir / "config_resolved.json"
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        
        # Flatten config for MLflow params
        for key, value in config.items():
            if isinstance(value, (str, int, float, bool)):
                export["params"][key] = str(value)
    
    # Load metrics
    for metrics_file in ["val_metrics.json", "test_metrics.json"]:
        path = run_dir / metrics_file
        if path.exists():
            with open(path) as f:
                metrics = json.load(f)
            
            prefix = "val_" if "val_" in metrics_file else "test_"
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    export["metrics"][f"{prefix}{key}"] = value
    
    # List artifacts
    for artifact in run_dir.glob("*.json"):
        export["artifacts"].append(artifact.name)
    
    for artifact in run_dir.glob("*.pkl"):
        export["artifacts"].append(artifact.name)
    
    # Save
    with open(output_path, "w") as f:
        json.dump(export, f, indent=2)
    
    return output_path


def create_checkpoint_manifest(
    run_dir: Union[str, Path],
) -> Dict:
    """Create manifest of all checkpoints in a run.
    
    Args:
        run_dir: Run directory
        
    Returns:
        Manifest dictionary
    """
    run_dir = Path(run_dir)
    
    checkpoints = []
    
    for ckpt_dir in sorted(run_dir.glob("checkpoint-*")):
        ckpt_num = int(ckpt_dir.name.split("-")[1])
        
        info = {
            "number": ckpt_num,
            "path": str(ckpt_dir),
        }
        
        # Check for files
        info["has_adapter"] = (ckpt_dir / "backbone_adapter").exists()
        info["has_head"] = (ckpt_dir / "classifier_head.pt").exists()
        
        checkpoints.append(info)
    
    manifest = {
        "run_dir": str(run_dir),
        "checkpoint_count": len(checkpoints),
        "checkpoints": checkpoints,
        "best_checkpoint": checkpoints[-1] if checkpoints else None,
    }
    
    # Save manifest
    manifest_path = run_dir / "checkpoint_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    
    return manifest


def export_for_deployment(
    run_dir: Union[str, Path],
    output_dir: Union[str, Path],
    include_calibrator: bool = True,
) -> Path:
    """Export minimal artifacts needed for deployment.
    
    Creates a lightweight package with only what's needed for inference.
    
    Args:
        run_dir: Source run directory
        output_dir: Output directory for deployment package
        include_calibrator: Whether to include calibrator
        
    Returns:
        Path to deployment directory
    """
    run_dir = Path(run_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy config
    import shutil
    shutil.copy(run_dir / "config_resolved.json", output_dir / "config.json")
    
    # Copy model weights (best or soup)
    source_model = run_dir / "soup" if (run_dir / "soup").exists() else run_dir / "stage1_best"
    shutil.copytree(source_model, output_dir / "model", dirs_exist_ok=True)
    
    # Copy threshold
    shutil.copy(run_dir / "threshold.json", output_dir / "threshold.json")
    
    # Copy calibrator if requested
    if include_calibrator and (run_dir / "calibrator.pkl").exists():
        shutil.copy(run_dir / "calibrator.pkl", output_dir / "calibrator.pkl")
    
    # Copy calibration policy
    if (run_dir / "calibration_policy.json").exists():
        shutil.copy(run_dir / "calibration_policy.json", output_dir / "calibration_policy.json")
    
    # Create deployment info
    info = {
        "source_run": str(run_dir),
        "exported_at": datetime.now().isoformat(),
        "files": [str(p.name) for p in output_dir.glob("*")],
    }
    
    with open(output_dir / "deployment_info.json", "w") as f:
        json.dump(info, f, indent=2)
    
    return output_dir
