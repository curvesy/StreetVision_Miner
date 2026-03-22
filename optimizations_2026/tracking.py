"""Unified W&B + MLflow Tracking (2026 Best Practice)

W&B: Real-time monitoring, experiment comparison
MLflow: Model registry, deployment
"""

from pathlib import Path
from typing import Dict, Any, Optional
from loguru import logger

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    wandb = None
    HAS_WANDB = False

try:
    import mlflow
    import mlflow.pytorch
    HAS_MLFLOW = True
except ImportError:
    mlflow = None
    HAS_MLFLOW = False


class WandBMLflowLogger:
    """Unified logger for W&B + MLflow."""

    def __init__(
        self,
        project: str,
        experiment_name: str,
        run_name: str,
        config: Dict[str, Any],
        tags: Optional[Dict[str, str]] = None,
        wandb_entity: Optional[str] = None,
        mlflow_uri: str = "http://localhost:5000",
        enabled: bool = True,
    ):
        """Initialize W&B and MLflow logging.

        Args:
            project: W&B project name
            experiment_name: MLflow experiment name
            run_name: Run name for both
            config: Hyperparameters dict
            tags: Tags dict
            wandb_entity: W&B entity/team
            mlflow_uri: MLflow tracking URI
            enabled: Enable/disable logging
        """
        self.enabled = enabled

        if not self.enabled:
            logger.info("Logging disabled")
            self.wandb_run = None
            self.mlflow_run = None
            return

        # Initialize W&B
        if HAS_WANDB:
            try:
                self.wandb_run = wandb.init(
                    project=project,
                    entity=wandb_entity,
                    name=run_name,
                    config=config,
                    tags=list(tags.values()) if isinstance(tags, dict) else (tags if tags else None),
                    reinit=True,
                )
                # Define custom metrics so W&B auto-tracks best values in the runs table
                # and allows epoch as a custom x-axis in charts
                wandb.define_metric("epoch")
                for phase in ("phase1", "phase2", "phase3"):
                    wandb.define_metric(f"{phase}/val_mcc",   summary="max",  step_metric="epoch")
                    wandb.define_metric(f"{phase}/val_acc",   summary="max",  step_metric="epoch")
                    wandb.define_metric(f"{phase}/train_mcc", summary="max",  step_metric="epoch")
                    wandb.define_metric(f"{phase}/train_loss", summary="min", step_metric="epoch")
                    wandb.define_metric(f"{phase}/lr",        summary="last", step_metric="epoch")
                logger.info(f"✓ W&B initialized: {self.wandb_run.get_url()}")
            except Exception as e:
                logger.warning(f"⚠️  W&B init failed: {e}")
                self.wandb_run = None
        else:
            logger.warning("⚠️  wandb not installed, skipping W&B logging")
            self.wandb_run = None

        # Initialize MLflow
        try:
            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment(experiment_name)
            self.mlflow_run = mlflow.start_run(run_name=run_name)

            # Log params
            mlflow.log_params(config)
            if tags:
                mlflow.set_tags(tags if isinstance(tags, dict) else {t: t for t in tags})

            logger.info(f"✓ MLflow initialized: {mlflow_uri}")
        except Exception as e:
            logger.warning(f"⚠️  MLflow init failed: {e}")
            self.mlflow_run = None

    def log(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log metrics to both W&B and MLflow.

        Args:
            metrics: Dict of metric_name: value
            step: Step number (epoch or iteration)
        """
        if not self.enabled:
            return

        # Log to W&B
        if self.wandb_run:
            try:
                wandb.log(metrics, step=step)
            except Exception as e:
                logger.warning(f"W&B logging failed: {e}")

        # Log to MLflow
        if self.mlflow_run:
            try:
                mlflow.log_metrics(metrics, step=step)
            except Exception as e:
                logger.warning(f"MLflow logging failed: {e}")

    def log_model(
        self,
        model: Any,
        model_path: str,
        artifact_name: str = "model",
        aliases: Optional[list] = None,
    ):
        """Log model to both W&B and MLflow.

        Args:
            model: PyTorch model
            model_path: Path to saved .pth file
            artifact_name: Artifact name
            aliases: Aliases for W&B artifact
        """
        if not self.enabled:
            return

        # Log to W&B
        if self.wandb_run:
            try:
                artifact = wandb.Artifact(artifact_name, type="model")
                artifact.add_file(model_path)
                wandb.log_artifact(artifact, aliases=aliases or ["latest"])
                logger.info(f"✓ Model logged to W&B: {artifact_name}")
            except Exception as e:
                logger.warning(f"W&B model logging failed: {e}")

        # Log to MLflow
        if self.mlflow_run:
            try:
                mlflow.pytorch.log_model(model, artifact_name)
                mlflow.log_artifact(model_path)
                logger.info(f"✓ Model logged to MLflow: {artifact_name}")
            except Exception as e:
                logger.warning(f"MLflow model logging failed: {e}")

    def watch_model(self, model, log_freq: int = 100):
        """Watch model gradients (W&B only).

        Args:
            model: PyTorch model
            log_freq: Logging frequency
        """
        if self.enabled and self.wandb_run:
            try:
                wandb.watch(model, log="all", log_freq=log_freq)
                logger.info("✓ W&B watching model gradients")
            except Exception as e:
                logger.warning(f"W&B watch failed: {e}")

    def log_summary(self, metrics: Dict[str, float]):
        """Pin final summary values to the W&B run summary panel and MLflow.

        Use this at the end of training for best_mcc, best_acc, etc.
        These appear in the W&B runs table as sortable columns.

        Args:
            metrics: Dict of metric_name: value to pin as summary
        """
        if not self.enabled:
            return

        if self.wandb_run:
            try:
                for k, v in metrics.items():
                    self.wandb_run.summary[k] = v
                logger.info(f"✓ W&B summary updated: {list(metrics.keys())}")
            except Exception as e:
                logger.warning(f"W&B summary failed: {e}")

        if self.mlflow_run:
            try:
                mlflow.log_metrics({f"summary/{k}": v for k, v in metrics.items()})
            except Exception as e:
                logger.warning(f"MLflow summary failed: {e}")

    def log_confusion_matrix(self, y_true, y_pred, labels=None, step: Optional[int] = None):
        """Log confusion matrix to W&B (as interactive plot) and MLflow (as JSON metric).

        Args:
            y_true: Ground truth labels (list or numpy array)
            y_pred: Predicted labels (list or numpy array)
            labels: Class names, e.g. ["negative", "positive"]
            step: Step number for MLflow
        """
        if not self.enabled:
            return

        if self.wandb_run:
            try:
                wandb.log({
                    "confusion_matrix": wandb.plot.confusion_matrix(
                        probs=None,
                        y_true=list(y_true),
                        preds=list(y_pred),
                        class_names=labels or ["0", "1"],
                    )
                })
            except Exception as e:
                logger.warning(f"W&B confusion matrix failed: {e}")

        if self.mlflow_run:
            try:
                from sklearn.metrics import confusion_matrix as sk_cm
                import json
                cm = sk_cm(y_true, y_pred).tolist()
                mlflow.log_text(json.dumps(cm), artifact_file="confusion_matrix.json")
            except Exception as e:
                logger.warning(f"MLflow confusion matrix failed: {e}")

    def finish(self):
        """Finish both W&B and MLflow runs."""
        if not self.enabled:
            return

        if self.wandb_run:
            try:
                wandb.finish()
                logger.info("✓ W&B run finished")
            except Exception as e:
                logger.warning(f"W&B finish failed: {e}")

        if self.mlflow_run:
            try:
                mlflow.end_run()
                logger.info("✓ MLflow run finished")
            except Exception as e:
                logger.warning(f"MLflow finish failed: {e}")

    @property
    def wandb_url(self) -> Optional[str]:
        """Get W&B run URL."""
        if self.wandb_run:
            return self.wandb_run.get_url()
        return None

    @property
    def mlflow_run_id(self) -> Optional[str]:
        """Get MLflow run ID."""
        if self.mlflow_run:
            return self.mlflow_run.info.run_id
        return None
