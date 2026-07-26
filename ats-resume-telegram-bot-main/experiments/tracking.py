import os
from typing import Dict, Any, Optional
from app.configs.settings import settings
from app.utils.logger import logger


class ExperimentTracker:
    """
    Experimentation & Logging Suite supporting Weights & Biases (W&B) and MLflow.
    Logs hyperparameters, training loss, evaluation metrics (BLEU, ROUGE, WER), latency, and VRAM.
    """

    def __init__(self, experiment_name: str = "multimodal-ats-research"):
        self.experiment_name = experiment_name
        self.wandb_run = None
        self.use_wandb = False
        self.use_mlflow = False

    def init_tracking(self, config: Dict[str, Any] = None):
        """
        Initialize W&B and MLflow session tracking if credentials / libraries present.
        """
        try:
            import wandb
            self.wandb_run = wandb.init(
                project=settings.WANDB_PROJECT,
                name=self.experiment_name,
                config=config or {}
            )
            self.use_wandb = True
            logger.info("Weights & Biases tracking initialized.")
        except Exception as e:
            logger.info(f"W&B tracking omitted ({e}). Logging locally.")

        try:
            import mlflow
            mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
            mlflow.set_experiment(self.experiment_name)
            self.use_mlflow = True
            logger.info("MLflow tracking initialized.")
        except Exception as e:
            logger.info(f"MLflow tracking omitted ({e}).")

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """
        Log dictionary of metrics to active tracking services.
        """
        logger.info(f"[Metrics Step {step}] {metrics}")

        if self.use_wandb and self.wandb_run is not None:
            import wandb
            wandb.log(metrics, step=step)

        if self.use_mlflow:
            import mlflow
            for key, val in metrics.items():
                if isinstance(val, (int, float)):
                    mlflow.log_metric(key, float(val), step=step)

    def finish(self):
        if self.use_wandb and self.wandb_run is not None:
            self.wandb_run.finish()
