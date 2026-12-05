"""
Automated drift-triggered retraining and challenger-vs-production promotion.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.experiment_tracking.experiment_registry import PROMOTION_AUC_DELTA, ExperimentRegistry
from src.monitoring.alerting import AlertManager
from src.monitoring.data_drift import DataDriftDetector
from src.pipeline.colab_runner import ColabRunner
from src.pipeline.training_pipeline import TrainingPipeline
from src.utils.logging_config import get_logger

log = get_logger(__name__)


class RetrainingTrigger:
    """Evaluates data drift and triggers local or Colab Pro GPU retraining."""

    def __init__(
        self,
        drift_threshold: float = 0.05,
        auc_delta: float = PROMOTION_AUC_DELTA,
        backend: str = "local",
        alert_manager: AlertManager | None = None,
        registry: ExperimentRegistry | None = None,
    ) -> None:
        self.drift_threshold = drift_threshold
        self.auc_delta = auc_delta
        self.backend = backend
        self.detector = DataDriftDetector(drift_share_threshold=drift_threshold)
        self.alerts = alert_manager or AlertManager(drift_threshold=drift_threshold)
        self.registry = registry or ExperimentRegistry()

    def evaluate_and_trigger(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        model_type: str = "mlp",
        n_samples: int | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """
        Check drift between reference_data and current_data. If drift exceeds threshold,
        retrain challenger and promote if val_auc - prod_auc >= auc_delta.
        """
        drift_report = self.detector.detect(reference_data, current_data)
        drift_share = float(drift_report.get("drift_share", 0.0))
        should_retrain = bool(
            drift_report.get("dataset_drift") or drift_share > self.drift_threshold
        )

        if not should_retrain:
            log.info("Drift within acceptable bounds; retraining skipped", drift_share=drift_share)
            return {
                "retrain_triggered": False,
                "promoted": False,
                "drift_report": drift_report,
            }

        self.alerts.check_drift_alert(drift_report)
        if dry_run:
            return {
                "retrain_triggered": True,
                "dry_run": True,
                "backend": self.backend,
                "promoted": False,
                "drift_report": drift_report,
            }

        if self.backend == "colab":
            runner = ColabRunner()
            sessions = runner.list_sessions()
            return {
                "retrain_triggered": True,
                "backend": "colab",
                "promoted": False,
                "drift_report": drift_report,
                "colab_sessions": sessions.strip(),
            }

        pipeline = TrainingPipeline()
        prod_before = self.registry.get_production(model_type)
        prod_auc = float(prod_before.get("val_auc", 0.0)) if prod_before else 0.0

        result = pipeline.run(
            model_type=model_type, n_samples=n_samples, promote_to_production=False
        )
        new_auc = float(result.get("val_auc", 0.0))
        promoted = (prod_before is None) or ((new_auc - prod_auc) >= self.auc_delta)

        if promoted:
            self.registry.register_run(
                model_name=model_type,
                run_id=result["run_id"],
                metrics={"val_auc": new_auc, "test_auc": float(result.get("test_auc", 0.0))},
                model_uri=result.get("checkpoint_dir"),
                promote=True,
            )
            self.alerts.emit(
                severity="info",
                title=f"Promoted {model_type} after drift retraining",
                message=f"Val AUC improved from {prod_auc:.4f} to {new_auc:.4f}.",
            )

        return {
            "retrain_triggered": True,
            "backend": "local",
            "promoted": promoted,
            "previous_prod_auc": prod_auc,
            "new_val_auc": new_auc,
            "training_result": result,
            "drift_report": drift_report,
        }
