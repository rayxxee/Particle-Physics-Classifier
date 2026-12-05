"""
Model loader: loads trained checkpoints, calibrators, ETL scaler, feature metadata,
registry state, reference sample, and benchmark artifacts from disk.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "1")

import joblib
import pandas as pd

from src.evaluation.calibration import ProbabilityCalibrator
from src.experiment_tracking.experiment_registry import ExperimentRegistry
from src.monitoring.prometheus_metrics import telemetry
from src.utils.logging_config import get_logger

log = get_logger(__name__)

MODEL_LOADERS = {
    "mlp": ("src.models.mlp.model", "MLPModel"),
    "xgboost": ("src.models.bdt.model", "BDTModel"),
    "lightgbm": ("src.models.bdt.model", "BDTModel"),
    "gnn": ("src.models.gnn.model", "GNNModel"),
    "transformer": ("src.models.transformer.model", "TransformerModel"),
    "normalizing_flow": ("src.models.normalizing_flow.model", "NormalizingFlowModel"),
}


class ModelLoader:
    """Loads and manages all trained models and serving artifacts."""

    def __init__(
        self,
        models_dir: str | Path = "models",
        eval_dir: str | Path = "eval_output",
    ) -> None:
        self.models_dir = Path(models_dir)
        self.eval_dir = Path(eval_dir)
        self.models: dict[str, Any] = {}
        self.calibrators: dict[str, ProbabilityCalibrator] = {}
        self.scaler: Any = None
        self.feature_metadata: dict[str, Any] = {}
        self.benchmark: dict[str, Any] = {}
        self.explainability_summary: dict[str, Any] = {}
        self.sample_events: dict[str, list[float]] = {}
        self.reference_df: pd.DataFrame | None = None
        self.registry: ExperimentRegistry | None = None
        self.default_model: str = "mlp"

    def load_all(self) -> None:
        """Load all available models and metadata from disk."""
        self.models.clear()
        self.calibrators.clear()

        scaler_path = self.models_dir / "scaler.joblib"
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)

        feat_meta_path = self.models_dir / "feature_metadata.json"
        if feat_meta_path.exists():
            self.feature_metadata = json.loads(feat_meta_path.read_text())

        ref_path = self.models_dir / "reference_sample.parquet"
        if ref_path.exists():
            self.reference_df = pd.read_parquet(ref_path)

        sample_path = self.models_dir / "sample_events.json"
        if sample_path.exists():
            self.sample_events = json.loads(sample_path.read_text())

        bench_path = self.eval_dir / "benchmark_leaderboard.json"
        if bench_path.exists():
            self.benchmark = json.loads(bench_path.read_text())

        exp_path = self.eval_dir / "explainability_summary.json"
        if exp_path.exists():
            self.explainability_summary = json.loads(exp_path.read_text())

        self.registry = ExperimentRegistry(registry_path=self.models_dir / "registry.json")

        for arch, (mod_path, cls_name) in MODEL_LOADERS.items():
            ckpt_dir = self.models_dir / arch
            if not ckpt_dir.exists():
                continue
            try:
                module = __import__(mod_path, fromlist=[cls_name])
                cls = getattr(module, cls_name)
                model = cls()
                model.load(ckpt_dir)
                self.models[arch] = model

                cal_path = ckpt_dir / "calibrator.joblib"
                if cal_path.exists():
                    self.calibrators[arch] = ProbabilityCalibrator.load(cal_path)

                log.info("Loaded model checkpoint", model=arch, path=str(ckpt_dir))
            except Exception as exc:
                log.warning("Failed to load model", model=arch, error=str(exc))

        # Populate Prometheus model AUC gauges and pick best production default
        board = self.benchmark.get("leaderboard", [])
        if board:
            for row in board:
                telemetry.set_model_auc(row["model"], float(row.get("roc_auc", 0.0)))
            for row in board:
                if row["model"] in self.models:
                    self.default_model = row["model"]
                    break
        elif self.models:
            self.default_model = next(iter(self.models.keys()))

        log.info(
            "ModelLoader ready",
            loaded_models=list(self.models.keys()),
            default_model=self.default_model,
        )

    def get_model(self, name: str | None = None) -> tuple[str, Any]:
        """Resolve requested model (or default) and return (resolved_name, model)."""
        target = name or self.default_model
        if target == "bdt" and "xgboost" in self.models:
            target = "xgboost"
        if target not in self.models:
            raise KeyError(
                f"Model {target!r} is not loaded. Available: {list(self.models.keys())}"
            )
        return target, self.models[target]
