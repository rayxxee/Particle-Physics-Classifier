"""
End-to-end training pipeline: ingest -> features -> train -> evaluate -> calibrate -> log.

Main entry point for training one or all model architectures.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "1")

import joblib
import numpy as np
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score

from src.evaluation.benchmark import ModelBenchmark
from src.evaluation.calibration import ProbabilityCalibrator, evaluate_calibration
from src.evaluation.evaluation_pipeline import EvaluationConfig, EvaluationPipeline
from src.experiment_tracking.experiment_registry import ExperimentRegistry
from src.experiment_tracking.mlflow_logger import MLflowLogger
from src.features.feature_store import FeatureConfig, FeatureStore
from src.ingestion.etl_pipeline import ETLConfig, ETLPipeline
from src.models.mlp.config import MLPConfig
from src.models.mlp.model import MLPModel
from src.utils.logging_config import configure_logging, get_logger

log = get_logger(__name__)

ALL_ARCHITECTURES = ["mlp", "xgboost", "lightgbm", "gnn", "transformer", "normalizing_flow"]


class TrainingPipeline:
    """
    Orchestrates the full training workflow for a given model architecture.
    """

    def __init__(
        self,
        system_config_path: str | Path = "configs/system.yaml",
    ) -> None:
        self.system_config_path = Path(system_config_path)
        if self.system_config_path.exists():
            self.cfg = OmegaConf.load(self.system_config_path)
        else:
            self.cfg = OmegaConf.create({})
            log.warning("System config not found, using defaults", path=str(system_config_path))

        mlflow_cfg = OmegaConf.select(self.cfg, "mlflow", default={})
        self.logger = MLflowLogger(
            experiment_name=OmegaConf.select(
                mlflow_cfg, "experiment_name", default="particle_physics_classifier"
            ),
            tracking_uri=OmegaConf.select(mlflow_cfg, "tracking_uri", default=None),
        )
        self.registry = ExperimentRegistry()

    @classmethod
    def from_config(cls, config_path: str | Path = "configs/system.yaml") -> TrainingPipeline:
        return cls(system_config_path=config_path)

    def _prepare_data(
        self,
        n_samples: int | None = None,
        force_etl: bool = False,
        force_features: bool = False,
    ) -> tuple[Any, FeatureStore, Any, Any, Any, Any, Any, Any, list[str]]:
        etl_config = ETLConfig.from_omegaconf(self.cfg)
        if n_samples is not None:
            etl_config.n_samples = n_samples
        splits = ETLPipeline(etl_config).run(force=force_etl)

        feature_config = FeatureConfig(
            include_low_level=True,
            include_dataset_hl=True,
            include_derived_hl=True,
        )
        store = FeatureStore(feature_config)
        store.build(splits, force=force_features)

        X_train, y_train = store.load("train")
        X_val, y_val = store.load("val")
        X_test, y_test = store.load("test")
        feature_names = store.feature_names()

        models_dir = Path(OmegaConf.select(self.cfg, "paths.models_dir", default="models"))
        models_dir.mkdir(parents=True, exist_ok=True)
        if splits.scaler is not None:
            joblib.dump(splits.scaler, models_dir / "scaler.joblib")

        # Save feature metadata + column medians for inference alignment
        medians = {col: float(X_train[col].median()) for col in feature_names}
        feat_meta = {
            "raw_feature_names": list(splits.feature_names),
            "full_feature_names": feature_names,
            "n_raw_features": len(splits.feature_names),
            "n_full_features": len(feature_names),
            "feature_medians": medians,
            "etl_version": splits.version,
            "feature_store_version": store._version,
        }
        with open(models_dir / "feature_metadata.json", "w") as f:
            json.dump(feat_meta, f, indent=2)

        return splits, store, X_train, y_train, X_val, y_val, X_test, y_test, feature_names

    def run(
        self,
        model_type: str = "mlp",
        model_config_path: str | Path | None = None,
        n_samples: int | None = None,
        force_etl: bool = False,
        force_features: bool = False,
        run_name: str | None = None,
        promote_to_production: bool = True,
        save_checkpoint: bool = True,
        run_evaluation: bool = True,
    ) -> dict[str, Any]:
        """Run the full training pipeline for one architecture (or 'all')."""
        if model_type == "all":
            return self.run_all(
                n_samples=n_samples,
                force_etl=force_etl,
                force_features=force_features,
                promote_to_production=promote_to_production,
            )

        log.info("Training pipeline started", model=model_type, n_samples=n_samples)
        t0 = time.time()

        log.info("Step 1/5: Running ETL & FeatureStore")
        splits, store, X_train, y_train, X_val, y_val, X_test, y_test, feature_names = (
            self._prepare_data(
                n_samples=n_samples,
                force_etl=force_etl,
                force_features=force_features,
            )
        )

        result, _ = self._train_single_prepared(
            model_type=model_type,
            model_config_path=model_config_path,
            splits=splits,
            store=store,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            feature_names=feature_names,
            run_name=run_name,
            promote_to_production=promote_to_production,
            save_checkpoint=save_checkpoint,
            run_evaluation=run_evaluation,
        )
        result["total_time_s"] = time.time() - t0
        return result

    def _train_single_prepared(
        self,
        model_type: str,
        model_config_path: str | Path | None,
        splits: Any,
        store: FeatureStore,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
        y_test: Any,
        feature_names: list[str],
        run_name: str | None = None,
        promote_to_production: bool = True,
        save_checkpoint: bool = True,
        run_evaluation: bool = True,
    ) -> tuple[dict[str, Any], Any]:
        """Train, evaluate, calibrate, save, and register a single model."""
        log.info(f"Building {model_type} model")
        model, model_config = self._build_model(
            model_type, model_config_path, input_dim=len(feature_names)
        )

        run_name = run_name or f"{model_type}_{int(time.time())}"
        tags = {
            "model_type": model_type,
            "dataset": "higgs",
            "etl_version": splits.version,
            "n_features": str(len(feature_names)),
        }

        models_dir = Path(OmegaConf.select(self.cfg, "paths.models_dir", default="models"))
        checkpoint_dir = models_dir / model_type

        with self.logger.start_run(run_name=run_name, tags=tags) as run:
            run_id = run.info.run_id if run else f"local_{model_type}_{int(time.time())}"

            self.logger.log_params(model_config.to_dict())
            self.logger.log_params(
                {
                    "etl_version": splits.version,
                    "n_train": len(X_train),
                    "n_val": len(X_val),
                    "n_test": len(X_test),
                    "n_features": len(feature_names),
                    "feature_store_version": store._version,
                }
            )

            fit_metric = model.fit(X_train, y_train, X_val, y_val)
            history = model.history or {
                "best_val_auc": float(fit_metric),
                "best_epoch": model._metadata.get("best_epoch", 0),
                "fit_time_s": float(model._fit_time_s or 0.0),
            }

            val_scores = model.predict_proba(X_val)
            test_scores = model.predict_proba(X_test)

            val_auc = float(roc_auc_score(y_val, val_scores))
            test_auc = float(roc_auc_score(y_test, test_scores))

            # Post-hoc probability calibration on val set
            calibrator = ProbabilityCalibrator(method="isotonic").fit(val_scores, np.asarray(y_val))
            cal_test_scores = calibrator.transform(test_scores)
            cal_metrics = evaluate_calibration(np.asarray(y_test), test_scores, cal_test_scores)

            # Save checkpoint + calibrator
            if save_checkpoint:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                model.save(checkpoint_dir)
                calibrator.save(checkpoint_dir / "calibrator.joblib")

            # Evaluation suite
            eval_result = None
            if run_evaluation:
                eval_pipeline = EvaluationPipeline(
                    EvaluationConfig(output_dir="eval_output", log_to_mlflow=True)
                )
                eval_result = eval_pipeline.evaluate(
                    model, X_test, y_test, run_name=model_type, mlflow_logger=self.logger
                )

            if any(isinstance(v, list) for v in history.values()):
                self.logger.log_history(history)
                self.logger.log_training_curves(history)

            self.logger.log_summary(
                {
                    "val_auc": val_auc,
                    "test_auc": test_auc,
                    "best_epoch": float(history.get("best_epoch", 0) or 0),
                    "fit_time_s": float(history.get("fit_time_s", model._fit_time_s or 0.0)),
                    "calibrated_ece": cal_metrics["calibrated_ece"],
                    "calibrated_brier": cal_metrics["calibrated_brier"],
                }
            )
            self.logger.log_roc_curve(
                y_true=np.array(y_test),
                y_scores=test_scores,
                model_name=model_type,
            )
            self.logger.log_model(model)

        self.registry.register_run(
            model_name=model_type,
            run_id=run_id,
            metrics={
                "val_auc": val_auc,
                "test_auc": test_auc,
                "calibrated_ece": cal_metrics["calibrated_ece"],
                "punzi_fom": eval_result.best_punzi_fom if eval_result else 0.0,
            },
            model_uri=str(checkpoint_dir) if save_checkpoint else None,
            promote=promote_to_production,
            tags={"checkpoint_dir": str(checkpoint_dir)},
        )

        result = {
            "run_id": run_id,
            "model_type": model_type,
            "val_auc": val_auc,
            "test_auc": test_auc,
            "best_epoch": history.get("best_epoch"),
            "fit_time_s": history.get("fit_time_s", model._fit_time_s),
            "calibrated_ece": cal_metrics["calibrated_ece"],
            "checkpoint_dir": str(checkpoint_dir) if save_checkpoint else None,
            "n_features": len(feature_names),
        }
        log.info(
            "Model pipeline complete",
            model=model_type,
            val_auc=f"{val_auc:.4f}",
            test_auc=f"{test_auc:.4f}",
        )
        return result, model

    def run_all(
        self,
        architectures: list[str] | None = None,
        n_samples: int | None = None,
        force_etl: bool = False,
        force_features: bool = False,
        promote_to_production: bool = True,
    ) -> dict[str, Any]:
        """Train and benchmark all model architectures on identical data splits."""
        t0 = time.time()
        archs = architectures or ALL_ARCHITECTURES
        splits, store, X_train, y_train, X_val, y_val, X_test, y_test, feature_names = (
            self._prepare_data(
                n_samples=n_samples,
                force_etl=force_etl,
                force_features=force_features,
            )
        )

        results: dict[str, Any] = {}
        trained_models: dict[str, Any] = {}

        for arch in archs:
            res, model = self._train_single_prepared(
                model_type=arch,
                model_config_path=None,
                splits=splits,
                store=store,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test,
                feature_names=feature_names,
                promote_to_production=promote_to_production,
            )
            results[arch] = res
            trained_models[arch] = model

        benchmark = ModelBenchmark(output_dir="eval_output").compare(
            trained_models, X_test, y_test, n_bootstrap=200
        )

        return {
            "models": results,
            "leaderboard": benchmark["leaderboard"],
            "total_time_s": time.time() - t0,
        }

    def _build_model(
        self,
        model_type: str,
        config_path: str | Path | None = None,
        input_dim: int = 28,
    ) -> tuple[Any, Any]:
        """Instantiate the model and its config for the given architecture."""
        if model_type == "mlp":
            cfg_file = Path(config_path) if config_path else Path("configs/mlp_default.yaml")
            config = MLPConfig.from_yaml(cfg_file) if cfg_file.exists() else MLPConfig()
            config.input_dim = input_dim
            return MLPModel(config), config

        elif model_type in ("bdt", "xgboost", "lightgbm"):
            from src.models.bdt.config import BDTConfig
            from src.models.bdt.model import BDTModel

            default_cfg = (
                Path("configs/xgboost_default.yaml")
                if model_type != "lightgbm"
                else Path("configs/bdt_default.yaml")
            )
            cfg_file = Path(config_path) if config_path else default_cfg
            if cfg_file.exists():
                config = BDTConfig.from_yaml(cfg_file)
                if model_type == "lightgbm":
                    config.model_type = "lightgbm"
            else:
                bdt_backend = "lightgbm" if model_type == "lightgbm" else "xgboost"
                config = BDTConfig(model_type=bdt_backend)
            return BDTModel(config), config

        elif model_type == "gnn":
            from src.models.gnn.config import GNNConfig
            from src.models.gnn.model import GNNModel

            cfg_file = Path(config_path) if config_path else Path("configs/gnn_default.yaml")
            config = GNNConfig.from_yaml(cfg_file) if cfg_file.exists() else GNNConfig()
            # Ensure n_particles * n_node_features accommodates input_dim (e.g. 35 -> 5x7 or 4x7)
            if input_dim % config.n_node_features == 0:
                config.n_particles = input_dim // config.n_node_features
            return GNNModel(config), config

        elif model_type == "transformer":
            from src.models.transformer.config import TransformerConfig
            from src.models.transformer.model import TransformerModel

            cfg_file = (
                Path(config_path) if config_path else Path("configs/transformer_default.yaml")
            )
            config = (
                TransformerConfig.from_yaml(cfg_file) if cfg_file.exists() else TransformerConfig()
            )
            if input_dim % config.n_features == 0:
                config.n_particles = input_dim // config.n_features
            return TransformerModel(config), config

        elif model_type == "normalizing_flow":
            from src.models.normalizing_flow.config import NormalizingFlowConfig
            from src.models.normalizing_flow.model import NormalizingFlowModel

            cfg_file = (
                Path(config_path) if config_path else Path("configs/normalizing_flow_default.yaml")
            )
            config = (
                NormalizingFlowConfig.from_yaml(cfg_file)
                if cfg_file.exists()
                else NormalizingFlowConfig()
            )
            config.input_dim = input_dim
            return NormalizingFlowModel(config), config

        else:
            raise ValueError(
                f"Unknown model type: {model_type!r}. "
                f"Available: mlp, bdt, xgboost, lightgbm, gnn, transformer, normalizing_flow, all"
            )


def main() -> None:
    """CLI entry point for the training pipeline."""
    configure_logging(level="INFO", format="pretty")

    parser = argparse.ArgumentParser(description="Train a particle physics event classifier")
    parser.add_argument(
        "--model",
        type=str,
        default="mlp",
        choices=[
            "mlp",
            "bdt",
            "xgboost",
            "lightgbm",
            "gnn",
            "transformer",
            "normalizing_flow",
            "all",
        ],
        help="Model architecture to train (default: mlp)",
    )
    parser.add_argument("--config", type=str, default="configs/system.yaml")
    parser.add_argument("--model-config", type=str, default=None)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--force-etl", action="store_true")
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args()

    pipeline = TrainingPipeline.from_config(args.config)
    result = pipeline.run(
        model_type=args.model,
        model_config_path=args.model_config,
        n_samples=args.n_samples,
        force_etl=args.force_etl,
        force_features=args.force_features,
        run_name=args.run_name,
        promote_to_production=not args.no_promote,
    )

    print("\n" + "─" * 60)
    print("Training Pipeline Results")
    print("─" * 60)
    print(json.dumps(result, indent=2, default=str))
    print("─" * 60)


if __name__ == "__main__":
    main()
