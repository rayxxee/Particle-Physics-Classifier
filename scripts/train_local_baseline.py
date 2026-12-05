"""
Train lightweight baseline checkpoints across all 6 model entries locally
using `tests/data/sample_events.csv` (1,000 events, 35 features).

Produces identical artifact structure to `scripts/colab_train_suite.py` so
FastAPI serving, SHAP/attention explainability, drift detection, and the
React dashboard work out of the box locally and upgrade 1:1 when Colab Pro
GPU checkpoints are synced.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "1")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.evaluation.benchmark import ModelBenchmark
from src.evaluation.calibration import ProbabilityCalibrator, evaluate_calibration
from src.evaluation.evaluation_pipeline import EvaluationConfig, EvaluationPipeline
from src.experiment_tracking.experiment_registry import ExperimentRegistry
from src.explainability.attention_viz import AttentionVisualizer
from src.explainability.shap_explainer import SHAPExplainer
from src.features.feature_store import FeatureConfig, FeatureStore
from src.ingestion.etl_pipeline import ETLConfig, ETLPipeline
from src.ingestion.higgs_reader import FEATURE_COLUMNS, HIGGS_COLUMNS
from src.models.bdt.config import BDTConfig
from src.models.bdt.model import BDTModel
from src.models.gnn.config import GNNConfig
from src.models.gnn.model import GNNModel
from src.models.mlp.config import MLPConfig
from src.models.mlp.model import MLPModel
from src.models.normalizing_flow.config import NormalizingFlowConfig
from src.models.normalizing_flow.model import NormalizingFlowModel
from src.models.transformer.config import TransformerConfig
from src.models.transformer.model import TransformerModel


def main() -> None:
    t0 = time.time()
    sample_csv = ROOT_DIR / "tests" / "data" / "sample_events.csv"
    if not sample_csv.exists():
        raise FileNotFoundError(f"Missing sample fixture: {sample_csv}")

    etl_cfg = ETLConfig(
        raw_filepath=str(sample_csv),
        n_samples=None,
        apply_quality_cuts=True,
        normalization="standard",
        processed_dir=str(ROOT_DIR / "data" / "processed"),
        cache_dir=str(ROOT_DIR / "data" / "processed" / "reader_cache"),
        use_reader_cache=False,
    )
    splits = ETLPipeline(etl_cfg).run(force=False)
    store = FeatureStore(
        FeatureConfig(include_low_level=True, include_dataset_hl=True, include_derived_hl=True),
        cache_dir=str(ROOT_DIR / "data" / "processed" / "feature_store"),
    )
    store.build(splits, force=False)

    X_train, y_train = store.load("train")
    X_val, y_val = store.load("val")
    X_test, y_test = store.load("test")
    feature_names = store.feature_names()

    models_dir = ROOT_DIR / "models"
    eval_dir = ROOT_DIR / "eval_output"
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    if splits.scaler is not None:
        joblib.dump(splits.scaler, models_dir / "scaler.joblib")

    medians = {col: float(X_train[col].median()) for col in feature_names}
    feature_stats = {
        col: {
            "mean": float(X_train[col].mean()),
            "std": float(X_train[col].std()),
            "median": medians[col],
            "min": float(X_train[col].min()),
            "max": float(X_train[col].max()),
        }
        for col in feature_names
    }
    feat_meta = {
        "raw_feature_names": list(splits.feature_names),
        "full_feature_names": feature_names,
        "n_raw_features": len(splits.feature_names),
        "n_full_features": len(feature_names),
        "feature_medians": medians,
        "feature_stats": feature_stats,
        "etl_version": splits.version,
        "feature_store_version": store._version,
        "training_source": "local_sample_1k",
    }
    (models_dir / "feature_metadata.json").write_text(json.dumps(feat_meta, indent=2))

    # Reference sample for drift detection, DataExplorer, and SHAP background
    ref_df = X_test.copy()
    ref_df["label"] = np.asarray(y_test, dtype=int)
    ref_df.to_parquet(models_dir / "reference_sample.parquet", index=False)

    raw_df = pd.read_csv(sample_csv)
    if "label" not in raw_df.columns and raw_df.shape[1] == len(HIGGS_COLUMNS):
        raw_df.columns = HIGGS_COLUMNS
    sig_row = raw_df[raw_df["label"] == 1].iloc[0][FEATURE_COLUMNS].tolist()
    bkg_row = raw_df[raw_df["label"] == 0].iloc[0][FEATURE_COLUMNS].tolist()
    (models_dir / "sample_events.json").write_text(
        json.dumps(
            {"signal": [float(v) for v in sig_row], "background": [float(v) for v in bkg_row]},
            indent=2,
        )
    )

    n_feat = len(feature_names)
    model_specs = [
        (
            "mlp",
            MLPModel(
                MLPConfig(
                    input_dim=n_feat,
                    hidden_dims=[128, 64, 32],
                    dropout_rates=[0.2, 0.1, 0.0],
                    epochs=12,
                    batch_size=128,
                    early_stopping=False,
                    mixed_precision=False,
                )
            ),
        ),
        (
            "xgboost",
            BDTModel(
                BDTConfig(
                    model_type="xgboost",
                    n_estimators=120,
                    max_depth=4,
                    learning_rate=0.08,
                    early_stopping_rounds=20,
                )
            ),
        ),
        (
            "lightgbm",
            BDTModel(
                BDTConfig(
                    model_type="lightgbm",
                    n_estimators=120,
                    max_depth=4,
                    lgbm_num_leaves=31,
                    learning_rate=0.08,
                    early_stopping_rounds=20,
                )
            ),
        ),
        (
            "gnn",
            GNNModel(
                GNNConfig(
                    k_neighbors=3,
                    n_particles=5,
                    n_node_features=7,
                    n_edge_conv_layers=2,
                    hidden_dim=32,
                    mlp_head_dims=[64, 32],
                    dropout=0.1,
                    epochs=10,
                    batch_size=128,
                    early_stopping=False,
                    mixed_precision=False,
                )
            ),
        ),
        (
            "transformer",
            TransformerModel(
                TransformerConfig(
                    n_particles=5,
                    n_features=7,
                    d_model=32,
                    n_heads=4,
                    n_encoder_layers=2,
                    dim_feedforward=64,
                    dropout=0.1,
                    head_dims=[64, 32],
                    epochs=12,
                    batch_size=128,
                    warmup_epochs=2,
                    early_stopping=False,
                    mixed_precision=False,
                )
            ),
        ),
        (
            "normalizing_flow",
            NormalizingFlowModel(
                NormalizingFlowConfig(
                    input_dim=n_feat,
                    num_coupling_layers=4,
                    hidden_dims=[64, 64],
                    epochs=12,
                    batch_size=128,
                )
            ),
        ),
    ]

    registry = ExperimentRegistry(registry_path=models_dir / "registry.json")
    eval_pipe = EvaluationPipeline(EvaluationConfig(output_dir=str(eval_dir), log_to_mlflow=False))
    trained_models = {}
    y_val_np = np.asarray(y_val, dtype=np.int32)
    y_test_np = np.asarray(y_test, dtype=np.int32)

    for arch_name, model in model_specs:
        model.fit(X_train, y_train, X_val, y_val)
        val_scores = model.predict_proba(X_val)
        test_scores = model.predict_proba(X_test)
        val_auc = float(roc_auc_score(y_val_np, val_scores))
        test_auc = float(roc_auc_score(y_test_np, test_scores))

        cal = ProbabilityCalibrator(method="isotonic").fit(val_scores, y_val_np)
        cal_metrics = evaluate_calibration(y_test_np, test_scores, cal.transform(test_scores))

        ckpt = models_dir / arch_name
        model.save(ckpt)
        cal.save(ckpt / "calibrator.joblib")

        ev = eval_pipe.evaluate(model, X_test, y_test_np, run_name=arch_name)
        trained_models[arch_name] = model

        registry.register_run(
            model_name=arch_name,
            run_id=f"local_baseline_{arch_name}",
            metrics={
                "val_auc": val_auc,
                "test_auc": test_auc,
                "calibrated_ece": cal_metrics["calibrated_ece"],
                "punzi_fom": ev.best_punzi_fom,
                "fit_time_s": float(model._fit_time_s or 0.0),
            },
            model_uri=str(ckpt),
            promote=True,
        )
        print(f"[{arch_name}] val_auc={val_auc:.4f}, test_auc={test_auc:.4f}", flush=True)

    bench = ModelBenchmark(output_dir=eval_dir).compare(
        trained_models, X_test, y_test_np, n_bootstrap=100
    )

    explain_summary: dict = {"feature_names": feature_names}
    xgb_model = trained_models["xgboost"]
    shap_exp = SHAPExplainer(xgb_model, X_train.iloc[:150])
    shap_vals = shap_exp.explain(X_test)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    explain_summary["global_shap_importance"] = sorted(
        [{"feature": f, "importance": float(v)} for f, v in zip(feature_names, mean_abs_shap)],
        key=lambda d: d["importance"],
        reverse=True,
    )
    explain_summary["transformer_attention"] = AttentionVisualizer(
        trained_models["transformer"]
    ).aggregate_attention(X_test.iloc[:16])

    corr = ref_df[feature_names[:14]].corr().fillna(0.0)
    explain_summary["correlation_features"] = list(corr.columns)
    explain_summary["correlation_matrix"] = corr.values.tolist()
    (eval_dir / "explainability_summary.json").write_text(json.dumps(explain_summary, indent=2))

    print(f"\nLocal baseline training finished in {time.time() - t0:.1f}s")
    print(json.dumps(bench["leaderboard"], indent=2))


if __name__ == "__main__":
    main()
