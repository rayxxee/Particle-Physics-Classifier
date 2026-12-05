"""
Self-contained GPU training, HPO, evaluation, and explainability suite for Google Colab Pro.

Runs on the Colab VM inside `/content/particle_physics_classifier`:
  1. Verifies full pytest suite (including PyTorch Geometric GNN tests on GPU).
  2. Downloads real UCI HIGGS dataset (`HIGGS.csv.gz`) and runs ETL + FeatureStore
     on 500,000 events (350k train / 75k val / 75k test, 35 features).
  3. Runs Optuna GPU HPO for MLP (12 trials) and XGBoost BDT (12 trials).
  4. Trains all 6 models across 5 architectures on GPU:
     mlp, xgboost, lightgbm, gnn, transformer, normalizing_flow.
  5. Evaluates, calibrates (isotonic), benchmarks with bootstrap ROC CIs,
     computes global SHAP importances + Transformer attention summary, and packs
     `/content/ppc_artifacts.tar.gz` for local download.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

REPO_DIR = Path("/content/particle_physics_classifier")
TAR_PATH = Path("/content/ppc_repo.tar.gz")
if TAR_PATH.exists():
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(TAR_PATH, "r:gz") as tf:
        tf.extractall(REPO_DIR)
if REPO_DIR.exists():
    os.chdir(REPO_DIR)
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))


def run_step(msg: str) -> None:
    print(f"\n{'=' * 72}\n[COLAB SUITE] {msg}\n{'=' * 72}", flush=True)


def ensure_deps() -> None:
    run_step("0. Checking GPU & Installing Dependencies")
    import torch

    print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    pkgs = [
        "pandera",
        "omegaconf",
        "structlog",
        "optuna",
        "mlflow",
        "xgboost",
        "lightgbm",
        "PyYAML",
        "shap",
        "lime",
        "pyarrow",
        "joblib",
        "scikit-learn",
        "matplotlib",
        "rich",
        "tqdm",
        "requests",
        "uproot",
        "awkward",
        "torch_geometric",
        "pytest",
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"])


def run_tests() -> None:
    run_step("1. Running Full Pytest Suite (including PyTorch Geometric GNN tests)")
    res = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Pytest suite failed on Colab VM with exit code {res.returncode}")


def download_higgs() -> Path:
    run_step("2. Downloading Real UCI HIGGS Dataset")
    raw_dir = REPO_DIR / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / "HIGGS.csv"
    gz_path = raw_dir / "HIGGS.csv.gz"
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz"

    if csv_path.exists() and csv_path.stat().st_size > 1_000_000_000:
        print(f"HIGGS.csv already present ({csv_path.stat().st_size / 1e9:.2f} GB)", flush=True)
        return csv_path

    if not gz_path.exists() or gz_path.stat().st_size < 1_000_000_000:
        print(f"Downloading {url} -> {gz_path} ...", flush=True)
        subprocess.run(["wget", "-q", "-O", str(gz_path), url], check=False)
        if not gz_path.exists() or gz_path.stat().st_size < 1_000_000_000:
            urllib.request.urlretrieve(url, gz_path)

    print("Decompressing HIGGS.csv.gz ...", flush=True)
    with gzip.open(gz_path, "rb") as f_in, open(csv_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out, length=8 * 1024 * 1024)
    if gz_path.exists():
        gz_path.unlink()
    print(f"Ready: {csv_path} ({csv_path.stat().st_size / 1e9:.2f} GB)", flush=True)
    return csv_path


def main() -> None:
    t_suite = time.time()
    ensure_deps()
    run_tests()
    higgs_csv = download_higgs()

    import joblib
    import numpy as np
    import optuna
    import pandas as pd
    import yaml
    from sklearn.metrics import roc_auc_score

    from src.evaluation.benchmark import ModelBenchmark
    from src.evaluation.calibration import ProbabilityCalibrator, evaluate_calibration
    from src.evaluation.evaluation_pipeline import EvaluationConfig, EvaluationPipeline
    from src.experiment_tracking.experiment_registry import ExperimentRegistry
    from src.experiment_tracking.mlflow_logger import MLflowLogger
    from src.explainability.attention_viz import AttentionVisualizer
    from src.explainability.shap_explainer import SHAPExplainer
    from src.features.feature_store import FeatureConfig, FeatureStore
    from src.ingestion.etl_pipeline import ETLConfig, ETLPipeline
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

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    run_step("3. Running ETL & FeatureStore on 500,000 HIGGS Events")
    etl_cfg = ETLConfig(
        raw_filepath=str(higgs_csv),
        n_samples=500_000,
        apply_quality_cuts=True,
        normalization="standard",
        processed_dir=str(REPO_DIR / "data" / "processed"),
        cache_dir=str(REPO_DIR / "data" / "processed" / "reader_cache"),
    )
    splits = ETLPipeline(etl_cfg).run(force=False)
    store = FeatureStore(
        FeatureConfig(include_low_level=True, include_dataset_hl=True, include_derived_hl=True),
        cache_dir=str(REPO_DIR / "data" / "processed" / "feature_store"),
    )
    store.build(splits, force=False)
    X_train, y_train = store.load("train")
    X_val, y_val = store.load("val")
    X_test, y_test = store.load("test")
    feature_names = store.feature_names()
    print(f"Splits: train={len(X_train):,}, val={len(X_val):,}, test={len(X_test):,}, features={len(feature_names)}", flush=True)

    models_dir = REPO_DIR / "models"
    eval_dir = REPO_DIR / "eval_output"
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
    }
    (models_dir / "feature_metadata.json").write_text(json.dumps(feat_meta, indent=2))

    # Save 2,000 stratified test events (raw + engineered) for local serving/drift/SHAP
    ref_df = X_test.iloc[:2000].copy()
    ref_df["label"] = np.asarray(y_test.iloc[:2000], dtype=int)
    ref_df.to_parquet(models_dir / "reference_sample.parquet", index=False)

    # Save a couple raw unscaled sample events for UI presets
    raw_df = pd.read_csv(higgs_csv, nrows=500, header=None)
    raw_cols = ["label"] + list(splits.feature_names)
    raw_df.columns = raw_cols
    sig_row = raw_df[raw_df["label"] == 1].iloc[0][list(splits.feature_names)].tolist()
    bkg_row = raw_df[raw_df["label"] == 0].iloc[0][list(splits.feature_names)].tolist()
    (models_dir / "sample_events.json").write_text(
        json.dumps({"signal": [float(v) for v in sig_row], "background": [float(v) for v in bkg_row]}, indent=2)
    )

    run_step("4. GPU Optuna HPO (MLP & XGBoost on 100k subsample)")
    X_hpo_tr, y_hpo_tr = X_train.iloc[:80_000], y_train.iloc[:80_000]
    X_hpo_v, y_hpo_v = X_val.iloc[:20_000], y_val.iloc[:20_000]

    def mlp_obj(trial: optuna.Trial) -> float:
        width = trial.suggest_categorical("width", [256, 384, 512])
        depth = trial.suggest_int("depth", 3, 4)
        dropout = trial.suggest_float("dropout", 0.1, 0.35)
        lr = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
        wd = trial.suggest_float("wd", 1e-5, 1e-3, log=True)
        hidden = [max(64, width // (2**i)) for i in range(depth)]
        drops = [dropout] * (depth - 1) + [0.0]
        cfg = MLPConfig(
            input_dim=len(feature_names),
            hidden_dims=hidden,
            dropout_rates=drops,
            epochs=12,
            batch_size=4096,
            learning_rate=lr,
            weight_decay=wd,
            early_stopping_patience=4,
            mixed_precision=True,
        )
        m = MLPModel(cfg)
        return float(m.fit(X_hpo_tr, y_hpo_tr, X_hpo_v, y_hpo_v))

    mlp_study = optuna.create_study(direction="maximize")
    mlp_study.optimize(mlp_obj, n_trials=10)
    bp = mlp_study.best_params
    best_hidden = [max(64, bp["width"] // (2**i)) for i in range(bp["depth"])]
    best_drops = [bp["dropout"]] * (bp["depth"] - 1) + [0.0]
    mlp_best_yaml = {
        "architecture": {
            "input_dim": len(feature_names),
            "hidden_dims": best_hidden,
            "dropout_rates": best_drops,
            "batch_norm": True,
        },
        "training": {
            "epochs": 40,
            "batch_size": 4096,
            "learning_rate": float(bp["lr"]),
            "weight_decay": float(bp["wd"]),
            "mixed_precision": True,
            "early_stopping": {"enabled": True, "patience": 8, "min_delta": 1e-4},
            "scheduler": {"name": "cosine_annealing", "T_max": 40, "eta_min": 1e-6},
        },
    }
    (REPO_DIR / "configs" / "mlp_best.yaml").write_text(yaml.safe_dump(mlp_best_yaml))
    print(f"Best MLP HPO AUC={mlp_study.best_value:.4f}, params={bp}", flush=True)

    def xgb_obj(trial: optuna.Trial) -> float:
        cfg = BDTConfig(
            model_type="xgboost",
            n_estimators=400,
            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            max_depth=trial.suggest_int("max_depth", 5, 9),
            subsample=trial.suggest_float("subsample", 0.7, 0.95),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 0.95),
            reg_lambda=trial.suggest_float("reg_lambda", 0.5, 5.0),
            early_stopping_rounds=25,
        )
        m = BDTModel(cfg)
        return float(m.fit(X_hpo_tr, y_hpo_tr, X_hpo_v, y_hpo_v))

    xgb_study = optuna.create_study(direction="maximize")
    xgb_study.optimize(xgb_obj, n_trials=10)
    bdt_best_dict = {
        "model_type": "xgboost",
        "n_estimators": 800,
        "learning_rate": float(xgb_study.best_params["learning_rate"]),
        "max_depth": int(xgb_study.best_params["max_depth"]),
        "subsample": float(xgb_study.best_params["subsample"]),
        "colsample_bytree": float(xgb_study.best_params["colsample_bytree"]),
        "reg_lambda": float(xgb_study.best_params["reg_lambda"]),
        "early_stopping_rounds": 40,
    }
    (REPO_DIR / "configs" / "bdt_best.yaml").write_text(yaml.safe_dump(bdt_best_dict))
    print(f"Best XGB HPO AUC={xgb_study.best_value:.4f}, params={xgb_study.best_params}", flush=True)

    run_step("5. Training All 6 Model Entries on 500k HIGGS Split (GPU)")
    registry = ExperimentRegistry(registry_path=models_dir / "registry.json")
    logger = MLflowLogger(experiment_name="particle_physics_classifier_gpu")
    eval_pipe = EvaluationPipeline(EvaluationConfig(output_dir=str(eval_dir), log_to_mlflow=False))

    n_feat = len(feature_names)
    mlp_cfg = MLPConfig.from_yaml(REPO_DIR / "configs" / "mlp_best.yaml")
    mlp_cfg.input_dim = n_feat

    xgb_cfg = BDTConfig.from_yaml(REPO_DIR / "configs" / "bdt_best.yaml")
    lgb_cfg = BDTConfig(model_type="lightgbm", n_estimators=800, learning_rate=0.05, max_depth=8, lgbm_num_leaves=127, early_stopping_rounds=40)
    gnn_cfg = GNNConfig(k_neighbors=3, n_particles=5, n_node_features=7, n_edge_conv_layers=3, hidden_dim=64, epochs=20, batch_size=1024, early_stopping_patience=6)
    trf_cfg = TransformerConfig(n_particles=5, n_features=7, d_model=64, n_heads=4, n_encoder_layers=4, dim_feedforward=256, epochs=30, batch_size=2048, early_stopping_patience=8)
    nf_cfg = NormalizingFlowConfig(input_dim=n_feat, num_coupling_layers=4, hidden_dims=[128, 128], epochs=25, batch_size=2048)

    model_specs = [
        ("mlp", MLPModel(mlp_cfg)),
        ("xgboost", BDTModel(xgb_cfg)),
        ("lightgbm", BDTModel(lgb_cfg)),
        ("gnn", GNNModel(gnn_cfg)),
        ("transformer", TransformerModel(trf_cfg)),
        ("normalizing_flow", NormalizingFlowModel(nf_cfg)),
    ]

    trained_models = {}
    y_val_np = np.asarray(y_val, dtype=np.int32)
    y_test_np = np.asarray(y_test, dtype=np.int32)

    for arch_name, model in model_specs:
        print(f"\n--- Training {arch_name} ---", flush=True)
        # GNN builds individual PyG Data objects in Python; use 120k train / 25k val for fast L4/T4 training
        if arch_name == "gnn":
            X_tr_use, y_tr_use = X_train.iloc[:120_000], y_train.iloc[:120_000]
            X_v_use, y_v_use = X_val.iloc[:25_000], y_val.iloc[:25_000]
        else:
            X_tr_use, y_tr_use = X_train, y_train
            X_v_use, y_v_use = X_val, y_val

        with logger.start_run(run_name=f"gpu_{arch_name}") as run:
            run_id = run.info.run_id if run else f"gpu_{arch_name}_{int(time.time())}"
            model.fit(X_tr_use, y_tr_use, X_v_use, y_v_use)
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
                run_id=run_id,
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
            print(f"[{arch_name}] val_auc={val_auc:.4f}, test_auc={test_auc:.4f}, fit_time={model._fit_time_s:.1f}s", flush=True)

    run_step("6. Running Multi-Model Benchmark & Explainability Summary")
    bench = ModelBenchmark(output_dir=eval_dir).compare(
        trained_models, X_test, y_test_np, n_bootstrap=200
    )

    # Global SHAP summary on top tree model + attention summary on Transformer
    explain_summary: dict = {"feature_names": feature_names}
    xgb_model = trained_models["xgboost"]
    shap_exp = SHAPExplainer(xgb_model, X_train.iloc[:500])
    shap_vals = shap_exp.explain(X_test.iloc[:500])
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    importance_ranked = sorted(
        [{"feature": f, "importance": float(v)} for f, v in zip(feature_names, mean_abs_shap)],
        key=lambda d: d["importance"],
        reverse=True,
    )
    explain_summary["global_shap_importance"] = importance_ranked

    trf_model = trained_models["transformer"]
    attn_viz = AttentionVisualizer(trf_model)
    explain_summary["transformer_attention"] = attn_viz.aggregate_attention(X_test.iloc[:16])

    # Feature correlation matrix & histogram bins on 2k reference sample
    corr = ref_df[feature_names[:14]].corr().fillna(0.0)
    explain_summary["correlation_features"] = list(corr.columns)
    explain_summary["correlation_matrix"] = corr.values.tolist()

    (eval_dir / "explainability_summary.json").write_text(json.dumps(explain_summary, indent=2))

    run_step("7. Packaging /content/ppc_artifacts.tar.gz")
    out_tar = Path("/content/ppc_artifacts.tar.gz")
    with tarfile.open(out_tar, "w:gz") as tar:
        for folder in [models_dir, eval_dir]:
            for item in folder.rglob("*"):
                tar.add(item, arcname=item.relative_to(REPO_DIR).as_posix())
        for cfg_name in ["mlp_best.yaml", "bdt_best.yaml"]:
            cfg_p = REPO_DIR / "configs" / cfg_name
            if cfg_p.exists():
                tar.add(cfg_p, arcname=cfg_p.relative_to(REPO_DIR).as_posix())

    print(f"\nCOMPLETE in {(time.time() - t_suite)/60:.1f} min -> {out_tar} ({out_tar.stat().st_size / 1e6:.2f} MB)", flush=True)
    print(json.dumps(bench["leaderboard"], indent=2), flush=True)


if __name__ == "__main__":
    main()
