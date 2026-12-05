# Particle Physics Event Classifier

> End-to-end ML platform for particle physics event classification on CERN / UCI HIGGS collision data.

## Architecture

```
CERN Open Data / UCI HIGGS
        │
        ▼
  Data Ingestion & ETL     ← uproot, awkward-array, Pandera validation, scaler persistence
        │
        ▼
  Feature Engineering      ← Invariant mass, rapidity, ΔR, jet substructure, FeatureStore (35 features)
        │
        ▼
     Model Zoo             ← MLP | BDT (XGBoost/LightGBM) | EdgeConv GNN | Particle Transformer | RealNVP Flow
        │
        ▼
 Evaluation & Tracking     ← MLflow, Optuna HPO, Platt/Isotonic Calibration, Bootstrap ROC, Punzi FOM
        │
        ▼
   FastAPI REST API        ← /v1/predict /v1/explain /v1/compare /v1/retrain /v1/monitoring /metrics
        │
        ▼
   React Dashboard         ← Live inference | ROC viewer | SHAP waterfall | Three.js 3D event display
        │
        ▼
Prometheus + Grafana       ← Latency p50/p95/p99, KS/PSI/Evidently drift detection, auto-retraining
```

## Quick Start

```bash
# 1. Install
pip install -e ".[all]"

# 2. Download data (or train quick local baseline)
make download-data
python scripts/train_local_baseline.py

# 3. GPU Training on Google Colab Pro CLI (WSL Ubuntu)
make colab-train-all

# 4. Start FastAPI backend & React dashboard
make serve                    # FastAPI on http://localhost:8000 (/docs)
cd frontend && npm run dev    # React UI on http://localhost:5173

# 5. Full containerized stack
docker compose -f infra/docker-compose.yml up --build
```

## Module Map

| Module | Path | Status |
|---|---|---|
| 1 — ETL & Ingestion | `src/ingestion/` | ✅ Complete |
| 2 — Feature Engineering | `src/features/` | ✅ Complete |
| 3a — MLP + Optuna HPO | `src/models/mlp/` | ✅ Complete |
| 3b — BDT (XGBoost/LightGBM) | `src/models/bdt/` | ✅ Complete |
| 3c — EdgeConv GNN | `src/models/gnn/` | ✅ Complete (PyG + pure-PyTorch CPU fallback) |
| 3d — Particle Transformer | `src/models/transformer/` | ✅ Complete (real attention weights) |
| 3e — Normalizing Flow (RealNVP) | `src/models/normalizing_flow/` | ✅ Complete |
| 4 — Experiment Tracking | `src/experiment_tracking/` | ✅ Complete |
| 5 — Evaluation, Calibration & Benchmark | `src/evaluation/` | ✅ Complete |
| 6 — Explainability (SHAP/LIME/Attention/Physics) | `src/explainability/` | ✅ Complete |
| 7 — FastAPI REST Backend | `src/serving/` | ✅ Complete |
| 8 — React + Three.js Dashboard | `frontend/` | ✅ Complete |
| 9 — Monitoring & Drift Detection | `src/monitoring/` | ✅ Complete |
| 10 — Retraining, Colab Runner & Airflow DAG | `src/pipeline/` | ✅ Complete |
| 11 — Unit & Integration Tests + CI/CD | `tests/`, `.github/workflows/` | ✅ Complete |
| 12 — Docker, Compose, K8s & Docs | `infra/`, `docs/` | ✅ Complete |

## Benchmark Results (Local Baseline Fixture; Upgradeable via `make colab-train-all`)

| Model | Test ROC AUC | Calibrated ECE | Punzi FOM | Latency / 1k events |
|---|---|---|---|---|
| MLP | 0.5377 | 0.0275 | 0.0910 | 4.38 ms |
| Particle Transformer | 0.5317 | 0.0220 | 0.0905 | 26.89 ms |
| LightGBM BDT | 0.5233 | 0.0207 | 0.0901 | 11.85 ms |
| XGBoost BDT | 0.4812 | 0.0685 | 0.0901 | 6.26 ms |
| EdgeConv GNN | 0.4790 | 0.0073 | 0.0910 | 171.72 ms |
| Normalizing Flow (RealNVP) | 0.4566 | 0.2183 | 0.0905 | 11.79 ms |

> Run `make colab-train-all` (when Colab GPU slot is free) to train all 6 models + Optuna HPO on 500,000 real UCI HIGGS events and sync GPU checkpoints & benchmarks automatically.

## Citation

UCI HIGGS dataset: Baldi, P. et al. (2014). Searching for Exotic Particles in High-Energy Physics with Deep Learning. *Nature Communications*, 5, 4308.
