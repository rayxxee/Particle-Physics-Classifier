# System Architecture

The Particle Physics Event Classifier is a modular, production-grade High Energy Physics (HEP) ML platform spanning ingestion, physics feature engineering, a 5-family Model Zoo, post-hoc calibration, SHAP/attention explainability, FastAPI serving, React/Three.js visualization, Prometheus/Grafana monitoring, and drift-triggered retraining.

## Data Flow

1. **Ingestion & Validation (`src/ingestion/`)**
   - `HiggsReader` & `RootReader` ingest UCI HIGGS CSVs and CMS/ATLAS `.root` TTrees (`uproot` + `awkward`).
   - `HiggsValidator` enforces Pandera schema constraints (no nulls/Infs, valid physical ranges, class balance bounds).
   - `ETLPipeline` applies quality cuts, stratified train/val/test splitting (70/15/15), `StandardScaler`/`RobustScaler` fitting on train-only, and persists versioned Parquet splits + `scaler.joblib`.

2. **Physics Feature Engineering (`src/features/`)**
   - Computes Lorentz-invariant observables (`invariant_mass`, `transverse_mass`, `delta_r`, `rapidity`, `ht_scalar`, `centrality`, `missing_et_significance`) and jet substructure (`n_subjettiness`, `energy_correlation_functions`).
   - `FeatureStore` caches 35-feature tables keyed by `(etl_version, config_hash)` and persists column medians.

3. **Model Zoo & Calibration (`src/models/`, `src/evaluation/`)**
   - All models implement `BaseModel` (`fit`, `predict_proba`, `predict`, `save`, `load`, `summary`, `history`).
   - Architectures: **MLP**, **BDT** (XGBoost & LightGBM), **EdgeConv GNN**, **Particle Transformer (ParT)**, and **RealNVP Normalizing Flow** (unsupervised anomaly detection).
   - `ProbabilityCalibrator` (Isotonic / Platt) calibrates raw scores; `ModelBenchmark` computes bootstrap ROC CIs, Punzi FOM, significance $S/\sqrt{B}$, ECE, Brier score, and inference latency.

4. **Serving, Monitoring & Retraining (`src/serving/`, `src/monitoring/`, `src/pipeline/`)**
   - `ModelLoader` & `InferenceEngine` serve calibrated async predictions with LRU caching, real SHAP/physics notes, and Transformer attention extraction.
   - `DataDriftDetector` (Evidently + KS/PSI fallback), `ModelDriftMonitor`, and `AlertManager` feed Prometheus `/metrics` and `RetrainingTrigger` (supporting local or Colab Pro GPU execution via `ColabRunner`).
