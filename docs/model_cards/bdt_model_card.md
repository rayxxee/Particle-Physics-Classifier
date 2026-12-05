# Model Card — Boosted Decision Trees (XGBoost & LightGBM)

- **Architecture:** Gradient-boosted decision trees supporting CUDA `hist` XGBoost (`src/models/bdt/model.py`) and LightGBM backends.
- **Explainability:** Exact fast SHAP `TreeExplainer` support via `src/explainability/shap_explainer.py`.
- **Calibration:** Post-hoc Isotonic Regression fitted on validation split.
- **Intended Use:** Strong HEP tabular baseline and low-latency CPU/GPU production inference.
- **Current Local Fixture Benchmark:** LightGBM Test AUC `0.5233`, XGBoost Test AUC `0.4812` on 150-event fixture (upgradeable to 500k UCI HIGGS GPU via `make colab-train-all`).
