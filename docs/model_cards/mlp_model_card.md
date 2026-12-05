# Model Card — Deep MLP Baseline

- **Architecture:** `Input(35) -> [Linear -> BatchNorm1d -> ReLU -> Dropout] x N -> Linear(1) -> Sigmoid`
- **Implementation:** `src/models/mlp/model.py`, `src/models/mlp/trainer.py`, `src/models/mlp/optimizer.py`
- **Training:** AdamW + CosineAnnealingLR, class-weighted BCE loss, CUDA AMP mixed precision, early stopping on `val_auc`, Optuna TPE HPO.
- **Calibration:** Post-hoc Isotonic Regression fitted on validation split.
- **Intended Use:** Fast tabular baseline over standardized 28 raw + 7 derived physics features.
- **Current Local Fixture Benchmark:** Val AUC `0.5761`, Test AUC `0.5377`, 15,425 params (upgradeable to full 500k UCI HIGGS GPU weights via `make colab-train-all`).
