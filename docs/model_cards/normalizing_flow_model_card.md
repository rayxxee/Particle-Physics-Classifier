# Model Card — RealNVP Normalizing Flow (Anomaly Detection)

- **Architecture:** Invertible affine coupling layers (`AffineCouplingLayer`) mapping background collision events ($y = 0$) to an isotropic Gaussian prior with internal background mean/std standardization buffers (`src/models/normalizing_flow/model.py`).
- **Training Mode:** Unsupervised density estimation trained exclusively on background events; signal candidates appear as low log-probability outliers mapped to normalized anomaly scores in $[0, 1]$.
- **Intended Use:** Model-agnostic Beyond-the-Standard-Model (BSM) new-physics anomaly searches.
- **Current Local Fixture Benchmark:** Val AUC `0.5296`, Test AUC `0.4566`, 44,056 params (upgradeable via `make colab-train-all`).
