# Model Card — Particle Transformer (ParT)

- **Architecture:** Projects 5 particle tokens x 7 features to `d_model`, prepends a learned `[CLS]` token + positional embedding, passes through `TransformerEncoder` blocks with Pre-LN + GELU, and classifies via `[CLS]` MLP head (`src/models/transformer/model.py`).
- **Explainability:** Exposes `get_attention_weights()` across all encoder layers and attention heads, consumed by `AttentionVisualizer` (`src/explainability/attention_viz.py`) and `/v1/explain`.
- **Current Local Fixture Benchmark:** Test AUC `0.5317`, 22,049 params (upgradeable via `make colab-train-all`).
