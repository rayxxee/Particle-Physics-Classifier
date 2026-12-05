import numpy as np
import pandas as pd
import pytest

from src.explainability.attention_viz import AttentionVisualizer
from src.explainability.lime_explainer import LIME_AVAILABLE, LIMEExplainer
from src.explainability.physics_interpretability import (
    PHYSICS_DESCRIPTIONS,
    interpret_shap_physics,
)
from src.explainability.shap_explainer import SHAPExplainer
from src.models.bdt.config import BDTConfig
from src.models.bdt.model import BDTModel
from src.models.transformer.config import TransformerConfig
from src.models.transformer.model import TransformerModel


class MockModel:
    def __init__(self, name="mlp"):
        self.model_name = name
        self._net = None
        self._device = None

    def _to_numpy(self, X):
        if isinstance(X, pd.DataFrame):
            return X.values.astype(np.float32)
        return np.asarray(X, dtype=np.float32)

    def predict_proba(self, X):
        X_np = self._to_numpy(X)
        return np.clip(0.5 + 0.1 * X_np[:, 0], 0.01, 0.99).astype(np.float32)


def test_shap_explainer_kernel():
    model = MockModel("mlp")
    X_bg = np.random.randn(10, 5).astype(np.float32)
    explainer = SHAPExplainer(model, X_bg)
    assert explainer.model_name == "mlp"

    X_test = np.random.randn(2, 5).astype(np.float32)
    shap_vals = explainer.explain(X_test)
    assert shap_vals.shape == (2, 5)


def test_shap_explainer_bdt():
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(80, 6)).astype(np.float32)
    y_tr = (X_tr[:, 0] > 0).astype(int)
    X_val = rng.normal(size=(20, 6)).astype(np.float32)
    y_val = (X_val[:, 0] > 0).astype(int)

    model = BDTModel(
        BDTConfig(model_type="xgboost", n_estimators=10, max_depth=3, early_stopping_rounds=5)
    )
    model.fit(X_tr, y_tr, X_val, y_val)

    explainer = SHAPExplainer(model, X_tr[:20])
    shap_vals = explainer.explain(X_val[:3])
    assert shap_vals.shape == (3, 6)


def test_attention_visualizer_real_weights():
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(40, 28)).astype(np.float32)
    y_tr = (X_tr[:, 0] > 0).astype(int)
    X_val = rng.normal(size=(16, 28)).astype(np.float32)
    y_val = (X_val[:, 0] > 0).astype(int)

    cfg = TransformerConfig(
        n_particles=4,
        n_features=7,
        d_model=16,
        n_heads=2,
        n_encoder_layers=2,
        dim_feedforward=32,
        epochs=1,
        batch_size=16,
        early_stopping=False,
        mixed_precision=False,
    )
    model = TransformerModel(cfg)
    model.fit(X_tr, y_tr, X_val, y_val)

    viz = AttentionVisualizer(model)
    attn = viz.get_attention_maps(X_val[:2])
    # (batch=2, n_layers=2, n_heads=2, seq_len=5, seq_len=5)
    assert attn.shape == (2, 2, 2, 5, 5)
    # Softmax rows sum to ~1
    np.testing.assert_allclose(attn.sum(axis=-1), 1.0, atol=1e-4)

    agg = viz.aggregate_attention(X_val[:2])
    assert agg["tokens"][0] == "CLS"
    assert len(agg["mean_attention"]) == 5


@pytest.mark.skipif(not LIME_AVAILABLE, reason="LIME is not installed")
def test_lime_explainer():
    model = MockModel("mlp")
    X_bg = np.random.randn(50, 5).astype(np.float32)
    feature_names = [f"f{i}" for i in range(5)]
    explainer = LIMEExplainer(model, X_bg, feature_names)
    exp = explainer.explain(np.random.randn(5).astype(np.float32), num_features=3)
    assert len(exp.as_list()) == 3


def test_physics_interpretability_full_coverage():
    assert len(PHYSICS_DESCRIPTIONS) >= 35
    shap_values = {"m_bb": 0.5, "missing_energy_magnitude": -0.2, "ht": 0.1, "jet1_pt": -0.05}
    feature_names = ["m_bb", "missing_energy_magnitude", "ht", "jet1_pt"]
    explanations = interpret_shap_physics(shap_values, feature_names, top_k=2)
    assert len(explanations) == 2
    assert "m_bb" in explanations[0]
    assert "signal-like" in explanations[0]
    assert "missing_energy_magnitude" in explanations[1]
    assert "background-like" in explanations[1]
