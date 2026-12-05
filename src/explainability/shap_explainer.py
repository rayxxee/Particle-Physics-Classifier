"""
SHAP explainer wrapper across all model architectures (BDT, MLP, GNN, Transformer, NF).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap


class SHAPExplainer:
    """Wrapper for SHAP explainers across different model architectures."""

    def __init__(
        self,
        model_wrapper: Any,
        X_background: pd.DataFrame | np.ndarray,
        max_background: int = 50,
    ) -> None:
        self.model_wrapper = model_wrapper
        self.model_name = getattr(model_wrapper, "model_name", "unknown")
        self.X_background = model_wrapper._to_numpy(X_background)
        self.max_background = min(max_background, max(len(self.X_background), 1))
        self.explainer = self._build_explainer()

    def _build_explainer(self):
        # BDTModel uses model_name "bdt_xgboost" / "bdt_lightgbm" and stores estimator on _clf
        if self.model_name.startswith("bdt"):
            clf = getattr(self.model_wrapper, "_clf", None) or getattr(
                self.model_wrapper, "_model", None
            )
            if clf is not None:
                return shap.TreeExplainer(clf)

        bg = (
            shap.sample(self.X_background, self.max_background, random_state=42)
            if len(self.X_background) > self.max_background
            else self.X_background
        )

        # For MLP, optionally support GradientExplainer when torch net is populated
        # KernelExplainer using model_wrapper.predict_proba handles 2D->3D reshaping
        # (GNN/Transformer), device placement, and NF anomaly scaling uniformly.
        return shap.KernelExplainer(self.model_wrapper.predict_proba, bg)

    def explain(self, X: pd.DataFrame | np.ndarray, nsamples: int | str = "auto") -> np.ndarray:
        """
        Compute SHAP values with normalized output shape (n_samples, n_features).
        """
        X_np = self.model_wrapper._to_numpy(X)
        if X_np.ndim == 1:
            X_np = X_np.reshape(1, -1)

        if isinstance(self.explainer, shap.TreeExplainer):
            shap_values = self.explainer.shap_values(X_np)
        else:
            shap_values = self.explainer.shap_values(X_np, nsamples=nsamples, silent=True)

        # Normalize SHAP output across versions:
        # - list of arrays [class0, class1] -> take class1
        # - 3D array (n_samples, n_features, 2) -> take [:, :, 1]
        if isinstance(shap_values, list):
            arr = np.asarray(shap_values[-1], dtype=np.float32)
        else:
            arr = np.asarray(shap_values, dtype=np.float32)
            if arr.ndim == 3 and arr.shape[-1] == 2:
                arr = arr[:, :, 1]
            elif arr.ndim == 3 and arr.shape[-1] == 1:
                arr = arr[:, :, 0]

        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr
