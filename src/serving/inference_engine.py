"""
Async inference engine with feature engineering alignment, bounded LRU caching,
post-hoc calibration, SHAP/LIME explanations, and Transformer attention extraction.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from typing import Any

import numpy as np
import pandas as pd

from src.explainability.attention_viz import AttentionVisualizer
from src.explainability.physics_interpretability import interpret_shap_physics
from src.explainability.shap_explainer import SHAPExplainer
from src.features.high_level_features import HighLevelFeatureBuilder
from src.ingestion.higgs_reader import FEATURE_COLUMNS
from src.serving.api.model_loader import ModelLoader
from src.utils.logging_config import get_logger

log = get_logger(__name__)


class InferenceEngine:
    """Handles feature preparation, cached async inference, and event explainability."""

    def __init__(self, loader: ModelLoader, cache_size: int = 2048) -> None:
        self.loader = loader
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple[str, tuple[float, ...]], dict[str, Any]] = OrderedDict()
        self._explainers: dict[str, SHAPExplainer] = {}
        self._hl_builder = HighLevelFeatureBuilder(include_dataset_hl=True, include_derived=True)

    def prepare_features(self, features: list[float] | np.ndarray) -> tuple[np.ndarray, list[str]]:
        """
        Convert 28 raw features (normalize -> compute 7 derived -> fill NaNs -> 35 features)
        or pass through 35 pre-engineered features directly.
        """
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        meta = self.loader.feature_metadata
        raw_names = meta.get("raw_feature_names", FEATURE_COLUMNS)
        full_names = meta.get("full_feature_names", FEATURE_COLUMNS)
        medians = meta.get("feature_medians", {})

        if arr.shape[1] == len(raw_names) and len(full_names) == 35:
            df = pd.DataFrame(arr, columns=raw_names)
            if self.loader.scaler is not None:
                scaled = self.loader.scaler.transform(df[raw_names])
                df = pd.DataFrame(scaled, columns=raw_names)
            df = self._hl_builder.build(df)
            for col in full_names:
                if col not in df.columns:
                    df[col] = medians.get(col, 0.0)
                elif df[col].isna().any():
                    df[col] = df[col].fillna(medians.get(col, 0.0))
            return df[full_names].to_numpy(dtype=np.float32), full_names

        if arr.shape[1] == len(full_names):
            return arr, full_names

        # Fallback: pad or truncate to expected model input dimension
        return arr, [f"f{i}" for i in range(arr.shape[1])]

    def _predict_sync(self, features: list[float], model_name: str | None) -> dict[str, Any]:
        resolved_name, model = self.loader.get_model(model_name)
        cache_key = (resolved_name, tuple(round(float(x), 6) for x in features))

        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            cached = dict(self._cache[cache_key])
            cached["cached"] = True
            return cached

        t0 = time.perf_counter()
        X_mat, _ = self.prepare_features(features)
        raw_score = float(model.predict_proba(X_mat)[0])
        cal = self.loader.calibrators.get(resolved_name)
        score = float(cal.transform(np.array([raw_score]))[0]) if cal is not None else raw_score
        latency_ms = (time.perf_counter() - t0) * 1000.0

        label = "signal" if score >= 0.5 else "background"
        margin = abs(score - 0.5)
        confidence = "high" if margin >= 0.25 else ("medium" if margin >= 0.10 else "low")

        result = {
            "score": score,
            "raw_score": raw_score,
            "label": label,
            "confidence": confidence,
            "model": resolved_name,
            "latency_ms": latency_ms,
            "cached": False,
        }
        self._cache[cache_key] = result
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return result

    async def predict(self, features: list[float], model_name: str | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(self._predict_sync, features, model_name)

    def _predict_batch_sync(
        self, events: list[list[float]], model_name: str | None
    ) -> dict[str, Any]:
        resolved_name, model = self.loader.get_model(model_name)
        t0 = time.perf_counter()
        X_mat, _ = self.prepare_features(np.asarray(events, dtype=np.float32))
        raw_scores = np.asarray(model.predict_proba(X_mat), dtype=np.float32)
        cal = self.loader.calibrators.get(resolved_name)
        scores = cal.transform(raw_scores) if cal is not None else raw_scores
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_event_ms = total_ms / max(len(events), 1)

        return {
            "model": resolved_name,
            "predictions": [float(s) for s in scores],
            "labels": ["signal" if s >= 0.5 else "background" for s in scores],
            "latencies_ms": [round(per_event_ms, 4)] * len(events),
            "total_latency_ms": float(total_ms),
        }

    async def predict_batch(
        self, events: list[list[float]], model_name: str | None = None
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self._predict_batch_sync, events, model_name)

    def _get_shap_explainer(self, model_name: str, model: Any, n_features: int) -> SHAPExplainer:
        if model_name not in self._explainers:
            if self.loader.reference_df is not None:
                bg_cols = [c for c in self.loader.reference_df.columns if c != "label"][:n_features]
                X_bg = self.loader.reference_df[bg_cols].iloc[:40].to_numpy(dtype=np.float32)
            else:
                X_bg = np.zeros((20, n_features), dtype=np.float32)
            self._explainers[model_name] = SHAPExplainer(model, X_bg, max_background=30)
        return self._explainers[model_name]

    def _explain_sync(
        self,
        features: list[float],
        model_name: str | None,
        top_k: int = 8,
        include_attention: bool = True,
    ) -> dict[str, Any]:
        resolved_name, model = self.loader.get_model(model_name)
        X_mat, feat_names = self.prepare_features(features)
        pred = self._predict_sync(features, resolved_name)

        explainer = self._get_shap_explainer(resolved_name, model, X_mat.shape[1])
        nsamples = "auto" if resolved_name in ("xgboost", "lightgbm") else 40
        shap_arr = explainer.explain(X_mat, nsamples=nsamples)[0]

        shap_dict = {name: float(val) for name, val in zip(feat_names, shap_arr)}
        sorted_feats = sorted(feat_names, key=lambda f: abs(shap_dict[f]), reverse=True)
        top_features = sorted_feats[:top_k]
        physics_notes = interpret_shap_physics(shap_dict, feat_names, top_k=min(top_k, 5))

        attention_data = None
        if include_attention and resolved_name == "transformer":
            try:
                attention_data = AttentionVisualizer(model).aggregate_attention(X_mat)
            except Exception as exc:
                log.debug("Attention extraction skipped", error=str(exc))

        return {
            "model": resolved_name,
            "score": pred["score"],
            "label": pred["label"],
            "shap_values": {k: shap_dict[k] for k in sorted_feats},
            "top_features": top_features,
            "physics_notes": physics_notes,
            "attention": attention_data,
        }

    async def explain(
        self,
        features: list[float],
        model_name: str | None = None,
        top_k: int = 8,
        include_attention: bool = True,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self._explain_sync, features, model_name, top_k, include_attention
        )
