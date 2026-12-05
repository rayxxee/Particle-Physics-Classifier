"""
Data drift detection using Evidently AI (when compatible) with deterministic
SciPy two-sample KS-test + Population Stability Index (PSI) fallback.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between reference and current arrays."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts = np.histogram(exp, bins=edges)[0] / max(len(exp), 1)
    act_counts = np.histogram(act, bins=edges)[0] / max(len(act), 1)
    exp_pct = np.clip(exp_counts, 1e-4, 1.0)
    act_pct = np.clip(act_counts, 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


class DataDriftDetector:
    """Detect covariate drift between reference data and incoming production events."""

    def __init__(
        self,
        p_value_threshold: float = 0.05,
        drift_share_threshold: float = 0.30,
        psi_threshold: float = 0.25,
    ) -> None:
        self.p_value_threshold = p_value_threshold
        self.drift_share_threshold = drift_share_threshold
        self.psi_threshold = psi_threshold

    def detect(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        feature_columns: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Compare current_data against reference_data.
        Uses Evidently DataDriftPreset if available, else KS + PSI statistical tests.
        """
        cols = feature_columns or [
            c for c in reference_data.columns if c in current_data.columns and c != "label"
        ]
        if not cols:
            raise ValueError("No overlapping feature columns for drift detection.")

        ref = reference_data[cols].astype(float)
        cur = current_data[cols].astype(float)

        method = "ks_psi"
        evidently_result = self._try_evidently(ref, cur)

        feature_pvalues: dict[str, float] = {}
        feature_psi: dict[str, float] = {}
        drifted_features: list[str] = []

        for col in cols:
            r_vals = ref[col].dropna().to_numpy()
            c_vals = cur[col].dropna().to_numpy()
            if len(r_vals) == 0 or len(c_vals) == 0:
                feature_pvalues[col] = 1.0
                feature_psi[col] = 0.0
                continue
            _, p_val = ks_2samp(r_vals, c_vals)
            psi_val = compute_psi(r_vals, c_vals)
            feature_pvalues[col] = float(p_val)
            feature_psi[col] = float(psi_val)
            if p_val < self.p_value_threshold or psi_val > self.psi_threshold:
                drifted_features.append(col)

        drift_share = len(drifted_features) / max(len(cols), 1)
        dataset_drift = drift_share >= self.drift_share_threshold

        if evidently_result is not None:
            method = "evidently+ks_psi"
            if evidently_result.get("dataset_drift") is not None:
                dataset_drift = bool(evidently_result["dataset_drift"])

        return {
            "dataset_drift": bool(dataset_drift),
            "drift_share": float(drift_share),
            "n_features": len(cols),
            "n_drifted_features": len(drifted_features),
            "drifted_features": drifted_features,
            "feature_pvalues": feature_pvalues,
            "feature_psi": feature_psi,
            "method": method,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    @staticmethod
    def _try_evidently(ref: pd.DataFrame, cur: pd.DataFrame) -> dict[str, Any] | None:
        """Attempt Evidently DataDriftPreset if compatible with installed version."""
        try:
            from evidently.metric_preset import DataDriftPreset  # type: ignore
            from evidently.report import Report  # type: ignore

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=ref, current_data=cur)
            res = report.as_dict()["metrics"][0]["result"]
            return {"dataset_drift": res.get("dataset_drift")}
        except Exception:
            return None
