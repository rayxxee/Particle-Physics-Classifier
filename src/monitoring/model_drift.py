"""
Prediction score / model output distribution drift monitor.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from src.monitoring.data_drift import compute_psi


class ModelDriftMonitor:
    """Detects shifts in predicted P(signal) score distributions."""

    def __init__(self, p_value_threshold: float = 0.05, psi_threshold: float = 0.20) -> None:
        self.p_value_threshold = p_value_threshold
        self.psi_threshold = psi_threshold

    def evaluate(
        self,
        reference_scores: np.ndarray,
        current_scores: np.ndarray,
    ) -> dict[str, Any]:
        ref = np.asarray(reference_scores, dtype=np.float64)
        cur = np.asarray(current_scores, dtype=np.float64)
        if len(ref) == 0 or len(cur) == 0:
            return {
                "score_drift": False,
                "ks_pvalue": 1.0,
                "psi": 0.0,
                "wasserstein": 0.0,
                "signal_rate_delta": 0.0,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        ks_stat, p_val = ks_2samp(ref, cur)
        psi_val = compute_psi(ref, cur)
        w_dist = float(wasserstein_distance(ref, cur))
        ref_sig_rate = float(np.mean(ref >= 0.5))
        cur_sig_rate = float(np.mean(cur >= 0.5))
        rate_delta = cur_sig_rate - ref_sig_rate

        drifted = bool(p_val < self.p_value_threshold or psi_val > self.psi_threshold)
        return {
            "score_drift": drifted,
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(p_val),
            "psi": float(psi_val),
            "wasserstein": w_dist,
            "reference_signal_rate": ref_sig_rate,
            "current_signal_rate": cur_sig_rate,
            "signal_rate_delta": float(rate_delta),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
