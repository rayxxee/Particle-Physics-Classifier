"""
Post-hoc probability calibration (Platt scaling & Isotonic Regression)
and calibration diagnostics (ECE, Brier score, reliability plots).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

matplotlib.use("Agg")


def compute_ece(y_true: np.ndarray, y_scores: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_scores = np.clip(np.asarray(y_scores, dtype=np.float64), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_scores), 1)
    for i in range(n_bins):
        if i == n_bins - 1:
            in_bin = (y_scores >= bin_edges[i]) & (y_scores <= bin_edges[i + 1])
        else:
            in_bin = (y_scores >= bin_edges[i]) & (y_scores < bin_edges[i + 1])
        count = int(in_bin.sum())
        if count > 0:
            acc = float(y_true[in_bin].mean())
            conf = float(y_scores[in_bin].mean())
            ece += (count / n) * abs(acc - conf)
    return float(ece)


class ProbabilityCalibrator:
    """
    Post-hoc probability calibrator supporting Platt scaling and Isotonic regression.
    """

    def __init__(self, method: Literal["isotonic", "platt"] = "isotonic") -> None:
        if method not in ("isotonic", "platt"):
            raise ValueError(f"Unsupported calibration method: {method!r}")
        self.method = method
        self._calibrator: Any = None
        self._is_fitted = False

    def fit(self, scores: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        """Fit calibrator on validation scores and ground-truth binary labels."""
        s = np.clip(np.asarray(scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=np.int32)

        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(s, y)
            self._calibrator = iso
        else:
            logits = np.log(s / (1.0 - s)).reshape(-1, 1)
            lr = LogisticRegression(C=1.0, solver="lbfgs")
            lr.fit(logits, y)
            self._calibrator = lr

        self._is_fitted = True
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        """Transform raw scores into calibrated probabilities in [0, 1]."""
        if not self._is_fitted or self._calibrator is None:
            raise RuntimeError("ProbabilityCalibrator must be fitted before transform().")
        s = np.clip(np.asarray(scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "isotonic":
            cal = self._calibrator.transform(s)
        else:
            logits = np.log(s / (1.0 - s)).reshape(-1, 1)
            cal = self._calibrator.predict_proba(logits)[:, 1]
        return np.clip(cal, 0.0, 1.0).astype(np.float32)

    def save(self, path: str | Path) -> None:
        """Persist calibrator to disk."""
        if not self._is_fitted:
            raise RuntimeError("Cannot save unfitted ProbabilityCalibrator.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"method": self.method, "calibrator": self._calibrator}, out)

    @classmethod
    def load(cls, path: str | Path) -> "ProbabilityCalibrator":
        """Load persisted calibrator from disk."""
        payload = joblib.load(path)
        obj = cls(method=payload["method"])
        obj._calibrator = payload["calibrator"]
        obj._is_fitted = True
        return obj


def evaluate_calibration(
    y_true: np.ndarray,
    raw_scores: np.ndarray,
    cal_scores: np.ndarray,
    n_bins: int = 10,
    plot_path: str | Path | None = None,
) -> dict[str, float]:
    """Compare raw vs calibrated ECE and Brier score, optionally saving reliability plot."""
    y = np.asarray(y_true, dtype=np.float64)
    raw = np.clip(np.asarray(raw_scores, dtype=np.float64), 0.0, 1.0)
    cal = np.clip(np.asarray(cal_scores, dtype=np.float64), 0.0, 1.0)

    metrics = {
        "raw_ece": compute_ece(y, raw, n_bins=n_bins),
        "calibrated_ece": compute_ece(y, cal, n_bins=n_bins),
        "raw_brier": float(brier_score_loss(y, raw)),
        "calibrated_brier": float(brier_score_loss(y, cal)),
    }

    if plot_path is not None:
        from sklearn.calibration import calibration_curve

        frac_raw, mean_raw = calibration_curve(y, raw, n_bins=n_bins, strategy="uniform")
        frac_cal, mean_cal = calibration_curve(y, cal, n_bins=n_bins, strategy="uniform")
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect")
        ax.plot(mean_raw, frac_raw, "o-", label=f"Raw (ECE={metrics['raw_ece']:.4f})")
        ax.plot(mean_cal, frac_cal, "s-", label=f"Calibrated (ECE={metrics['calibrated_ece']:.4f})")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title("Reliability Diagram (Before vs After Calibration)")
        ax.legend()
        ax.grid(alpha=0.3)
        Path(plot_path).parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

    return metrics
