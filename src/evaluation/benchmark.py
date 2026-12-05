"""
Head-to-head benchmarking across all model architectures with HEP + ML metrics.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from src.evaluation.calibration import compute_ece
from src.evaluation.roc_analysis import bootstrap_roc_ci, plot_multi_model_roc
from src.utils.logging_config import get_logger

log = get_logger(__name__)


def signal_significance(s: float, b: float) -> float:
    """Discovery significance Z = S / sqrt(B)."""
    return float(s / np.sqrt(max(b, 1e-10)))


def punzi_figure_of_merit(signal_eff: float, b: float, sigma: float = 5.0) -> float:
    """Punzi Figure of Merit: signal_eff / (sigma / 2 + sqrt(B))."""
    return float(signal_eff / (sigma / 2.0 + np.sqrt(max(b, 1e-10))))


def background_rejection_at_fpr(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    target_fpr: float = 0.01,
) -> dict[str, float]:
    """Compute signal efficiency (TPR) and background rejection (1/FPR) near target_fpr."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    idx = int(np.argmin(np.abs(fpr - target_fpr)))
    eff = float(tpr[idx])
    fpr_val = max(float(fpr[idx]), 1e-6)
    return {
        "signal_eff_at_target_fpr": eff,
        "background_rejection": float(1.0 / fpr_val),
        "actual_fpr": float(fpr[idx]),
    }


class ModelBenchmark:
    """
    Head-to-head benchmark suite comparing multiple fitted models on identical test data.
    """

    def __init__(self, output_dir: str | Path = "eval_output") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def compare(
        self,
        models: dict[str, Any],
        X_test: Any,
        y_test: Any,
        n_bootstrap: int = 200,
        significance_sigma: float = 5.0,
        target_fpr: float = 0.01,
    ) -> dict[str, Any]:
        """
        Evaluate and rank all provided fitted models on (X_test, y_test).
        Exports `benchmark_leaderboard.json` and `multi_model_roc.png`.
        """
        y_np = np.asarray(y_test, dtype=np.int32)
        n_events = len(y_np)
        n_signal_total = max(int((y_np == 1).sum()), 1)

        leaderboard: list[dict[str, Any]] = []
        roc_curves: dict[str, dict[str, Any]] = {}

        for name, model in models.items():
            # Measure single-event & batch latency
            sample_batch = X_test[: min(1000, n_events)]
            t0 = time.perf_counter()
            scores = np.asarray(model.predict_proba(X_test), dtype=np.float32)
            full_ms = (time.perf_counter() - t0) * 1000.0

            t_batch = time.perf_counter()
            _ = model.predict_proba(sample_batch)
            batch_ms = (time.perf_counter() - t_batch) * 1000.0

            latency_per_event_ms = full_ms / max(n_events, 1)
            latency_1k_ms = (batch_ms / max(len(sample_batch), 1)) * 1000.0

            roc_ci = bootstrap_roc_ci(y_np, scores, n_bootstrap=n_bootstrap, n_grid=80)
            ap = float(average_precision_score(y_np, scores)) if len(np.unique(y_np)) > 1 else 0.5
            brier = float(brier_score_loss(y_np, np.clip(scores, 0.0, 1.0)))
            ece = compute_ece(y_np, scores)

            # Threshold sweep for Punzi FOM & S/sqrt(B)
            thresholds = np.linspace(0.05, 0.95, 91)
            best_fom = 0.0
            best_z = 0.0
            best_thresh = 0.5
            for t in thresholds:
                preds = scores >= t
                s_pass = float(((preds) & (y_np == 1)).sum())
                b_pass = float(((preds) & (y_np == 0)).sum())
                sig_eff = s_pass / n_signal_total
                fom = punzi_figure_of_merit(sig_eff, b_pass, sigma=significance_sigma)
                z = signal_significance(s_pass, b_pass)
                if fom > best_fom:
                    best_fom = fom
                    best_thresh = float(t)
                if z > best_z:
                    best_z = z

            np_wp = background_rejection_at_fpr(y_np, scores, target_fpr=target_fpr)
            summary = model.summary() if hasattr(model, "summary") else {}

            entry = {
                "model": name,
                "roc_auc": float(roc_ci["auc"]),
                "auc_std": float(roc_ci["auc_std"]),
                "auc_ci68": roc_ci["auc_ci68"],
                "average_precision": ap,
                "brier_score": brier,
                "ece": ece,
                "best_punzi_fom": float(best_fom),
                "best_punzi_threshold": float(best_thresh),
                "max_significance": float(best_z),
                "signal_eff_at_1pct_fpr": np_wp["signal_eff_at_target_fpr"],
                "background_rejection_at_1pct_fpr": np_wp["background_rejection"],
                "n_parameters": summary.get("n_parameters"),
                "fit_time_s": summary.get("fit_time_s"),
                "latency_ms_per_event": float(latency_per_event_ms),
                "latency_ms_per_1k": float(latency_1k_ms),
            }
            leaderboard.append(entry)
            roc_curves[name] = roc_ci

        leaderboard.sort(key=lambda r: r["roc_auc"], reverse=True)
        for rank, row in enumerate(leaderboard, start=1):
            row["rank"] = rank

        roc_plot = plot_multi_model_roc(roc_curves, self.output_dir / "multi_model_roc.png")

        payload = {
            "n_test_events": int(n_events),
            "n_signal": int((y_np == 1).sum()),
            "n_background": int((y_np == 0).sum()),
            "leaderboard": leaderboard,
            "roc_curves": roc_curves,
            "roc_plot_path": str(roc_plot),
        }

        out_json = self.output_dir / "benchmark_leaderboard.json"
        with open(out_json, "w") as f:
            json.dump(payload, f, indent=2)

        log.info(
            "Model benchmark complete",
            n_models=len(leaderboard),
            top_model=leaderboard[0]["model"] if leaderboard else None,
            top_auc=f"{leaderboard[0]['roc_auc']:.4f}" if leaderboard else None,
        )
        return payload
