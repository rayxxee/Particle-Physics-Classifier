"""
ROC curve analysis with bootstrap uncertainty bands and multi-model comparisons.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")


def bootstrap_roc_ci(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
    n_grid: int = 100,
) -> dict[str, Any]:
    """
    Compute bootstrap ROC curve confidence bands (68% and 95% CIs) and AUC uncertainty.
    """
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_scores, dtype=np.float64)
    rng = np.random.default_rng(seed)

    base_fpr, base_tpr, _ = roc_curve(y, s)
    base_auc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else 0.5

    fpr_grid = np.linspace(0.0, 1.0, n_grid)
    boot_tprs: list[np.ndarray] = []
    boot_aucs: list[float] = []

    n = len(y)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        sb = s[idx]
        fpr_b, tpr_b, _ = roc_curve(yb, sb)
        interp_tpr = np.interp(fpr_grid, fpr_b, tpr_b)
        interp_tpr[0] = 0.0
        boot_tprs.append(interp_tpr)
        boot_aucs.append(float(roc_auc_score(yb, sb)))

    if not boot_tprs:
        mean_tpr = np.interp(fpr_grid, base_fpr, base_tpr)
        return {
            "fpr": fpr_grid.tolist(),
            "tpr_mean": mean_tpr.tolist(),
            "tpr_ci68_low": mean_tpr.tolist(),
            "tpr_ci68_high": mean_tpr.tolist(),
            "tpr_ci95_low": mean_tpr.tolist(),
            "tpr_ci95_high": mean_tpr.tolist(),
            "auc": base_auc,
            "auc_std": 0.0,
            "auc_ci68": [base_auc, base_auc],
            "auc_ci95": [base_auc, base_auc],
        }

    tprs_arr = np.vstack(boot_tprs)
    aucs_arr = np.asarray(boot_aucs, dtype=np.float64)

    return {
        "fpr": fpr_grid.tolist(),
        "tpr_mean": np.mean(tprs_arr, axis=0).tolist(),
        "tpr_ci68_low": np.percentile(tprs_arr, 16.0, axis=0).tolist(),
        "tpr_ci68_high": np.percentile(tprs_arr, 84.0, axis=0).tolist(),
        "tpr_ci95_low": np.percentile(tprs_arr, 2.5, axis=0).tolist(),
        "tpr_ci95_high": np.percentile(tprs_arr, 97.5, axis=0).tolist(),
        "auc": base_auc,
        "auc_mean": float(np.mean(aucs_arr)),
        "auc_std": float(np.std(aucs_arr)),
        "auc_ci68": [float(np.percentile(aucs_arr, 16.0)), float(np.percentile(aucs_arr, 84.0))],
        "auc_ci95": [float(np.percentile(aucs_arr, 2.5)), float(np.percentile(aucs_arr, 97.5))],
    }


def plot_multi_model_roc(
    roc_data: dict[str, dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Plot overlaid ROC curves and HEP background rejection curves for multiple models."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    colors = ["#38bdf8", "#10b981", "#f59e0b", "#a855f7", "#ef4444", "#ec4899"]

    for i, (name, data) in enumerate(roc_data.items()):
        color = colors[i % len(colors)]
        fpr = np.asarray(data["fpr"], dtype=np.float64)
        tpr = np.asarray(data["tpr_mean"], dtype=np.float64)
        auc = data.get("auc", 0.0)
        auc_std = data.get("auc_std", 0.0)
        label = f"{name} (AUC={auc:.4f}±{auc_std:.4f})"

        axes[0].plot(fpr, tpr, lw=2, color=color, label=label)
        if "tpr_ci68_low" in data and "tpr_ci68_high" in data:
            axes[0].fill_between(
                fpr,
                data["tpr_ci68_low"],
                data["tpr_ci68_high"],
                color=color,
                alpha=0.12,
            )

        mask = fpr > 1e-5
        if np.any(mask):
            axes[1].semilogy(tpr[mask], 1.0 / fpr[mask], lw=2, color=color, label=name)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    axes[0].set_xlabel("False Positive Rate (FPR)")
    axes[0].set_ylabel("True Positive Rate (TPR)")
    axes[0].set_title("Multi-Architecture ROC Comparison (68% CI)")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Signal Efficiency (TPR)")
    axes[1].set_ylabel("Background Rejection (1 / FPR)")
    axes[1].set_title("HEP Background Rejection vs Signal Efficiency")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(alpha=0.3, which="both")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
