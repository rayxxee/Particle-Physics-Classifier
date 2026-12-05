"""Data explorer summary endpoint: GET /v1/data/summary."""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/data/summary")
async def data_summary(request: Request) -> dict[str, Any]:
    loader = request.app.state.loader
    ref_df = loader.reference_df
    exp_summary = loader.explainability_summary or {}

    histograms: dict[str, Any] = {}
    class_balance = {"signal": 0, "background": 0}

    if ref_df is not None and not ref_df.empty:
        if "label" in ref_df.columns:
            class_balance["signal"] = int((ref_df["label"] == 1).sum())
            class_balance["background"] = int((ref_df["label"] == 0).sum())

        top_cols = [
            item["feature"]
            for item in exp_summary.get("global_shap_importance", [])[:8]
            if item["feature"] in ref_df.columns
        ]
        if not top_cols:
            top_cols = [c for c in ref_df.columns if c != "label"][:8]

        for col in top_cols:
            vals = ref_df[col].dropna().to_numpy()
            if len(vals) == 0:
                continue
            lo, hi = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
            if hi <= lo:
                hi = lo + 1.0
            edges = np.linspace(lo, hi, 17)
            sig_vals = (
                ref_df.loc[ref_df["label"] == 1, col].dropna().to_numpy()
                if "label" in ref_df
                else vals
            )
            bkg_vals = (
                ref_df.loc[ref_df["label"] == 0, col].dropna().to_numpy()
                if "label" in ref_df
                else vals
            )
            sig_cnt, _ = np.histogram(sig_vals, bins=edges)
            bkg_cnt, _ = np.histogram(bkg_vals, bins=edges)

            histograms[col] = [
                {
                    "bin": f"{(edges[i] + edges[i + 1]) / 2:.2f}",
                    "signal": int(sig_cnt[i]),
                    "background": int(bkg_cnt[i]),
                }
                for i in range(len(sig_cnt))
            ]

    return {
        "class_balance": class_balance,
        "histograms": histograms,
        "global_shap_importance": exp_summary.get("global_shap_importance", []),
        "correlation_features": exp_summary.get("correlation_features", []),
        "correlation_matrix": exp_summary.get("correlation_matrix", []),
        "transformer_attention": exp_summary.get("transformer_attention"),
        "sample_events": loader.sample_events,
        "raw_feature_names": loader.feature_metadata.get("raw_feature_names", []),
    }
