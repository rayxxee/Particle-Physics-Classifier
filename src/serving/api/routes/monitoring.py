"""Monitoring and drift endpoints: GET /v1/monitoring/summary & POST /v1/monitoring/check-drift."""

from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from src.monitoring.alerting import AlertManager
from src.monitoring.data_drift import DataDriftDetector
from src.monitoring.model_drift import ModelDriftMonitor
from src.monitoring.prometheus_metrics import telemetry

router = APIRouter()
_ALERT_MANAGER = AlertManager(drift_threshold=0.05)


@router.get("/monitoring/summary")
async def monitoring_summary(request: Request) -> dict[str, Any]:
    return {
        "latency": telemetry.latency_percentiles(),
        "total_events_processed": telemetry.total_events_processed,
        "live_buffer_size": len(telemetry.live_features),
        "recent_predictions": list(telemetry.recent_predictions)[:20],
        "drift_history": list(telemetry.drift_history),
        "alerts": _ALERT_MANAGER.get_alerts(limit=30),
    }


@router.post("/monitoring/check-drift")
async def check_drift(request: Request, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    loader = request.app.state.loader
    if loader.reference_df is None or loader.reference_df.empty:
        raise HTTPException(status_code=400, detail="Reference dataset not loaded.")

    ref_cols = [c for c in loader.reference_df.columns if c != "label"]
    if payload and "events" in payload:
        cur_df = pd.DataFrame(payload["events"], columns=ref_cols[: len(payload["events"][0])])
    elif len(telemetry.live_features) >= 5:
        arr = list(telemetry.live_features)
        cur_df = pd.DataFrame(arr, columns=ref_cols[: len(arr[0])])
    else:
        # Use a small bootstrap slice of reference sample when no live buffer yet
        cur_df = loader.reference_df[ref_cols].sample(
            n=min(100, len(loader.reference_df)), random_state=42
        )

    detector = DataDriftDetector()
    report = detector.detect(loader.reference_df, cur_df)
    telemetry.record_drift(report)

    alert = _ALERT_MANAGER.check_drift_alert(report)
    lat = telemetry.latency_percentiles()
    _ALERT_MANAGER.check_latency_alert(lat["p95_ms"])

    score_drift = None
    if len(telemetry.live_scores) >= 5:
        score_mon = ModelDriftMonitor()
        # Compare live scores vs uniform/reference baseline
        score_drift = score_mon.evaluate(
            loader.reference_df.index.to_numpy() % 2,
            list(telemetry.live_scores),
        )

    return {
        "data_drift": report,
        "score_drift": score_drift,
        "alert_triggered": alert,
    }
