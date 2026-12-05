"""Health probe endpoint: GET /v1/health."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Request

from src.monitoring.prometheus_metrics import telemetry
from src.serving.api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    loader = request.app.state.loader
    uptime_s = max(0.0, datetime.now(timezone.utc).timestamp() - telemetry.start_time)
    return HealthResponse(
        status="ok",
        loaded_model=loader.default_model,
        available_models=sorted(loader.models.keys()),
        uptime_s=round(uptime_s, 2),
        total_events_processed=telemetry.total_events_processed,
        training_source=loader.feature_metadata.get("training_source", "unknown"),
    )
