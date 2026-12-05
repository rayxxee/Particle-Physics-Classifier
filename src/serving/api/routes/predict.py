"""Prediction endpoints: POST /v1/predict and POST /v1/predict/batch."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from src.monitoring.prometheus_metrics import telemetry
from src.serving.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    PredictRequest,
    PredictResponse,
)

router = APIRouter()


@router.post("/predict", response_model=PredictResponse)
async def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    engine = request.app.state.engine
    request_id = getattr(request.state, "request_id", "unknown")
    try:
        res = await engine.predict(payload.features, payload.model)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    X_mat, _ = engine.prepare_features(payload.features)
    telemetry.record_prediction(
        model=res["model"],
        score=res["score"],
        label=res["label"],
        latency_ms=res["latency_ms"],
        features=X_mat[0].tolist(),
        request_id=request_id,
    )
    return PredictResponse(**res, request_id=request_id)


@router.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    engine = request.app.state.engine
    request_id = getattr(request.state, "request_id", "unknown")
    try:
        res = await engine.predict_batch(payload.events, payload.model)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    for score, lbl, lat in zip(res["predictions"], res["labels"], res["latencies_ms"]):
        telemetry.record_prediction(
            model=res["model"],
            score=score,
            label=lbl,
            latency_ms=lat,
            request_id=request_id,
        )
    return BatchPredictResponse(**res, request_id=request_id)
