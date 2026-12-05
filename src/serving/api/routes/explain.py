"""Explainability endpoint: POST /v1/explain."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from src.serving.api.schemas import ExplainRequest, ExplainResponse

router = APIRouter()


@router.post("/explain", response_model=ExplainResponse)
async def explain(payload: ExplainRequest, request: Request) -> ExplainResponse:
    engine = request.app.state.engine
    request_id = getattr(request.state, "request_id", "unknown")
    try:
        res = await engine.explain(
            payload.features,
            model_name=payload.model,
            top_k=payload.top_k,
            include_attention=payload.include_attention,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return ExplainResponse(**res, request_id=request_id)
