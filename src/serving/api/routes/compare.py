"""Model comparison and metadata endpoints: GET /v1/compare and GET /v1/models."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/compare")
async def compare_models(request: Request) -> dict[str, Any]:
    loader = request.app.state.loader
    bench = loader.benchmark or {}
    if bench:
        return bench

    board = loader.registry.get_leaderboard() if loader.registry else []
    return {
        "n_test_events": 0,
        "leaderboard": board,
        "roc_curves": {},
    }


@router.get("/models")
async def list_models(request: Request) -> dict[str, Any]:
    loader = request.app.state.loader
    models_info = []
    for name, model in loader.models.items():
        summary = model.summary() if hasattr(model, "summary") else {}
        prod = loader.registry.get_production(name) if loader.registry else None
        models_info.append(
            {
                "name": name,
                "is_default": name == loader.default_model,
                "is_calibrated": name in loader.calibrators,
                "n_parameters": summary.get("n_parameters"),
                "architecture": summary.get("architecture"),
                "fit_time_s": summary.get("fit_time_s"),
                "production_metrics": prod.get("metrics") if prod else None,
            }
        )
    return {
        "default_model": loader.default_model,
        "count": len(models_info),
        "models": models_info,
    }
