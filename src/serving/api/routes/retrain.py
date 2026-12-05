"""Retraining endpoints: POST /v1/retrain and GET /v1/retrain/{job_id}."""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from src.serving.api.schemas import RetrainRequest, RetrainResponse

router = APIRouter()

_RETRAIN_JOBS: dict[str, dict[str, Any]] = {}


async def _execute_retrain(
    job_id: str,
    model_name: str,
    backend: str,
    n_samples: int | None,
    app: Any,
) -> None:
    _RETRAIN_JOBS[job_id]["status"] = "running"
    try:
        if backend == "colab":
            from src.pipeline.colab_runner import ColabRunner

            runner = ColabRunner()
            res = await asyncio.to_thread(runner.list_sessions)
            _RETRAIN_JOBS[job_id]["status"] = "completed"
            _RETRAIN_JOBS[job_id]["result"] = {
                "backend": "colab",
                "message": "Colab runner checked",
                "sessions": res.strip(),
            }
        else:
            from src.pipeline.training_pipeline import TrainingPipeline

            pipeline = TrainingPipeline()
            res = await asyncio.to_thread(
                pipeline.run,
                model_type=model_name,
                n_samples=n_samples,
            )
            await asyncio.to_thread(app.state.loader.load_all)
            _RETRAIN_JOBS[job_id]["status"] = "completed"
            _RETRAIN_JOBS[job_id]["result"] = res
    except Exception as exc:
        _RETRAIN_JOBS[job_id]["status"] = "failed"
        _RETRAIN_JOBS[job_id]["error"] = str(exc)
    finally:
        _RETRAIN_JOBS[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()


@router.post("/retrain", response_model=RetrainResponse)
async def trigger_retrain(payload: RetrainRequest, request: Request) -> RetrainResponse:
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    _RETRAIN_JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "model": payload.model,
        "backend": payload.backend,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    asyncio.create_task(
        _execute_retrain(job_id, payload.model, payload.backend, payload.n_samples, request.app)
    )
    return RetrainResponse(
        job_id=job_id,
        status="queued",
        model=payload.model,
        backend=payload.backend,
    )


@router.get("/retrain/{job_id}")
async def get_retrain_status(job_id: str) -> dict[str, Any]:
    if job_id not in _RETRAIN_JOBS:
        raise HTTPException(status_code=404, detail=f"Retrain job {job_id!r} not found.")
    return _RETRAIN_JOBS[job_id]
