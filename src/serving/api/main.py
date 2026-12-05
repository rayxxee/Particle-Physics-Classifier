"""
FastAPI REST backend entrypoint for the Particle Physics Event Classifier.
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from src.monitoring.prometheus_metrics import metrics_response, telemetry
from src.serving.api.model_loader import ModelLoader
from src.serving.api.routes import (
    compare,
    data,
    explain,
    health,
    monitoring,
    predict,
    retrain,
)
from src.serving.inference_engine import InferenceEngine

limiter = Limiter(
    key_func=get_remote_address,
    default_limits=["240/minute"],
    enabled=os.environ.get("TESTING", "0") != "1",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    loader = ModelLoader(
        models_dir=os.environ.get("PPC_MODELS_DIR", "models"),
        eval_dir=os.environ.get("PPC_EVAL_DIR", "eval_output"),
    )
    loader.load_all()
    app.state.loader = loader
    app.state.engine = InferenceEngine(loader)
    yield


app = FastAPI(
    title="Particle Physics Event Classifier API",
    description=(
        "Production REST API for HEP signal classification, "
        "SHAP explainability, benchmarking, and drift monitoring"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)


@app.exception_handler(RequestValidationError)
async def safe_validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return HTTP 422 safely even when invalid payloads contain NaN/Infinity."""
    import math

    def _sanitize(obj):
        if isinstance(obj, float) and not math.isfinite(obj):
            return str(obj)
        if isinstance(obj, list):
            return [_sanitize(i) for i in obj]
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        return obj

    return JSONResponse(
        status_code=422,
        content={
            "detail": _sanitize(
                jsonable_encoder(
                    exc.errors(),
                    custom_encoder={float: lambda v: str(v) if not math.isfinite(v) else v},
                )
            )
        },
    )


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    request.state.request_id = request_id
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - t0
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time"] = f"{elapsed:.6f}"
    telemetry.record_request(request.url.path, request.method, response.status_code)
    return response


@app.get("/metrics", tags=["Monitoring"])
async def prometheus_metrics() -> Response:
    payload, content_type = metrics_response()
    return Response(content=payload, media_type=content_type)


app.include_router(predict.router, prefix="/v1", tags=["Prediction"])
app.include_router(explain.router, prefix="/v1", tags=["Explainability"])
app.include_router(compare.router, prefix="/v1", tags=["Models & Comparison"])
app.include_router(retrain.router, prefix="/v1", tags=["Retraining"])
app.include_router(health.router, prefix="/v1", tags=["Health"])
app.include_router(data.router, prefix="/v1", tags=["Data"])
app.include_router(monitoring.router, prefix="/v1", tags=["Monitoring"])


def start() -> None:
    import uvicorn

    uvicorn.run("src.serving.api.main:app", host="0.0.0.0", port=8000, reload=True)
