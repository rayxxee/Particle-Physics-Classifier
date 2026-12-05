"""Pydantic v2 request and response schemas for the FastAPI serving layer."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _validate_finite_vector(values: list[float]) -> list[float]:
    if len(values) not in (28, 35):
        raise ValueError(f"Expected 28 raw or 35 engineered features, got {len(values)}.")
    for v in values:
        if not math.isfinite(v):
            raise ValueError("All feature values must be finite numbers (no NaN/Inf).")
    return values


class PredictRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    features: list[float] = Field(
        ..., description="28 raw HIGGS features or 35 engineered features."
    )
    model: str | None = Field(
        default=None, description="Model architecture name (defaults to Production)."
    )

    @field_validator("features")
    @classmethod
    def check_features(cls, v: list[float]) -> list[float]:
        return _validate_finite_vector(v)


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    score: float
    raw_score: float
    label: str
    confidence: str
    model: str
    latency_ms: float
    cached: bool
    request_id: str


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    events: list[list[float]] = Field(..., min_length=1, max_length=5000)
    model: str | None = Field(default=None)

    @field_validator("events")
    @classmethod
    def check_events(cls, events: list[list[float]]) -> list[list[float]]:
        for row in events:
            _validate_finite_vector(row)
        return events


class BatchPredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model: str
    predictions: list[float]
    labels: list[str]
    latencies_ms: list[float]
    total_latency_ms: float
    request_id: str


class ExplainRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    features: list[float]
    model: str | None = Field(default="xgboost")
    top_k: int = Field(default=8, ge=1, le=35)
    include_attention: bool = Field(default=True)

    @field_validator("features")
    @classmethod
    def check_features(cls, v: list[float]) -> list[float]:
        return _validate_finite_vector(v)


class ExplainResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model: str
    score: float
    label: str
    shap_values: dict[str, float]
    top_features: list[str]
    physics_notes: list[str]
    attention: dict[str, Any] | None = None
    request_id: str


class RetrainRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model: str = Field(default="mlp")
    backend: Literal["local", "colab"] = Field(default="local")
    n_samples: int | None = Field(default=None, ge=100)


class RetrainResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    job_id: str
    status: str
    model: str
    backend: str


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    loaded_model: str
    available_models: list[str]
    uptime_s: float
    total_events_processed: int
    training_source: str
