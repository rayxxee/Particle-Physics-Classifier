"""
Prometheus metrics and rolling telemetry buffer (p50/p95/p99 latency, score feed).
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import Any

import numpy as np
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

INFERENCE_LATENCY = Histogram(
    "inference_latency_seconds",
    "Inference latency in seconds by model architecture",
    labelnames=["model"],
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

PREDICTION_SCORE = Histogram(
    "prediction_score_histogram",
    "Predicted P(signal) score distribution by model",
    labelnames=["model"],
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

REQUESTS_TOTAL = Counter(
    "requests_total",
    "Total API requests by endpoint, method, and status code",
    labelnames=["endpoint", "method", "status_code"],
)

MODEL_AUC_GAUGE = Gauge(
    "model_auc_gauge",
    "Validation/Test ROC AUC of registered models",
    labelnames=["model"],
)

DATA_DRIFT_SCORE = Gauge(
    "data_drift_score_gauge",
    "Share of features exhibiting statistically significant drift",
)


class TelemetryTracker:
    """Thread-safe rolling telemetry buffer backing Prometheus and /v1/monitoring/summary."""

    def __init__(self, max_events: int = 2000) -> None:
        self.latencies_ms: deque[float] = deque(maxlen=max_events)
        self.recent_predictions: deque[dict[str, Any]] = deque(maxlen=50)
        self.live_features: deque[list[float]] = deque(maxlen=max_events)
        self.live_scores: deque[float] = deque(maxlen=max_events)
        self.drift_history: deque[dict[str, Any]] = deque(maxlen=100)
        self.total_events_processed: int = 0
        self.start_time: float = datetime.now(timezone.utc).timestamp()

    def record_prediction(
        self,
        model: str,
        score: float,
        label: str,
        latency_ms: float,
        features: list[float] | None = None,
        request_id: str | None = None,
    ) -> None:
        INFERENCE_LATENCY.labels(model=model).observe(max(latency_ms / 1000.0, 0.0))
        PREDICTION_SCORE.labels(model=model).observe(float(np.clip(score, 0.0, 1.0)))

        self.latencies_ms.append(float(latency_ms))
        self.live_scores.append(float(score))
        self.total_events_processed += 1
        if features is not None:
            self.live_features.append([float(v) for v in features])

        self.recent_predictions.appendleft(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "request_id": request_id,
                "model": model,
                "score": round(float(score), 4),
                "label": label,
                "latency_ms": round(float(latency_ms), 3),
            }
        )

    def record_request(self, endpoint: str, method: str, status_code: int) -> None:
        REQUESTS_TOTAL.labels(
            endpoint=endpoint,
            method=method,
            status_code=str(status_code),
        ).inc()

    def set_model_auc(self, model: str, auc: float) -> None:
        MODEL_AUC_GAUGE.labels(model=model).set(float(auc))

    def record_drift(self, drift_report: dict[str, Any]) -> None:
        share = float(drift_report.get("drift_share", 0.0))
        DATA_DRIFT_SCORE.set(share)
        self.drift_history.append(
            {
                "timestamp": drift_report.get("timestamp", datetime.now(timezone.utc).isoformat()),
                "drift_share": share,
                "dataset_drift": bool(drift_report.get("dataset_drift", False)),
                "n_drifted_features": len(drift_report.get("drifted_features", [])),
            }
        )

    def latency_percentiles(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
        arr = np.asarray(self.latencies_ms, dtype=np.float64)
        return {
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "mean_ms": float(np.mean(arr)),
        }


telemetry = TelemetryTracker()


def metrics_response() -> tuple[bytes, str]:
    """Return Prometheus exposition bytes and content-type."""
    return generate_latest(), CONTENT_TYPE_LATEST
