"""
Threshold-based alerting manager with alert history and optional webhook dispatch.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import Any

import requests

from src.utils.logging_config import get_logger

log = get_logger(__name__)


class AlertManager:
    """Evaluates drift/latency thresholds and records alert history."""

    def __init__(
        self,
        drift_threshold: float = 0.05,
        latency_p95_threshold_ms: float = 250.0,
        webhook_url: str | None = None,
        max_history: int = 100,
    ) -> None:
        self.drift_threshold = drift_threshold
        self.latency_p95_threshold_ms = latency_p95_threshold_ms
        self.webhook_url = webhook_url
        self._alerts: deque[dict[str, Any]] = deque(maxlen=max_history)

    def emit(
        self,
        severity: str,
        title: str,
        message: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        alert = {
            "id": f"alt_{int(datetime.now(timezone.utc).timestamp() * 1000)}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "severity": severity,
            "title": title,
            "message": message,
            "metadata": metadata or {},
        }
        self._alerts.appendleft(alert)
        log.warning("Monitoring alert triggered", severity=severity, title=title, message=message)

        if self.webhook_url:
            try:
                requests.post(self.webhook_url, json=alert, timeout=3)
            except Exception as exc:
                log.debug("Webhook dispatch failed", error=str(exc))

        return alert

    def check_drift_alert(self, drift_report: dict[str, Any]) -> dict[str, Any] | None:
        share = float(drift_report.get("drift_share", 0.0))
        if drift_report.get("dataset_drift") or share > self.drift_threshold:
            return self.emit(
                severity="high" if share >= 0.30 else "medium",
                title="Feature Data Drift Detected",
                message=(
                    f"Drift share {share:.1%} exceeded threshold {self.drift_threshold:.1%} "
                    f"({len(drift_report.get('drifted_features', []))} features drifted)."
                ),
                metadata={
                    "drift_share": share,
                    "drifted_features": drift_report.get("drifted_features", [])[:10],
                },
            )
        return None

    def check_latency_alert(self, p95_ms: float) -> dict[str, Any] | None:
        if p95_ms > self.latency_p95_threshold_ms:
            return self.emit(
                severity="medium",
                title="High Inference Latency",
                message=(
                    f"p95 latency ({p95_ms:.1f} ms) exceeded "
                    f"{self.latency_p95_threshold_ms:.1f} ms."
                ),
                metadata={"p95_ms": p95_ms},
            )
        return None

    def get_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(self._alerts)[:limit]
