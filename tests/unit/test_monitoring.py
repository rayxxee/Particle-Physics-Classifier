"""Unit tests for Prometheus telemetry, data/model drift, and alerting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.monitoring.alerting import AlertManager
from src.monitoring.data_drift import DataDriftDetector, compute_psi
from src.monitoring.model_drift import ModelDriftMonitor
from src.monitoring.prometheus_metrics import TelemetryTracker, metrics_response


def test_data_drift_detector_identical_vs_shifted():
    rng = np.random.default_rng(42)
    ref = pd.DataFrame({f"f{i}": rng.normal(0, 1, size=300) for i in range(6)})
    cur_same = pd.DataFrame({f"f{i}": rng.normal(0, 1, size=300) for i in range(6)})
    cur_shift = pd.DataFrame({f"f{i}": rng.normal(3.5, 1, size=300) for i in range(6)})

    detector = DataDriftDetector(p_value_threshold=0.01, drift_share_threshold=0.30)
    res_same = detector.detect(ref, cur_same)
    assert res_same["dataset_drift"] is False

    res_shift = detector.detect(ref, cur_shift)
    assert res_shift["dataset_drift"] is True
    assert res_shift["drift_share"] > 0.5
    assert len(res_shift["drifted_features"]) >= 4
    assert compute_psi(ref["f0"].to_numpy(), cur_shift["f0"].to_numpy()) > 0.25


def test_model_drift_monitor():
    rng = np.random.default_rng(1)
    ref_scores = rng.uniform(0.1, 0.5, size=300)
    cur_shifted = rng.uniform(0.6, 0.99, size=300)

    mon = ModelDriftMonitor()
    res = mon.evaluate(ref_scores, cur_shifted)
    assert res["score_drift"] is True
    assert res["signal_rate_delta"] > 0.5


def test_alert_manager_and_telemetry():
    am = AlertManager(drift_threshold=0.1, latency_p95_threshold_ms=50.0)
    alert = am.check_drift_alert(
        {"dataset_drift": True, "drift_share": 0.4, "drifted_features": ["f0"]}
    )
    assert alert is not None
    assert am.check_latency_alert(75.0) is not None
    assert len(am.get_alerts()) == 2

    tracker = TelemetryTracker()
    tracker.record_prediction("mlp", 0.85, "signal", 12.5, features=[0.1, 0.2])
    tracker.record_prediction("mlp", 0.25, "background", 22.5, features=[0.3, 0.4])
    lat = tracker.latency_percentiles()
    assert lat["p50_ms"] > 0
    payload, ctype = metrics_response()
    assert b"inference_latency_seconds" in payload
    assert "text/plain" in ctype
