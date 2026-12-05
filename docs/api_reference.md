# FastAPI REST API Reference

Base URL: `http://localhost:8000` (OpenAPI docs at `/docs`). Every response includes `X-Request-ID` and `X-Process-Time` headers.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/v1/health` | Liveness status, active default model, loaded models, uptime, event counter |
| `GET` | `/v1/models` | List loaded model architectures, parameter counts, calibration status, registry metrics |
| `GET` | `/v1/compare` | Benchmark leaderboard (ROC AUC ± CI, AP, Punzi FOM, ECE, latency) + ROC curve points |
| `POST` | `/v1/predict` | Single-event inference (`28` raw or `35` engineered floats) with LRU cache |
| `POST` | `/v1/predict/batch` | Async batch inference (up to 5,000 events per call) |
| `POST` | `/v1/explain` | SHAP attributions + human-readable HEP physics explanations + Transformer attention |
| `GET` | `/v1/data/summary` | Reference histograms, class balance, global SHAP importances, correlation matrix |
| `GET` | `/v1/monitoring/summary` | Latency percentiles (`p50`/`p95`/`p99`), drift timeline, recent predictions, alerts |
| `POST` | `/v1/monitoring/check-drift` | Run KS/PSI/Evidently drift evaluation on live buffer or custom payload |
| `POST` | `/v1/retrain` | Trigger async retraining job (`backend`: `"local"` or `"colab"`) |
| `GET` | `/v1/retrain/{job_id}` | Poll asynchronous retraining job status |
| `GET` | `/metrics` | Prometheus text exposition metrics |

## Example Request

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [118.8, -0.1, 1.66, 244.7, 0.08, 43.8, -2.1, 2.09, 0.31, 155.1, -2.37, 2.41, 0.02, 65.6, 2.01, 1.18, 0.71, 0, 0, 0, 0, 173.3, 360.8, 103.9, 344.2, 82.5, 143.8, 944.1], "model": "xgboost"}'
```
