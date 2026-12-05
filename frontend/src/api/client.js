import {
  FALLBACK_COMPARE,
  FALLBACK_EXPLAIN_SUMMARY,
  FALLBACK_HEALTH,
  FALLBACK_MONITORING,
  FALLBACK_SAMPLES,
  RAW_FEATURE_NAMES,
} from "../data/fallbackData";

const API_BASE = import.meta.env.VITE_API_BASE || "";

async function requestJson(path, options = {}) {
  const resp = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!resp.ok) {
    const errText = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${errText}`);
  }
  return resp.json();
}

export async function fetchHealth() {
  try {
    return { ...(await requestJson("/v1/health")), live: true };
  } catch {
    return { ...FALLBACK_HEALTH, live: false };
  }
}

export async function fetchModels() {
  try {
    return await requestJson("/v1/models");
  } catch {
    return {
      default_model: FALLBACK_HEALTH.loaded_model,
      count: FALLBACK_HEALTH.available_models.length,
      models: FALLBACK_HEALTH.available_models.map((name) => ({ name, is_default: name === FALLBACK_HEALTH.loaded_model })),
    };
  }
}

export async function fetchCompare() {
  try {
    return await requestJson("/v1/compare");
  } catch {
    return FALLBACK_COMPARE;
  }
}

export async function fetchDataSummary() {
  try {
    return await requestJson("/v1/data/summary");
  } catch {
    return {
      class_balance: { signal: FALLBACK_COMPARE.n_signal || 76, background: FALLBACK_COMPARE.n_background || 74 },
      histograms: {},
      global_shap_importance: FALLBACK_EXPLAIN_SUMMARY.global_shap_importance || [],
      correlation_features: FALLBACK_EXPLAIN_SUMMARY.correlation_features || [],
      correlation_matrix: FALLBACK_EXPLAIN_SUMMARY.correlation_matrix || [],
      transformer_attention: FALLBACK_EXPLAIN_SUMMARY.transformer_attention || null,
      sample_events: FALLBACK_SAMPLES,
      raw_feature_names: RAW_FEATURE_NAMES,
    };
  }
}

export async function fetchMonitoringSummary() {
  try {
    return await requestJson("/v1/monitoring/summary");
  } catch {
    return FALLBACK_MONITORING;
  }
}

export async function runDriftCheck() {
  return requestJson("/v1/monitoring/check-drift", { method: "POST" });
}

export async function predictEvent(features, model) {
  return requestJson("/v1/predict", {
    method: "POST",
    body: JSON.stringify({ features, model }),
  });
}

export async function explainEvent(features, model, top_k = 10) {
  return requestJson("/v1/explain", {
    method: "POST",
    body: JSON.stringify({ features, model, top_k, include_attention: true }),
  });
}
