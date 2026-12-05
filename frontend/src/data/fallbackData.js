import benchmarkData from "./benchmark_leaderboard.json";
import explainSummary from "./explainability_summary.json";
import sampleEvents from "./sample_events.json";

export const RAW_FEATURE_NAMES = [
  "lepton_pt", "lepton_eta", "lepton_phi",
  "missing_energy_magnitude", "missing_energy_phi",
  "jet1_pt", "jet1_eta", "jet1_phi", "jet1_b_tag",
  "jet2_pt", "jet2_eta", "jet2_phi", "jet2_b_tag",
  "jet3_pt", "jet3_eta", "jet3_phi", "jet3_b_tag",
  "jet4_pt", "jet4_eta", "jet4_phi", "jet4_b_tag",
  "m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb",
];

export const FALLBACK_COMPARE = benchmarkData;
export const FALLBACK_EXPLAIN_SUMMARY = explainSummary;
export const FALLBACK_SAMPLES = sampleEvents;

export const FALLBACK_HEALTH = {
  status: "offline-demo",
  loaded_model: benchmarkData?.leaderboard?.[0]?.model || "mlp",
  available_models: (benchmarkData?.leaderboard || []).map((r) => r.model),
  uptime_s: 0,
  total_events_processed: 0,
  training_source: "local_baseline",
};

export const FALLBACK_MONITORING = {
  latency: { p50_ms: 1.4, p95_ms: 4.8, p99_ms: 9.2, mean_ms: 2.1 },
  total_events_processed: 150,
  live_buffer_size: 0,
  recent_predictions: [],
  drift_history: [
    { timestamp: new Date().toISOString(), drift_share: 0.0, dataset_drift: false, n_drifted_features: 0 },
  ],
  alerts: [],
};
