import React, { useEffect, useState } from "react";
import { Sparkles, Zap } from "lucide-react";
import { explainEvent, fetchModels, predictEvent } from "../api/client";
import { FALLBACK_SAMPLES, RAW_FEATURE_NAMES } from "../data/fallbackData";
import EventViewer from "../components/EventViewer";
import SHAPWaterfall from "../components/SHAPWaterfall";

export default function LiveInference() {
  const [features, setFeatures] = useState(() => [...(FALLBACK_SAMPLES.signal || new Array(28).fill(0))]);
  const [models, setModels] = useState(["mlp", "xgboost", "lightgbm", "gnn", "transformer", "normalizing_flow"]);
  const [selectedModel, setSelectedModel] = useState("xgboost");
  const [prediction, setPrediction] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    fetchModels().then((res) => {
      if (res?.models?.length) {
        setModels(res.models.map((m) => m.name));
        if (res.default_model) setSelectedModel(res.default_model);
      }
    });
  }, []);

  const handlePredictAndExplain = async () => {
    setLoading(true);
    setError("");
    try {
      const [pred, exp] = await Promise.all([
        predictEvent(features, selectedModel),
        explainEvent(features, selectedModel, 10),
      ]);
      setPrediction(pred);
      setExplanation(exp);
    } catch (err) {
      setError(err.message || "Inference request failed. Is FastAPI running on port 8000?");
    } finally {
      setLoading(false);
    }
  };

  const loadPreset = (type) => {
    const vec = FALLBACK_SAMPLES[type];
    if (vec) setFeatures([...vec]);
  };

  const scorePct = prediction ? Math.round(prediction.score * 100) : 0;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Live Collision Inference & Explainability</h1>
          <p className="page-subtitle">
            Submit 28 raw detector kinematics for calibrated inference, SHAP physics attribution, and 3D event geometry
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button className="btn" onClick={() => loadPreset("signal")}>Load Sample Signal</button>
          <button className="btn" onClick={() => loadPreset("background")}>Load Sample Background</button>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span>Event 4-Vectors & High-Level Observables (28)</span>
          </div>
          <div style={{ display: "flex", gap: 12, marginBottom: 14, alignItems: "flex-end" }}>
            <div style={{ flex: 1 }}>
              <label className="field-label">Model Architecture</label>
              <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>
                {models.map((m) => (
                  <option key={m} value={m}>{m}</option>
                ))}
              </select>
            </div>
            <button className="btn btn-primary" onClick={handlePredictAndExplain} disabled={loading}>
              <Zap size={16} /> {loading ? "Evaluating..." : "Predict & Explain"}
            </button>
          </div>
          {error && <div className="badge badge-rose" style={{ marginBottom: 12 }}>{error}</div>}
          <div className="feature-grid">
            {RAW_FEATURE_NAMES.map((name, idx) => (
              <div key={name}>
                <label className="field-label" title={name}>{name}</label>
                <input
                  type="number"
                  step="any"
                  value={features[idx] ?? 0}
                  onChange={(e) => {
                    const next = [...features];
                    next[idx] = parseFloat(e.target.value) || 0;
                    setFeatures(next);
                  }}
                />
              </div>
            ))}
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <div className="card">
            <div className="card-title">
              <span>Classification Gauge</span>
              {prediction && (
                <span className={`badge ${prediction.label === "signal" ? "badge-green" : "badge-rose"}`}>
                  {prediction.label.toUpperCase()} ({prediction.confidence})
                </span>
              )}
            </div>
            {prediction ? (
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                  <span className="kpi-value">{(prediction.score * 100).toFixed(2)}% P(Higgs Signal)</span>
                  <span className="page-subtitle">
                    {prediction.latency_ms.toFixed(2)} ms {prediction.cached ? "(cached)" : ""}
                  </span>
                </div>
                <div style={{ width: "100%", height: 14, background: "#070b14", borderRadius: 999, overflow: "hidden", border: "1px solid #1e2d4a" }}>
                  <div
                    style={{
                      width: `${scorePct}%`,
                      height: "100%",
                      background: prediction.score >= 0.5 ? "linear-gradient(90deg, #0ea5e9, #10b981)" : "linear-gradient(90deg, #f43f5e, #f59e0b)",
                      transition: "width 0.3s ease",
                    }}
                  />
                </div>
              </div>
            ) : (
              <p className="page-subtitle">Click Predict & Explain to evaluate this collision event.</p>
            )}
          </div>

          <div className="card">
            <div className="card-title"><span>3D Detector Event Display (Three.js)</span></div>
            <EventViewer features={features} />
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title"><span><Sparkles size={16} /> SHAP Feature Attribution</span></div>
          <SHAPWaterfall shapValues={explanation?.shap_values} topFeatures={explanation?.top_features} />
        </div>
        <div className="card">
          <div className="card-title"><span>Physics Domain Interpretation</span></div>
          {explanation?.physics_notes?.length ? (
            <ul style={{ display: "flex", flexDirection: "column", gap: 10, paddingLeft: 18 }}>
              {explanation.physics_notes.map((note, idx) => (
                <li key={idx} style={{ color: "#cbd5e1", lineHeight: 1.5, fontSize: "0.88rem" }}>
                  {note.replace(/\*\*/g, "")}
                </li>
              ))}
            </ul>
          ) : (
            <p className="page-subtitle">Physics interpretation notes appear here after running Explain.</p>
          )}
        </div>
      </div>
    </div>
  );
}
