import React, { useEffect, useState } from "react";
import { Activity, Cpu, Gauge, ShieldCheck } from "lucide-react";
import { fetchCompare, fetchHealth, fetchMonitoringSummary } from "../api/client";
import ROCChart from "../components/ROCChart";

export default function Dashboard() {
  const [health, setHealth] = useState(null);
  const [compare, setCompare] = useState(null);
  const [mon, setMon] = useState(null);

  useEffect(() => {
    fetchHealth().then(setHealth);
    fetchCompare().then(setCompare);
    fetchMonitoringSummary().then(setMon);
  }, []);

  const topModel = compare?.leaderboard?.[0];
  const driftLatest = mon?.drift_history?.[mon.drift_history.length - 1];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">HEP Observatory Dashboard</h1>
          <p className="page-subtitle">
            Real-time CERN/HIGGS classification platform across 5 model families (MLP, BDT, GNN, ParT, RealNVP)
          </p>
        </div>
        <span className={`badge ${health?.live ? "badge-green" : "badge-amber"}`}>
          {health?.live ? "FastAPI Live" : "Offline Snapshot"}
        </span>
      </div>

      <div className="grid-4">
        <div className="card">
          <div className="kpi-label">Top Model AUC</div>
          <div className="kpi-value">{topModel ? topModel.roc_auc.toFixed(4) : "—"}</div>
          <div className="kpi-meta">{topModel ? `${topModel.model.toUpperCase()} (Rank #1)` : "Loading"}</div>
        </div>
        <div className="card">
          <div className="kpi-label">Active Models</div>
          <div className="kpi-value">{health?.available_models?.length ?? 6}</div>
          <div className="kpi-meta">Default: {health?.loaded_model || "mlp"}</div>
        </div>
        <div className="card">
          <div className="kpi-label">Events Processed</div>
          <div className="kpi-value">{mon?.total_events_processed ?? 0}</div>
          <div className="kpi-meta">p95 Latency: {(mon?.latency?.p95_ms ?? 0).toFixed(2)} ms</div>
        </div>
        <div className="card">
          <div className="kpi-label">Drift Status</div>
          <div className="kpi-value">{driftLatest?.dataset_drift ? "ALERT" : "NOMINAL"}</div>
          <div className="kpi-meta">
            Drift share: {((driftLatest?.drift_share ?? 0) * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span><Cpu size={16} /> Multi-Architecture ROC Curves</span>
          </div>
          <ROCChart rocCurves={compare?.roc_curves} leaderboard={compare?.leaderboard} />
        </div>

        <div className="card">
          <div className="card-title">
            <span><Activity size={16} /> Recent Live Predictions</span>
            <span className="badge badge-cyan">{(mon?.recent_predictions || []).length} events</span>
          </div>
          {(mon?.recent_predictions || []).length === 0 ? (
            <p className="page-subtitle">
              No live predictions logged yet. Submit an event in Live Inference to populate telemetry.
            </p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Score</th>
                  <th>Class</th>
                  <th>Latency</th>
                </tr>
              </thead>
              <tbody>
                {mon.recent_predictions.slice(0, 8).map((p, idx) => (
                  <tr key={idx}>
                    <td>{p.model}</td>
                    <td>{Number(p.score).toFixed(4)}</td>
                    <td>
                      <span className={`badge ${p.label === "signal" ? "badge-green" : "badge-rose"}`}>
                        {p.label}
                      </span>
                    </td>
                    <td>{p.latency_ms} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}
