import React, { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchMonitoringSummary, runDriftCheck } from "../api/client";

export default function Monitoring() {
  const [mon, setMon] = useState(null);
  const [checking, setChecking] = useState(false);
  const [lastDrift, setLastDrift] = useState(null);

  const load = () => fetchMonitoringSummary().then(setMon);

  useEffect(() => {
    load();
  }, []);

  const handleCheckDrift = async () => {
    setChecking(true);
    try {
      const res = await runDriftCheck();
      setLastDrift(res);
      await load();
    } finally {
      setChecking(false);
    }
  };

  const lat = mon?.latency || { p50_ms: 0, p95_ms: 0, p99_ms: 0, mean_ms: 0 };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Monitoring & Data Drift</h1>
          <p className="page-subtitle">
            Prometheus latency percentiles, KS/PSI/Evidently covariate drift tracking, and automated alerts
          </p>
        </div>
        <button className="btn btn-primary" onClick={handleCheckDrift} disabled={checking}>
          <RefreshCw size={16} /> {checking ? "Running Drift Check..." : "Run Drift Check"}
        </button>
      </div>

      <div className="grid-4">
        <div className="card">
          <div className="kpi-label">Latency p50</div>
          <div className="kpi-value">{lat.p50_ms.toFixed(2)} ms</div>
        </div>
        <div className="card">
          <div className="kpi-label">Latency p95</div>
          <div className="kpi-value">{lat.p95_ms.toFixed(2)} ms</div>
        </div>
        <div className="card">
          <div className="kpi-label">Latency p99</div>
          <div className="kpi-value">{lat.p99_ms.toFixed(2)} ms</div>
        </div>
        <div className="card">
          <div className="kpi-label">Live Buffer</div>
          <div className="kpi-value">{mon?.live_buffer_size ?? 0}</div>
          <div className="kpi-meta">Events queued for drift</div>
        </div>
      </div>

      {lastDrift?.data_drift && (
        <div className="card" style={{ marginBottom: 24 }}>
          <div className="card-title">
            <span>Latest Drift Scan ({lastDrift.data_drift.method})</span>
            <span className={`badge ${lastDrift.data_drift.dataset_drift ? "badge-rose" : "badge-green"}`}>
              {lastDrift.data_drift.dataset_drift ? "DRIFT DETECTED" : "NO SIGNIFICANT DRIFT"}
            </span>
          </div>
          <p className="page-subtitle">
            Drifted features: {lastDrift.data_drift.n_drifted_features} / {lastDrift.data_drift.n_features} (
            {(lastDrift.data_drift.drift_share * 100).toFixed(1)}%)
          </p>
        </div>
      )}

      <div className="grid-2">
        <div className="card">
          <div className="card-title"><span>Drift Share Over Time</span></div>
          <div style={{ width: "100%", height: 280 }}>
            <ResponsiveContainer>
              <LineChart data={mon?.drift_history || []}>
                <CartesianGrid stroke="#1e2d4a" strokeDasharray="3 3" />
                <XAxis dataKey="timestamp" stroke="#94a3b8" tick={false} />
                <YAxis stroke="#94a3b8" domain={[0, 1]} />
                <Tooltip contentStyle={{ backgroundColor: "#0d1424", border: "1px solid #1e2d4a" }} />
                <Line type="monotone" dataKey="drift_share" stroke="#f59e0b" strokeWidth={2.5} name="Drift Share" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-title"><span>Alert History</span></div>
          {(mon?.alerts || []).length === 0 ? (
            <p className="page-subtitle">No alerts triggered. System operating within drift & latency budgets.</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>Severity</th>
                  <th>Title</th>
                  <th>Message</th>
                </tr>
              </thead>
              <tbody>
                {mon.alerts.map((a) => (
                  <tr key={a.id}>
                    <td><span className="badge badge-rose">{a.severity}</span></td>
                    <td>{a.title}</td>
                    <td>{a.message}</td>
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
