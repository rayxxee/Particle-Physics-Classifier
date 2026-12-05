import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchDataSummary } from "../api/client";
import FeatureHeatmap from "../components/FeatureHeatmap";

export default function DataExplorer() {
  const [summary, setSummary] = useState(null);
  const [selectedFeature, setSelectedFeature] = useState("");

  useEffect(() => {
    fetchDataSummary().then((res) => {
      setSummary(res);
      const keys = Object.keys(res?.histograms || {});
      if (keys.length) setSelectedFeature(keys[0]);
    });
  }, []);

  const histKeys = Object.keys(summary?.histograms || {});
  const histData = summary?.histograms?.[selectedFeature] || [];
  const pieData = [
    { name: "Signal", value: summary?.class_balance?.signal || 0 },
    { name: "Background", value: summary?.class_balance?.background || 0 },
  ];
  const topShap = (summary?.global_shap_importance || []).slice(0, 12);

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Physics Feature & Dataset Explorer</h1>
          <p className="page-subtitle">
            Signal vs background kinematic distributions, correlation structure, and global SHAP importance
          </p>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span>Signal vs Background Distribution</span>
            {histKeys.length > 0 && (
              <select
                style={{ width: 210 }}
                value={selectedFeature}
                onChange={(e) => setSelectedFeature(e.target.value)}
              >
                {histKeys.map((k) => (
                  <option key={k} value={k}>{k}</option>
                ))}
              </select>
            )}
          </div>
          {histData.length > 0 ? (
            <div style={{ width: "100%", height: 300 }}>
              <ResponsiveContainer>
                <BarChart data={histData}>
                  <CartesianGrid stroke="#1e2d4a" strokeDasharray="3 3" />
                  <XAxis dataKey="bin" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                  <YAxis stroke="#94a3b8" />
                  <Tooltip contentStyle={{ backgroundColor: "#0d1424", border: "1px solid #1e2d4a" }} />
                  <Legend />
                  <Bar dataKey="signal" fill="#10b981" fillOpacity={0.75} name="Signal" />
                  <Bar dataKey="background" fill="#f43f5e" fillOpacity={0.65} name="Background" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="page-subtitle">Connect FastAPI backend to load live reference feature histograms.</p>
          )}
        </div>

        <div className="card">
          <div className="card-title"><span>Class Balance & Global SHAP Ranking</span></div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1.6fr", gap: 12, alignItems: "center" }}>
            <div style={{ height: 260 }}>
              <ResponsiveContainer>
                <PieChart>
                  <Pie data={pieData} dataKey="value" nameKey="name" innerRadius={48} outerRadius={80} label>
                    <Cell fill="#10b981" />
                    <Cell fill="#f43f5e" />
                  </Pie>
                  <Tooltip contentStyle={{ backgroundColor: "#0d1424", border: "1px solid #1e2d4a" }} />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <div style={{ height: 280 }}>
              <ResponsiveContainer>
                <BarChart data={topShap} layout="vertical" margin={{ left: 30 }}>
                  <XAxis type="number" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                  <YAxis type="category" dataKey="feature" stroke="#e6edf7" width={120} tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ backgroundColor: "#0d1424", border: "1px solid #1e2d4a" }} />
                  <Bar dataKey="importance" fill="#38bdf8" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-title"><span>Kinematic Feature Correlation Matrix</span></div>
        <FeatureHeatmap
          features={summary?.correlation_features || []}
          matrix={summary?.correlation_matrix || []}
        />
      </div>
    </div>
  );
}
