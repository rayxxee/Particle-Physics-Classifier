import React, { useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const COLORS = ["#38bdf8", "#10b981", "#f59e0b", "#a855f7", "#f43f5e", "#ec4899"];

export default function ROCChart({ rocCurves = {}, leaderboard = [] }) {
  const [hepMode, setHepMode] = useState(false);

  const models = useMemo(() => {
    if (leaderboard.length > 0) {
      return leaderboard.map((r) => r.model).filter((m) => rocCurves[m]);
    }
    return Object.keys(rocCurves);
  }, [rocCurves, leaderboard]);

  const chartData = useMemo(() => {
    if (!models.length) return [];
    const first = rocCurves[models[0]];
    const gridLen = (first?.fpr || []).length;
    const rows = [];
    for (let i = 0; i < gridLen; i++) {
      const fprVal = first.fpr[i];
      const row = {
        fpr: Number(fprVal.toFixed(3)),
        random: Number(fprVal.toFixed(3)),
      };
      models.forEach((m) => {
        const tprVal = rocCurves[m]?.tpr_mean?.[i] ?? 0;
        if (hepMode) {
          const rej = 1 / Math.max(fprVal, 0.005);
          row[m] = Number(Math.min(rej, 200).toFixed(2));
        } else {
          row[m] = Number(tprVal.toFixed(4));
        }
      });
      rows.push(row);
    }
    return rows;
  }, [rocCurves, models, hepMode]);

  if (!models.length) {
    return <div className="page-subtitle">No ROC curve data available yet.</div>;
  }

  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 12, alignItems: "center" }}>
        <span className="page-subtitle">
          {hepMode ? "Background Rejection (1 / FPR) vs FPR Grid" : "True Positive Rate (Signal Efficiency) vs False Positive Rate"}
        </span>
        <button className="btn" onClick={() => setHepMode((v) => !v)}>
          {hepMode ? "Standard ROC View" : "HEP 1/FPR View"}
        </button>
      </div>
      <div style={{ width: "100%", height: 340 }}>
        <ResponsiveContainer>
          <LineChart data={chartData} margin={{ top: 10, right: 20, bottom: 10, left: 0 }}>
            <CartesianGrid stroke="#1e2d4a" strokeDasharray="3 3" />
            <XAxis dataKey="fpr" stroke="#94a3b8" tick={{ fontSize: 12 }} />
            <YAxis stroke="#94a3b8" tick={{ fontSize: 12 }} domain={hepMode ? ["auto", "auto"] : [0, 1]} />
            <Tooltip
              contentStyle={{ backgroundColor: "#0d1424", border: "1px solid #1e2d4a", borderRadius: 8 }}
            />
            <Legend />
            {!hepMode && (
              <Line
                type="monotone"
                dataKey="random"
                stroke="#475569"
                strokeDasharray="4 4"
                dot={false}
                name="Random (0.50)"
              />
            )}
            {models.map((m, idx) => {
              const auc = rocCurves[m]?.auc;
              return (
                <Line
                  key={m}
                  type="monotone"
                  dataKey={m}
                  stroke={COLORS[idx % COLORS.length]}
                  strokeWidth={2.2}
                  dot={false}
                  name={auc ? `${m} (${auc.toFixed(3)})` : m}
                />
              );
            })}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
