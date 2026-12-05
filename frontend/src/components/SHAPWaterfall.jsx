import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export default function SHAPWaterfall({ shapValues = {}, topFeatures = [] }) {
  const keys = topFeatures.length > 0 ? topFeatures : Object.keys(shapValues).slice(0, 10);
  const data = keys.map((name) => ({
    feature: name,
    value: Number((shapValues[name] ?? 0).toFixed(5)),
  }));

  if (!data.length) {
    return <div className="page-subtitle">Run Explain on an event to inspect SHAP contributions.</div>;
  }

  return (
    <div style={{ width: "100%", height: 320 }}>
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" margin={{ top: 8, right: 24, left: 40, bottom: 8 }}>
          <CartesianGrid stroke="#1e2d4a" strokeDasharray="3 3" />
          <XAxis type="number" stroke="#94a3b8" tick={{ fontSize: 11 }} />
          <YAxis type="category" dataKey="feature" stroke="#e6edf7" width={140} tick={{ fontSize: 11 }} />
          <ReferenceLine x={0} stroke="#64748b" />
          <Tooltip
            contentStyle={{ backgroundColor: "#0d1424", border: "1px solid #1e2d4a", borderRadius: 8 }}
            formatter={(val) => [`${val >= 0 ? "+" : ""}${val}`, "SHAP impact"]}
          />
          <Bar dataKey="value" radius={[4, 4, 4, 4]}>
            {data.map((entry, idx) => (
              <Cell key={`cell-${idx}`} fill={entry.value >= 0 ? "#10b981" : "#f43f5e"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
