import React from "react";

function colorForCorr(val) {
  const clamped = Math.max(-1, Math.min(1, val || 0));
  if (clamped >= 0) {
    const alpha = 0.15 + 0.75 * clamped;
    return `rgba(56, 189, 248, ${alpha.toFixed(2)})`;
  }
  const alpha = 0.15 + 0.75 * Math.abs(clamped);
  return `rgba(244, 63, 94, ${alpha.toFixed(2)})`;
}

export default function FeatureHeatmap({ features = [], matrix = [] }) {
  if (!features.length || !matrix.length) {
    return <div className="page-subtitle">No correlation matrix available.</div>;
  }

  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ minWidth: 640, fontSize: "0.72rem" }}>
        <thead>
          <tr>
            <th>Feature</th>
            {features.map((f) => (
              <th key={f} title={f} style={{ maxWidth: 64, overflow: "hidden", textOverflow: "ellipsis" }}>
                {f.replace("missing_energy_", "met_").slice(0, 9)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {features.map((rowName, i) => (
            <tr key={rowName}>
              <td style={{ fontWeight: 600, color: "#94a3b8" }}>{rowName}</td>
              {(matrix[i] || []).map((val, j) => (
                <td
                  key={`${i}-${j}`}
                  title={`${rowName} vs ${features[j]}: ${Number(val).toFixed(3)}`}
                  style={{
                    backgroundColor: colorForCorr(val),
                    textAlign: "center",
                    fontVariantNumeric: "tabular-nums",
                    padding: "6px 4px",
                    border: "1px solid #0d1424",
                  }}
                >
                  {Number(val).toFixed(2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
