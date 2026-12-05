import React, { useEffect, useMemo, useState } from "react";
import { ArrowUpDown } from "lucide-react";
import { fetchCompare } from "../api/client";
import ROCChart from "../components/ROCChart";

export default function ModelCompare() {
  const [data, setData] = useState({ leaderboard: [], roc_curves: {} });
  const [sortKey, setSortKey] = useState("roc_auc");
  const [sortAsc, setSortAsc] = useState(false);

  useEffect(() => {
    fetchCompare().then(setData);
  }, []);

  const sortedRows = useMemo(() => {
    const rows = [...(data.leaderboard || [])];
    rows.sort((a, b) => {
      const av = a[sortKey] ?? 0;
      const bv = b[sortKey] ?? 0;
      return sortAsc ? av - bv : bv - av;
    });
    return rows;
  }, [data.leaderboard, sortKey, sortAsc]);

  const toggleSort = (key) => {
    if (sortKey === key) setSortAsc(!sortAsc);
    else {
      setSortKey(key);
      setSortAsc(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Model Zoo Benchmark Comparison</h1>
          <p className="page-subtitle">
            Head-to-head evaluation on {data.n_test_events || 0} held-out events with bootstrap uncertainty & HEP Punzi FOM
          </p>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 24 }}>
        <div className="card-title"><span>Overlaid ROC & Background Rejection Curves</span></div>
        <ROCChart rocCurves={data.roc_curves} leaderboard={data.leaderboard} />
      </div>

      <div className="card">
        <div className="card-title"><span>Architecture Leaderboard (Click headers to sort)</span></div>
        <div style={{ overflowX: "auto" }}>
          <table>
            <thead>
              <tr>
                <th onClick={() => toggleSort("rank")}>Rank <ArrowUpDown size={12} /></th>
                <th>Model</th>
                <th onClick={() => toggleSort("roc_auc")}>ROC AUC <ArrowUpDown size={12} /></th>
                <th onClick={() => toggleSort("average_precision")}>PR AP <ArrowUpDown size={12} /></th>
                <th onClick={() => toggleSort("best_punzi_fom")}>Punzi FOM <ArrowUpDown size={12} /></th>
                <th onClick={() => toggleSort("ece")}>ECE <ArrowUpDown size={12} /></th>
                <th onClick={() => toggleSort("latency_ms_per_1k")}>Latency / 1k <ArrowUpDown size={12} /></th>
                <th onClick={() => toggleSort("fit_time_s")}>Train Time <ArrowUpDown size={12} /></th>
                <th>Params</th>
              </tr>
            </thead>
            <tbody>
              {sortedRows.map((row) => (
                <tr key={row.model}>
                  <td>#{row.rank}</td>
                  <td><span className="badge badge-cyan">{row.model}</span></td>
                  <td>
                    {Number(row.roc_auc).toFixed(4)} ± {Number(row.auc_std || 0).toFixed(4)}
                  </td>
                  <td>{Number(row.average_precision).toFixed(4)}</td>
                  <td>{Number(row.best_punzi_fom).toFixed(4)}</td>
                  <td>{Number(row.ece).toFixed(4)}</td>
                  <td>{Number(row.latency_ms_per_1k).toFixed(2)} ms</td>
                  <td>{row.fit_time_s != null ? `${Number(row.fit_time_s).toFixed(2)} s` : "—"}</td>
                  <td>{row.n_parameters != null ? row.n_parameters.toLocaleString() : "Trees"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
