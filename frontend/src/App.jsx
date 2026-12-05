import React from "react";
import { BrowserRouter, NavLink, Route, Routes } from "react-router-dom";
import { Activity, Atom, BarChart3, Database, LayoutDashboard, Zap } from "lucide-react";
import Dashboard from "./pages/Dashboard";
import LiveInference from "./pages/LiveInference";
import ModelCompare from "./pages/ModelCompare";
import DataExplorer from "./pages/DataExplorer";
import Monitoring from "./pages/Monitoring";

export default function App() {
  return (
    <BrowserRouter>
      <div className="layout">
        <aside className="sidebar">
          <div className="brand">
            <Atom size={28} color="#38bdf8" />
            <div>
              <div className="brand-title">HEP Classifier</div>
              <div className="brand-sub">CERN / HIGGS Platform</div>
            </div>
          </div>

          <NavLink to="/" end className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <LayoutDashboard size={17} /> Dashboard
          </NavLink>
          <NavLink to="/inference" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <Zap size={17} /> Live Inference
          </NavLink>
          <NavLink to="/compare" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <BarChart3 size={17} /> Model Comparison
          </NavLink>
          <NavLink to="/explorer" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <Database size={17} /> Data Explorer
          </NavLink>
          <NavLink to="/monitoring" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <Activity size={17} /> Monitoring & Drift
          </NavLink>
        </aside>

        <main className="main-content">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/inference" element={<LiveInference />} />
            <Route path="/compare" element={<ModelCompare />} />
            <Route path="/explorer" element={<DataExplorer />} />
            <Route path="/monitoring" element={<Monitoring />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}
