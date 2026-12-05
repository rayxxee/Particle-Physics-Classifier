import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";

/**
 * Interactive Three.js 3D cylindrical particle detector event display.
 * Renders beam axis, CMS-like barrel wireframe, lepton track, 4 jet cones, and MET vector.
 */
export default function EventViewer({ features = [] }) {
  const mountRef = useRef(null);
  const [autoRotate, setAutoRotate] = useState(true);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 460;
    const height = 340;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#070b14");

    const camera = new THREE.PerspectiveCamera(48, width / height, 0.1, 100);
    camera.position.set(0, 4.5, 9.5);
    camera.lookAt(0, 0, 0);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const ambient = new THREE.AmbientLight(0xffffff, 0.8);
    scene.add(ambient);
    const pointLight = new THREE.PointLight(0x38bdf8, 1.5);
    pointLight.position.set(5, 8, 6);
    scene.add(pointLight);

    const group = new THREE.Group();
    scene.add(group);

    // Cylindrical detector wireframe (CMS barrel proxy)
    const barrelGeo = new THREE.CylinderGeometry(3.5, 3.5, 7.0, 24, 6, true);
    barrelGeo.rotateZ(Math.PI / 2);
    const barrelEdges = new THREE.EdgesGeometry(barrelGeo);
    const barrelWire = new THREE.LineSegments(
      barrelEdges,
      new THREE.LineBasicMaterial({ color: 0x1e3a5f, transparent: true, opacity: 0.45 })
    );
    group.add(barrelWire);

    // Beamline axis (z-axis along X in scene)
    const beamGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-4.5, 0, 0),
      new THREE.Vector3(4.5, 0, 0),
    ]);
    group.add(new THREE.Line(beamGeo, new THREE.LineBasicMaterial({ color: 0x64748b })));

    // Helper: convert (pT, eta, phi) to 3D direction vector (beam along X)
    const toVec = (pt, eta, phi, maxLen = 3.4) => {
      const len = Math.min(Math.max(Math.abs(pt) / 70, 0.8), maxLen);
      const pz = Math.tanh(Math.max(-2.5, Math.min(2.5, eta))) * len * 0.7;
      const py = Math.sin(phi) * len;
      const px = Math.cos(phi) * len;
      return new THREE.Vector3(pz, py, px);
    };

    // Lepton track (green/cyan): indices 0, 1, 2
    const lepPt = features[0] ?? 100;
    const lepEta = features[1] ?? 0.2;
    const lepPhi = features[2] ?? 1.2;
    const lepVec = toVec(lepPt, lepEta, lepPhi, 3.6);
    const lepGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), lepVec]);
    group.add(new THREE.Line(lepGeo, new THREE.LineBasicMaterial({ color: 0x10b981, linewidth: 2 })));
    const lepMarker = new THREE.Mesh(
      new THREE.SphereGeometry(0.11, 12, 12),
      new THREE.MeshStandardMaterial({ color: 0x10b981, emissive: 0x059669 })
    );
    lepMarker.position.copy(lepVec);
    group.add(lepMarker);

    // MET vector (dashed magenta): indices 3, 4
    const metMag = features[3] ?? 120;
    const metPhi = features[4] ?? 0.4;
    const metVec = toVec(metMag, 0, metPhi, 3.5);
    const metGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), metVec]);
    const metLine = new THREE.Line(
      metGeo,
      new THREE.LineDashedMaterial({ color: 0xf43f5e, dashSize: 0.25, gapSize: 0.15 })
    );
    metLine.computeLineDistances();
    group.add(metLine);

    // 4 Jet cones: indices (5..8), (9..12), (13..16), (17..20)
    [5, 9, 13, 17].forEach((idx) => {
      const pt = features[idx] ?? 0;
      if (Math.abs(pt) < 1e-3) return;
      const eta = features[idx + 1] ?? 0;
      const phi = features[idx + 2] ?? 0;
      const btag = features[idx + 3] ?? 0;
      const vec = toVec(pt, eta, phi, 3.3);
      const len = vec.length();
      const coneGeo = new THREE.ConeGeometry(0.32, len, 14, 1, true);
      coneGeo.translate(0, -len / 2, 0);
      const isBJet = btag > 0.5;
      const mat = new THREE.MeshBasicMaterial({
        color: isBJet ? 0xf59e0b : 0x38bdf8,
        wireframe: true,
        transparent: true,
        opacity: 0.78,
      });
      const cone = new THREE.Mesh(coneGeo, mat);
      cone.position.copy(vec);
      cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), vec.clone().normalize());
      group.add(cone);
    });

    // Simple drag rotation
    let dragging = false;
    let prev = { x: 0, y: 0 };
    const onDown = (e) => { dragging = true; prev = { x: e.clientX, y: e.clientY }; };
    const onUp = () => { dragging = false; };
    const onMove = (e) => {
      if (!dragging) return;
      group.rotation.y += (e.clientX - prev.x) * 0.01;
      group.rotation.x += (e.clientY - prev.y) * 0.01;
      prev = { x: e.clientX, y: e.clientY };
    };
    const dom = renderer.domElement;
    dom.addEventListener("pointerdown", onDown);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointermove", onMove);

    let animId;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      if (autoRotate && !dragging) {
        group.rotation.y += 0.005;
      }
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(animId);
      dom.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointermove", onMove);
      renderer.dispose();
    };
  }, [features, autoRotate]);

  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <span className="badge badge-green">Lepton</span>
          <span className="badge badge-amber">b-Jet Cone</span>
          <span className="badge badge-cyan">Light Jet</span>
          <span className="badge badge-rose">MET</span>
        </div>
        <button className="btn" onClick={() => setAutoRotate((r) => !r)}>
          {autoRotate ? "Pause Orbit" : "Resume Orbit"}
        </button>
      </div>
      <div
        ref={mountRef}
        style={{
          width: "100%",
          height: 340,
          borderRadius: 10,
          overflow: "hidden",
          border: "1px solid #1e2d4a",
          cursor: "grab",
        }}
      />
    </div>
  );
}
