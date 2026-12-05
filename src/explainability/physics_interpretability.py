"""
Map SHAP feature importances back to High Energy Physics (HEP) domain explanations.
"""

from __future__ import annotations

from typing import Dict, List

# Physics descriptions for all 28 UCI HIGGS features + 7 derived kinematic features
PHYSICS_DESCRIPTIONS: Dict[str, str] = {
    # ── 21 Low-Level Detector Features ────────────────────────────────────────
    "lepton_pt": "Transverse momentum of the primary lepton (e/μ). High pT suggests decay of a heavy parent particle (W, Z, or Higgs).",
    "lepton_eta": "Pseudorapidity of the primary lepton. Central leptons (|η| < 2.4) characterize hard-scattering signal topologies.",
    "lepton_phi": "Azimuthal angle of the primary lepton in the transverse plane.",
    "missing_energy_magnitude": "Missing transverse energy (MET). Proxy for undetected neutrinos or invisible BSM particles.",
    "missing_energy_phi": "Azimuthal direction of the missing transverse energy vector.",
    "jet1_pt": "Transverse momentum of the leading jet. Hard leading jets reflect massive resonance decays.",
    "jet1_eta": "Pseudorapidity of the leading jet.",
    "jet1_phi": "Azimuthal angle of the leading jet.",
    "jet1_b_tag": "b-tagging discriminant of the leading jet. Essential for separating H→bb and top decays from light-quark QCD jets.",
    "jet2_pt": "Transverse momentum of the subleading jet.",
    "jet2_eta": "Pseudorapidity of the subleading jet.",
    "jet2_phi": "Azimuthal angle of the subleading jet.",
    "jet2_b_tag": "b-tagging discriminant of the subleading jet. High values indicate a second heavy-flavor b-jet.",
    "jet3_pt": "Transverse momentum of the third jet.",
    "jet3_eta": "Pseudorapidity of the third jet.",
    "jet3_phi": "Azimuthal angle of the third jet.",
    "jet3_b_tag": "b-tagging discriminant of the third jet.",
    "jet4_pt": "Transverse momentum of the fourth jet.",
    "jet4_eta": "Pseudorapidity of the fourth jet.",
    "jet4_phi": "Azimuthal angle of the fourth jet.",
    "jet4_b_tag": "b-tagging discriminant of the fourth jet.",
    # ── 7 Original HIGGS High-Level Invariant Mass Features ──────────────────
    "m_jj": "Invariant mass of the two leading jets. Captures dijet resonances such as hadronic W/Z decays.",
    "m_jjj": "Invariant mass of the three leading jets. Sensitive to hadronic top quark decays (t → bqq').",
    "m_lv": "Invariant mass proxy of the lepton + neutrino system (W → lν candidate).",
    "m_jlv": "Invariant mass of leading jet + lepton + neutrino, sensitive to semileptonic top decays (t → blν).",
    "m_bb": "Invariant mass of the two b-tagged jets. A peak near 125 GeV is the signature of H → bb decay.",
    "m_wbb": "Invariant mass of the W boson candidate plus two b-jets, sensitive to single/pair heavy resonance chains.",
    "m_wwbb": "Full invariant mass of the WW + bb system, strongly separating exotic Higgs cascades from ttbar background.",
    # ── 7 Derived High-Level Physics Features ─────────────────────────────────
    "transverse_mass_lv": "Transverse mass M_T(lepton, MET). Bounded near M_W ≈ 80.4 GeV for real W → lν decays.",
    "delta_r_lepton_jet1": "Angular separation ΔR(lepton, jet1) in (η, φ). Separates isolated signal leptons from jet-embedded fakes.",
    "delta_r_jet1_jet2": "Angular separation ΔR(jet1, jet2). Small ΔR indicates boosted dijet decays; large ΔR reflects back-to-back topologies.",
    "delta_phi_lepton_met": "Azimuthal separation |Δφ(lepton, MET)|. Near π for back-to-back W decays or small for boosted topologies.",
    "ht": "Scalar sum of jet transverse momenta (H_T). Measures total hadronic energy scale of the collision.",
    "met_significance": "MET / √H_T significance. Distinguishes genuine invisible particles from jet-energy mismeasurement.",
    "centrality": "Event centrality H_T / E_total. Heavy resonance decays produce more central, spherical energy deposition.",
}


def interpret_shap_physics(
    shap_values: dict[str, float],
    feature_names: List[str],
    top_k: int = 3,
) -> List[str]:
    """
    Map top SHAP features back to human-readable HEP physics explanations.
    """
    sorted_features = sorted(
        feature_names,
        key=lambda f: abs(shap_values.get(f, 0.0)),
        reverse=True,
    )

    explanations: list[str] = []
    for f in sorted_features[:top_k]:
        val = float(shap_values.get(f, 0.0))
        direction = "signal-like" if val > 0 else "background-like"
        desc = PHYSICS_DESCRIPTIONS.get(f, f"Feature {f} contributes to the event score.")
        explanations.append(f"**{f}** ({val:+.4f}) pushed the prediction towards {direction}. {desc}")

    return explanations
