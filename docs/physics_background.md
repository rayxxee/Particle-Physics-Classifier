# High Energy Physics Background

## Signal vs Background Process

At the Large Hadron Collider (LHC), proton-proton collisions produce showers of particles reconstructed in detectors such as CMS and ATLAS. Distinguishing rare Higgs boson production ($gg \to H^0 \to W^\mp W^\pm \to \ell\nu q\bar{q}' b\bar{b}$ or $H \to b\bar{b}$) from overwhelming Standard Model backgrounds ($t\bar{t}$, QCD multijet, $W+\text{jets}$) is a central statistical classification challenge.

## Detector Coordinate System

- **$p_T$ (Transverse Momentum):** Momentum perpendicular to the proton beam axis ($z$), conserved in the transverse plane.
- **$\eta$ (Pseudorapidity):** $\eta = -\ln\tan(\theta/2)$, invariant under longitudinal Lorentz boosts for massless particles.
- **$\phi$ (Azimuthal Angle):** Angle in the transverse plane $[-\pi, \pi]$.
- **$\Delta R$:** Angular separation $\Delta R = \sqrt{(\Delta\eta)^2 + (\Delta\phi)^2}$ with $\Delta\phi$ wrapped to $[-\pi, \pi]$.
- **$E_T^{\text{miss}}$ (MET):** Magnitude and $\phi$ of transverse momentum imbalance caused by undetected neutrinos or weakly interacting new physics candidates.
- **b-tagging:** Secondary-vertex/impact-parameter discriminant identifying jets originating from bottom quarks ($H \to b\bar{b}$, $t \to Wb$).

## Physics Figures of Merit

- **Discovery Significance:** $Z = S / \sqrt{B}$ measures excess signal events $S$ over expected background fluctuations $\sqrt{B}$.
- **Punzi Figure of Merit:** $\text{FOM}(t) = \frac{\varepsilon_{\text{sig}}(t)}{a/2 + \sqrt{B(t)}}$ optimizes discovery cuts for a target significance $a$ (typically $a = 5\sigma$).
