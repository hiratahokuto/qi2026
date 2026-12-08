# QI2026 · Poster SE38

**High-Time-Resolution Two-Photon Detection Using Dispersion-Compensated Sum-Frequency Generation**

Hokuto Hirata, Masahiro Yabuno, Hirotaka Terai, Shigehito Miki, and Ryosuke Shimizu
(The University of Electro-Communications · NICT)

▶ **[Watch the movies on your phone](https://hiratahokuto.github.io/qi2026/)**

<a href="https://hiratahokuto.github.io/qi2026/"><img src="site/source_system_overview.jpg" alt="3D view of the photon-pair source" width="100%"></a>

## Movies

- [Entangled photon pairs with time bins (PPKTP, double-pass pumping)](movies/ppktp_double_pass_time_bins.mp4)
- [Measuring a single-photon wavepacket with SFG gating (PPMgSLT)](movies/single_photon_wavepacket_sfg_gate.mp4)
- [Dispersion compensation of the gate pulse (GCM + prism pair)](movies/dispersion_compensation.mp4)

## What's in this repository

- `movies/` — the three explainer movies
- `figures/` — 3D renderings of the source and the measurement system
- `simulations/jti/` — JTI of the PPKTP photon-pair source
- `simulations/group_delay/` — group-delay mismatch in the SFG crystal → effective gate width (run 1 → 2 → 3)
- `simulations/gdd/` — residual GDD → pulse broadening (standalone)

## Notes

- Python 3 with `numpy`, `scipy`, `matplotlib`, `Pillow`. Run each script from its own folder.
- Pulse-width model: τ(GDD) = τ₀ √(1 + (4 ln2 · GDD / τ₀²)²), Gaussian, τ₀ = 71 fs.
- Sellmeier for PPMgSLT: Lim et al. (2013).
- Measured data are not included. Comments are mostly in Japanese. Movies are preview renders.
