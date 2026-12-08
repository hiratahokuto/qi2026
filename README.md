# qi2026

Supplementary material for the **QI2026 poster**: ultrafast measurement of the joint temporal intensity (JTI) of entangled photon pairs, using **sum-frequency generation (SFG) as an optical time gate**.

QI2026 のポスター発表の補足資料です（量子もつれ光子対の JTI を、SFG を光ゲートにして高い時間分解能で測る研究）。

## Movies

▶ **Watch on your phone: https://hiratahokuto.github.io/qi2026/**

| Movie | Shows |
|---|---|
| [`ppktp_double_pass_time_bins.mp4`](movies/ppktp_double_pass_time_bins.mp4) | Photon-pair generation in PPKTP by double-pass pumping → time bins in the JTI |
| [`single_photon_wavepacket_sfg_gate.mp4`](movies/single_photon_wavepacket_sfg_gate.mp4) | Measuring a single-photon wavepacket by sliding the LO gate in the SFG crystal (PPMgSLT) |
| [`dispersion_compensation.mp4`](movies/dispersion_compensation.mp4) | Compensating the LO chirp (GCM + prism pair) with a live SHG-FROG screen |

Movies are preview renders (draft quality).

## Figures

3D renderings of the setup used in the poster (`figures/`): photon-pair source (overview, 1st / 2nd pass close-ups) and SFG measurement system.

## Simulations

| File | What it computes |
|---|---|
| `simulations/jti/jti_simulation.py` | JTI of the PPKTP photon-pair source |
| `simulations/group_delay/1_group_delay_mismatch.py` | Group-delay mismatch in the SFG crystal → effective gate width vs. crystal length |
| `simulations/group_delay/2_effective_gate_waveform.py` | Effective gate waveform (Gaussian LO ⊛ walk-off rectangle). Uses 1 |
| `simulations/group_delay/3_gate_plots.py` | Poster plots of the gate width and gate waveform (writes to `figs/`). Uses 1 and 2 |
| `simulations/gdd/gdd_pulse_broadening.py` | Residual GDD → LO pulse broadening, compensated by GCM + prism pair (poster plot, writes to `figs/`) |

- Two independent calculations: **group delay** (`group_delay/`, numbered scripts build on each other 1 → 2 → 3) and **GDD** (`gdd/`, standalone).
- Python 3 with `numpy`, `scipy`, `matplotlib`, `Pillow`. Run each script from its own folder.
- Pulse-width model: τ(GDD) = τ₀ √(1 + (4 ln2 · GDD / τ₀²)²), Gaussian pulse, τ₀ = 71 fs (Fourier limit of the LO).
- Sellmeier for PPMgSLT: Lim et al. (2013).
- Measured data (FROG traces, coincidence counts) are not included. Comments are mostly in Japanese.
