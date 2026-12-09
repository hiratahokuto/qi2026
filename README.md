# QI2026 · Poster SE38

**High-Time-Resolution Two-Photon Detection Using Dispersion-Compensated Sum-Frequency Generation**
分散補償した和周波発生（SFG）による、高時間分解能の 2 光子検出

Hokuto Hirata, Masahiro Yabuno, Hirotaka Terai, Shigehito Miki, and Ryosuke Shimizu
(The University of Electro-Communications · NICT)

### ▶ [Open the movie page ／ 動画のページを開く](https://hiratahokuto.github.io/qi2026/)

#### ▶ 1. Photon-pair source ／ 光源（時間ビンをもつ光子対）

<a href="https://hiratahokuto.github.io/qi2026/#movie-1"><img src="assets/play_ppktp_double_pass_time_bins.jpg" alt="Movie 1: photon-pair source" width="100%"></a>

#### ▶ 2. Dispersion compensation ／ 分散補償

<a href="https://hiratahokuto.github.io/qi2026/#movie-2"><img src="assets/play_dispersion_compensation.jpg" alt="Movie 2: dispersion compensation" width="100%"></a>

#### ▶ 3. SFG gate ／ SFG ゲートで単一光子波束を測る

<a href="https://hiratahokuto.github.io/qi2026/#movie-3"><img src="assets/play_single_photon_wavepacket_sfg_gate.jpg" alt="Movie 3: SFG gate" width="100%"></a>

#### ▶ 4. Time resolution from the fringe ／ 縞の深さから時間分解能を読む

<a href="https://hiratahokuto.github.io/qi2026/#movie-4"><img src="assets/play_fringe_time_resolution.jpg" alt="Movie 4: time resolution from the fringe" width="100%"></a>

## Folders ／ フォルダ

- `movies/` — the 4 movies (mp4) ／ 動画 4 本
- `figures/` — 3D views of the setup (full-size png) ／ 実験系の 3D 図
- `simulations/` — the calculations behind the poster ／ ポスターの計算
  - `jti/` — JTI of the PPKTP source
  - `group_delay/` — group-delay mismatch in the SFG crystal → gate width (run 1 → 2 → 3)
  - `gdd/` — residual GDD → pulse broadening (standalone)
- `index.html`, `assets/` — the movie page (GitHub Pages) ／ 動画のページとその画像

## Notes

- Python 3 with `numpy`, `scipy`, `matplotlib`, `Pillow`. Run each script from its own folder.
- Pulse-width model: τ(GDD) = τ₀ √(1 + (4 ln2 · GDD / τ₀²)²), Gaussian, τ₀ = 71 fs.
- Sellmeier for PPMgSLT: Lim et al. (2013).
- Measured data are not included. Comments are mostly in Japanese. Movies are preview renders.
