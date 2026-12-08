"""
実効ゲート波形の比較図（報告用・補足スライド）
================================================
群遅延差.py の関数（位相整合温度・幾何学・walkoff_time）を使い、
ゲート FWHM = 71 fs のときの実効ゲート f_eff(t) = G(t) ⊛ Rect(t; ΔT) を
  - ウォークオフなし（ガウシアン 71 fs）
  - L = 0.5 mm
  - L = 1.0 mm
の 3 本で描く。色はすべて赤、線種で区別（凡例・タイトルなし: PPT で書き込む運用）。

出力: 実験解析ハブ/出力/YYYY-MM-DD/実効ゲート波形.png
実行: ~/.venvs/main/bin/python 02_analysis/simulations/実効ゲート波形.py
"""

import datetime
import importlib.util
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve

# ==================== 入力パラメーター ====================
FWHM_GATE_FS = 71.0            # ゲートパルスの FWHM [fs]
CRYSTAL_LENGTHS_MM = [0.5, 1.0]  # 結晶長 [mm]
T_RANGE_FS = 300.0             # 描画範囲 ±[fs]
DT_FS = 0.1                    # 時間刻み [fs]（描画用に細かく）
# ==========================================================

HUB = Path(__file__).parent
spec = importlib.util.spec_from_file_location("gd", HUB / "1_group_delay_mismatch.py")
gd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gd)

# 図の書式（ハブのルール）
plt.rcParams.update(plt.rcParamsDefault)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Meiryo', 'DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif']
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['font.size'] = 14
plt.rcParams['figure.dpi'] = 120


def effective_gate(t_fs, delta_T_fs, fwhm_gate_fs):
    """G(t) ⊛ Rect(t; ΔT) をピーク 1 に正規化して返す"""
    sigma = fwhm_gate_fs / (2 * np.sqrt(2 * np.log(2)))
    G = np.exp(-t_fs**2 / (2 * sigma**2))
    if delta_T_fs <= 0:
        return G
    rect = np.where(np.abs(t_fs) <= delta_T_fs / 2, 1.0, 0.0)
    f = fftconvolve(G, rect, mode='same')
    return f / f.max()


def main():
    T = gd.find_phase_matching_temperature(gd._LAMBDA_PP)
    geom = gd.compute_geometry(gd.D_X * 1e-3, gd.D_Y * 1e-3, gd._FOCAL_LENGTH, gd.W_IN_1E2 * 1e-3, T)

    t = np.arange(-T_RANGE_FS * 2, T_RANGE_FS * 2 + DT_FS, DT_FS)
    curves = [(0.0, None, ':')]  # (ΔT, L, linestyle)
    for L_mm, ls in zip(CRYSTAL_LENGTHS_MM, ['--', '-']):
        dT = gd.walkoff_time(L_mm * 1e-3, T, geom['theta_crystal'], geom['L_overlap']) * 1e15
        curves.append((dT, L_mm, ls))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for dT, L_mm, ls in curves:
        y = effective_gate(t, dT, FWHM_GATE_FS)
        ax.plot(t, y, color='red', linestyle=ls, linewidth=3.0)
        if L_mm is None:
            print(f"ウォークオフなし（ガウシアン）: FWHM = {FWHM_GATE_FS:.1f} fs  線種 ':'")
        else:
            fwhm = gd.compute_effective_fwhm(dT * 1e-15, FWHM_GATE_FS * 1e-15) * 1e15
            print(f"L = {L_mm:.1f} mm: 実効ゲート FWHM = {fwhm:.1f} fs  線種 '{ls}'")

    ax.axhline(0.5, color='gray', linestyle='-', linewidth=1.0, alpha=0.6)
    ax.set_xlim(-T_RANGE_FS, T_RANGE_FS)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel('Time t [fs]', fontsize=18, labelpad=10)
    ax.set_ylabel('Normalized Effective Gate', fontsize=18, labelpad=10)
    ax.tick_params(labelsize=14)
    for sp in ax.spines.values():
        sp.set_linewidth(2.0)
    fig.tight_layout()

    out_dir = HUB / "出力" / datetime.date.today().isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "実効ゲート波形.png"
    fig.savefig(out, dpi=200)
    print(f"保存: {out}")


if __name__ == '__main__':
    main()
