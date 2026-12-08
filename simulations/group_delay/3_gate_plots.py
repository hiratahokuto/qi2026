"""QI2026 ポスターのゲートのグラフ（群遅延のずれ → 実効的なゲート）。ポスターに貼る大きさで描く。
- figs/gate_width_poster.png    : 結晶長と実効ゲート幅（1_group_delay_mismatch.py の計算）
- figs/gate_waveform_poster.png : 実効ゲート波形（71 fs のガウス ⊛ ウォークオフの矩形。2_effective_gate_waveform.py）
実行: python 3_gate_plots.py
"""
import importlib.util
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['savefig.facecolor'] = 'none'

HERE = Path(__file__).parent
(HERE / 'figs').mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.weight': 'bold',
                     'axes.labelweight': 'bold', 'font.size': 24, 'axes.linewidth': 2.2,
                     'xtick.major.width': 2, 'ytick.major.width': 2, 'mathtext.default': 'bf'})
RED = '#D62728'                       # LO（赤い光）の波形
NAVY = 'black'
PANEL = '#E8E8E8'                     # グラフの軸の中の色


def tag(ax, text, color=None):
    """v5.8（2026-12-03 ユーザー: 結果のほかは計算しかないので、灰色の網掛けはやめる）: どのグラフも白い背景 ＋ 薄い灰色のグリッド"""
    # v12.6（2026-12-04 ユーザー: 白い背景だとポスターの地と同化する → 灰色の面 ＋ グリッドで「グラフ」と分かるように）:
    # 軸の中を薄い灰色に塗り、グリッドは白（ggplot 型）。実測・計算の区別ではなく、どのグラフも同じ
    ax.set_facecolor(PANEL)
    ax.grid(True, color='white', lw=1.6)
    ax.set_axisbelow(True)


spec = importlib.util.spec_from_file_location('eg', HERE / '2_effective_gate_waveform.py')
eg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eg)
gd = eg.gd


def gate_waveform(size=(6.6, 5.6), k=1.0):
    T = gd.find_phase_matching_temperature(gd._LAMBDA_PP)
    geom = gd.compute_geometry(gd.D_X * 1e-3, gd.D_Y * 1e-3, gd._FOCAL_LENGTH, gd.W_IN_1E2 * 1e-3, T)
    t = np.arange(-600, 600.05, 0.1)
    fig, ax = plt.subplots(figsize=size)                       # 実測の LO の図（lo_pulse）と同じ大きさ
    curves = [(0.0, None, ':', 'no walk-off: 71 fs')]   # v6.5: 横長で小さく貼るので 1 行に
    labs = {}
    for L, ls in [(0.5, '--'), (1.0, '-')]:
        dT = gd.walkoff_time(L * 1e-3, T, geom['theta_crystal'], geom['L_overlap']) * 1e15
        fw = gd.compute_effective_fwhm(dT * 1e-15, 71e-15) * 1e15
        print(f'L = {L} mm: ΔT = {dT:.1f} fs、実効ゲート FWHM = {fw:.1f} fs')
        curves.append((dT, L, ls, f'{L} mm: {fw:.0f} fs'))
    # ラベルは外側の曲線ほど上に置き、各曲線の右の肩（ラベルと同じ高さ）から水平に線を引く（線どうしが交差しない）
    lab_y = {1.0: 0.88, 0.5: 0.62, None: 0.26}
    for dT, L, ls, lab in curves:
        y = eg.effective_gate(t, dT, 71.0)
        ax.plot(t, y, color=RED, ls=ls, lw=3.6 * k)               # パルス（ゲート）の波形なので赤。計算なので点は打たない
        yl = lab_y[L]
        xh = t[(t > 0) & (y >= yl)].max()                 # v6.5: 右の肩（文字は右の空きに）
        an = ax.annotate(lab, xy=(xh, yl), xytext=(298, yl), color=RED, fontsize=15 if k == 1 else 14,
                         ha='right', va='center', arrowprops=dict(arrowstyle='-', color=RED, lw=1.5),
                         bbox=dict(boxstyle='round,pad=0.12', fc=PANEL, ec='none', alpha=0.9))   # v12.6: 面の色に合わせる
        if L:
            labs[f'{L} mm'] = an
    ax.axhline(0.5, color='0.6', lw=1.5)
    tag(ax, 'calc.', NAVY)
    ax.set_xlim(-300, 300); ax.set_ylim(0, 1.08); ax.set_xticks([-200, 0, 200])   # 実測の LO の図と同じ軸
    ax.set_xlabel('Time (fs)'); ax.set_ylabel('Gate (norm.)')
    ax.set_yticks([0, 0.5, 1])
    fig.tight_layout()
    fig.savefig(HERE / 'figs' / 'gate_waveform_poster.png', dpi=250, facecolor='none')
    plt.close(fig)


CRYSTAL = '#B9C8D8'   # Blender の PPMgSLT（ほぼ無色で青みのある透明、measure_system.py の SLT）に合わせた薄い網掛け


def gate_width():
    """群遅延差.py の計算（結晶長 → 実効ゲート幅、幾何補正あり）をポスターの型で描く。gate_waveform() と対"""
    T = gd.find_phase_matching_temperature(gd._LAMBDA_PP)
    geom = gd.compute_geometry(gd.D_X * 1e-3, gd.D_Y * 1e-3, gd._FOCAL_LENGTH, gd.W_IN_1E2 * 1e-3, T)
    L_scan_max = max(gd._L_MAX, geom['L_overlap'] * 1.3) if np.isfinite(geom['L_overlap']) else gd._L_MAX
    L = np.linspace(0, L_scan_max, gd.N_POINTS_L)
    fw = np.array([gd.compute_effective_fwhm(gd.walkoff_time(l, T, geom['theta_crystal'], geom['L_overlap']),
                                             gd._FWHM_GATE) for l in L]) * 1e15
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.plot(L * 1e3, fw, color=NAVY, lw=3.6)
    ax.axhline(71, color='0.5', ls='--', lw=2)
    for Lq in (0.5, 1.0):
        f = gd.compute_effective_fwhm(gd.walkoff_time(Lq * 1e-3, T, geom['theta_crystal'], geom['L_overlap']),
                                      gd._FWHM_GATE) * 1e15
        ax.plot(Lq, f, 'o', ms=11, color=NAVY)
        ax.text(Lq - 0.04, f + 8, f'{f:.0f} fs', ha='right', va='bottom', fontsize=21, color=NAVY)
        print(f'ゲート幅の図: L = {Lq} mm → {f:.1f} fs')
    ax.text(L[-1] * 1e3 - 0.03, 63, 'Fourier limit 71 fs', ha='right', va='top', fontsize=19, color='0.35')
    tag(ax, 'calc.', NAVY)
    ax.set_xlim(0, L[-1] * 1e3); ax.set_ylim(0, 400)
    ax.set_xlabel('PPMgSLT length (mm)'); ax.set_ylabel('Effective gate width (fs)')
    fig.tight_layout()
    fig.savefig(HERE / 'figs' / 'gate_width_poster.png', dpi=250, facecolor='none')
    plt.close(fig)


gate_width()
with plt.rc_context({'font.size': 17, 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'axes.linewidth': 1.9}):
    gate_waveform(size=(6.4, 4.4), k=0.78)
print('saved')
