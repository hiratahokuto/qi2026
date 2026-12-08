"""QI2026 ポスターのグラフ（v5.2: chirp・lo_pulse は 3(i) に横に並べる大きさ 3.9 in で）（ポスターに貼る大きさで描く: figsize = 貼る大きさ [in]、文字 = 実寸の pt）。
- figs/gate_waveform_poster.png : 実効ゲート波形（71 fs のガウス ⊛ ウォークオフの矩形）。計算は 02_analysis/simulations/実効ゲート波形.py
                                  と 実験解析ハブ/群遅延差.py の関数をそのまま使う。凡例をやめて線の横に直接書く
- figs/chirp_broadening.png     : 71 fs（フーリエ限界）のガウスパルスに GDD が残ると何 fs に広がるか。実測の LO（81・88 fs）を点で置く
- figs/gate_width_poster.png      : 結晶長と実効ゲート幅（群遅延差.py の計算。網掛けは手元の結晶 0〜1 mm、色は Blender の結晶）。gate_waveform と対
- figs/lo_pulse_measured.png    : 実測の LO の時間波形（FROG、レーザーの出口と SLT の直前を重ねる）。chirp_broadening と対
                                  τ(GDD) = τ0 √(1 + (4 ln2 · GDD / τ0²)²)（ガウスパルスの式）
実行: ~/.venvs/main/bin/python make_poster_plots.py
"""
import importlib.util
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['savefig.facecolor'] = 'none'          # v8.0（ユーザー）: 図の背景は透明（軸の中は今のまま）

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
(HERE / 'figs').mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.weight': 'bold',
                     'axes.labelweight': 'bold', 'font.size': 24, 'axes.linewidth': 2.2,
                     'xtick.major.width': 2, 'ytick.major.width': 2, 'mathtext.default': 'bf'})
RED = '#D62728'                       # 実測（FROG の LO のパルス）だけ赤: 3D 図の LO の赤と合わせる
NAVY = 'black'
import json
ANCH = HERE / 'figs' / 'anchors.json'     # v4.3: 拡大図 → グラフの矢印の行き先（図の中の位置。左上 = 0、右下 = 1）
PANEL = '#E8E8E8'                     # v12.6: グラフの軸の中の色（全部のグラフで共通。make_mechanism_figs.py・結果の図も同じ値）
CALC_BG = '#E6E6E6'                   # 計算のグラフの背景                        # 計算の曲線は色を使わない（赤は赤い光の波形と実測値だけ）


def tag(ax, text, color=None):
    """v5.8（2026-12-03 ユーザー: 結果のほかは計算しかないので、灰色の網掛けはやめる）: どのグラフも白い背景 ＋ 薄い灰色のグリッド"""
    # v12.6（2026-12-04 ユーザー: 白い背景だとポスターの地と同化する → 灰色の面 ＋ グリッドで「グラフ」と分かるように）:
    # 軸の中を薄い灰色に塗り、グリッドは白（ggplot 型）。実測・計算の区別ではなく、どのグラフも同じ
    ax.set_facecolor(PANEL)
    ax.grid(True, color='white', lw=1.6)
    ax.set_axisbelow(True)


spec = importlib.util.spec_from_file_location('eg', HERE / 'effective_gate_waveform.py')
eg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eg)
gd = eg.gd


def save_anchors(fig, name, items):
    """文字の左（right なら右）の端の真ん中の位置を、図の中の割合（左上 = 0）で anchors.json に書く"""
    fig.canvas.draw()
    W, H = fig.bbox.width, fig.bbox.height
    d = json.loads(ANCH.read_text()) if ANCH.exists() else {}
    d[name] = {}
    for k, (t, side) in items.items():
        bb = t.get_window_extent()
        x = bb.x0 - 6 if side == 'left' else bb.x1 + 6
        d[name][k] = (x / W, 1 - (bb.y0 + bb.y1) / 2 / H)
    ANCH.write_text(json.dumps(d, indent=1))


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
    save_anchors(fig, 'gate_waveform_poster.png', {k: (v, 'left') for k, v in labs.items()})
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


def chirp(size=(6.6, 5.6), k=1.0):
    """GDD → パルス幅（71 fs のフーリエ限界のガウス）。光路で付く約 +7000 fs² のアップチャープを、
    GCM（GTI チャープミラー）で約 −6000 fs² 粗く、プリズム対で約 −1000 fs² 細かく補償する流れを曲線の上に描く（2026-12-03 ユーザー）"""
    t0 = 71.0
    tau = lambda g: t0 * np.sqrt(1 + (4 * np.log(2) * g / t0 ** 2) ** 2)
    gdd = np.linspace(0, 8000, 600)
    fig, ax = plt.subplots(figsize=size)
    ax.plot(gdd, tau(gdd), color=NAVY, lw=3.6 * k)
    ax.axhline(t0, color='0.5', ls='--', lw=2)
    for g in (7000, 1000, 0):
        print(f'GDD {g} fs² → パルス幅 {tau(g):.0f} fs')
        ax.plot(g, tau(g), 'o', ms=11 * k, color=NAVY, zorder=5)
    arr = dict(arrowstyle='-|>', color='black', lw=2.6, mutation_scale=22 * k, shrinkA=8, shrinkB=8)
    ax.annotate('', xy=(1000, tau(1000)), xytext=(7000, tau(7000)), arrowprops=dict(arr, connectionstyle='arc3,rad=-0.25'))
    ax.annotate('', xy=(0, t0), xytext=(1000, tau(1000)), arrowprops=dict(arr, connectionstyle='arc3,rad=-0.4'))
    if k < 1:                                            # v5.2: 小さく横に並べる版。文字が曲線・目盛りと重ならない所へ
        tg = ax.text(7900, 178, 'GCM\n−6000 fs$^2$', fontsize=19*k, ha='right', va='top')
        tp = ax.text(250, 150, 'prism\n−1000 fs$^2$', fontsize=19*k, ha='left', va='bottom')
        ax.text(5800, 312, f'+7000 fs$^2$\n{tau(7000):.0f} fs', fontsize=17*k, ha='right', va='center', color=NAVY)
        ax.text(7900, 60, 'Fourier limit 71 fs', fontsize=17*k, ha='right', va='top', color=NAVY)
    else:
        tg = ax.text(5100, 150, 'GCM\n−6000 fs$^2$', fontsize=19*k, ha='left', va='top')
        tp = ax.text(-100, 128, 'prism\n−1000 fs$^2$', fontsize=19*k, ha='left', va='bottom')
        ax.text(6750, tau(7000) + 8, f'+7000 fs$^2$, {tau(7000):.0f} fs', fontsize=17*k, ha='right', va='bottom', color=NAVY)
        ax.text(150, 52, 'Fourier limit 71 fs', fontsize=17*k, ha='left', va='top', color=NAVY)
    tag(ax, 'calc.')                                     # v4.7: 計算 = 灰色の背景 ＋ グリッド
    ax.set_xlim(-200, 8000); ax.set_ylim(0, 345)
    ax.set_xlabel(r'GDD (fs$^2$)'); ax.set_ylabel('Pulse width (fs)')
    ax.set_xticks([0, 4000, 8000] if k < 1 else [0, 2000, 4000, 6000, 8000])
    fig.tight_layout()
    save_anchors(fig, 'chirp_broadening.png', {'GCM': (tg, 'right'), 'prism': (tp, 'left')})
    fig.savefig(HERE / 'figs' / 'chirp_broadening.png', dpi=250, facecolor='none')
    plt.close(fig)


def lo_pulse(size=(6.6, 5.6), k=1.0):
    """実測の LO（FROG、2026-08-25）: レーザーの出口と SLT の直前を重ねる。chirp() の図と対で並べる"""
    data = ROOT / '01_data' / 'raw' / '2026-08-25_LOパルス幅FROG'
    fig, ax = plt.subplots(figsize=size)
    small = k < 1                                        # v5.2: 小さく横に並べる版は、文字を上の両脇へ
    for name, ls, lab, fw, xy_txt, ha in [('8_25_time_22_24_2463_0', '--', 'Laser' if small else 'Laser output', 80.84,
                                           (-290, 0.86) if small else (-290, 0.80), 'left'),
                                          ('8_25_time_22_8_1514_0', '-', 'Before SLT', 88.17,
                                           (290, 0.86) if small else (95, 0.80), 'right' if small else 'left')]:
        t, I, _ = np.loadtxt(data / f'Pulse_Time_Domain {name}.txt', unpack=True)
        I = I / I.max()
        ax.plot(t, I, color=RED, ls=ls, lw=3.0, marker='o', ms=6, mfc='white' if ls == '--' else RED, mew=1.8)   # 実測: 測った点（約 18 fs おき）を打つ
        xh = np.interp(0.5, I[t < 0], t[t < 0]) if ls == '--' else np.interp(0.5, I[t > 0][::-1], t[t > 0][::-1])
        ax.annotate(f'{lab}\n{fw:.0f} fs', xy=(xh, 0.5), xytext=xy_txt, color=RED, fontsize=19*k,
                    ha=ha, va='center', arrowprops=dict(arrowstyle='-', color=RED, lw=1.5))
    ax.axhline(0.5, color='0.6', lw=1.5)
    tag(ax, 'measured (FROG)', RED)
    ax.set_xlim(-300, 300); ax.set_ylim(0, 1.08)
    ax.set_xlabel('Time (fs)'); ax.set_ylabel('LO (norm.)')
    ax.set_yticks([0, 0.5, 1])
    if small:
        ax.set_xticks([-200, 0, 200])
    fig.tight_layout()
    fig.savefig(HERE / 'figs' / 'lo_pulse_measured.png', dpi=250, facecolor='none')
    plt.close(fig)


def gdd_two_step():
    """v5.5（2026-12-03 ユーザー）: GDD → パルス幅を 2 段で。左 = GCM（粗い補償: +7000 → +1000 fs² で 282 → 81 fs と大きく下がる）、
    右 = プリズム対（細かい補償: 0 のまわりを拡大し、+1000 → 0 fs² でくびれ〔フーリエ限界 71 fs〕へ近づける）。
    上の拡大図（左 = GCM、右 = プリズム対）と左右が対応する。x は左ほど GDD が大きい（光が進む順に左 → 右）"""
    t0 = 71.0
    tau = lambda g: t0 * np.sqrt(1 + (4 * np.log(2) * g / t0 ** 2) ** 2)
    with plt.rc_context({'font.size': 19, 'axes.labelsize': 19, 'xtick.labelsize': 16, 'ytick.labelsize': 16}):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 5.2), gridspec_kw={'wspace': 0.28})   # 列の幅（約 7.9 in）に 1.27 倍で貼る
        arr = dict(arrowstyle='-|>', color='black', lw=2.4, mutation_scale=20, shrinkA=7, shrinkB=7)
        # 左: GCM
        g = np.linspace(-200, 8000, 500)
        a1.plot(g, tau(g), color=NAVY, lw=3.2)
        a1.axhline(t0, color='0.5', ls='--', lw=1.8)
        for gg in (7000, 1000):
            a1.plot(gg, tau(gg), 'o', ms=9, color=NAVY, zorder=5)
        a1.annotate('', xy=(1000, tau(1000)), xytext=(7000, tau(7000)), arrowprops=dict(arr, connectionstyle='arc3,rad=0.25'))
        a1.text(2700, 250, 'GCM\n−6000 fs$^2$', fontsize=17, ha='center', va='center')
        a1.text(6400, tau(7000) + 6, f'{tau(7000):.0f} fs', fontsize=16, ha='left', va='bottom')
        a1.set_xlim(8000, -200); a1.set_ylim(0, 340)
        a1.set_xticks([8000, 4000, 0]); a1.set_yticks([0, 100, 200, 300])
        a1.set_xlabel(r'GDD (fs$^2$)'); a1.set_ylabel('Pulse width (fs)')
        tag(a1, 'calc.')
        # 右: プリズム対（0 のまわりを拡大）
        g = np.linspace(-1500, 1500, 400)
        a2.plot(g, tau(g), color=NAVY, lw=3.2)
        a2.axhline(t0, color='0.5', ls='--', lw=1.8)
        for gg in (1000, 0):
            a2.plot(gg, tau(gg), 'o', ms=9, color=NAVY, zorder=5)
        a2.annotate('', xy=(0, t0), xytext=(1000, tau(1000)), arrowprops=dict(arr, connectionstyle='arc3,rad=-0.5'))
        a2.text(450, 104, 'prism\n−1000 fs$^2$', fontsize=17, ha='center', va='bottom')
        a2.text(-1430, 67, f'Fourier limit\n{t0:.0f} fs', fontsize=14, ha='right', va='top', color='0.3')
        a2.set_xlim(1500, -1500); a2.set_ylim(50, 125)
        a2.set_xticks([1000, 0, -1000]); a2.set_yticks([60, 80, 100, 120])
        a2.set_xlabel(r'GDD (fs$^2$)')                      # 縦軸の名前は左の段と同じなので書かない
        tag(a2, 'calc.')
        # 左の段の「拡大した所」（0〜1500 fs²、55〜125 fs）を枠で示す
        from matplotlib.patches import Rectangle
        a1.add_patch(Rectangle((-200, 50), 1700, 75, fill=False, ec='0.35', lw=1.6, ls='-', zorder=6))
        for gg in (7000, 1000, 0):
            print(f'2 段の GDD のグラフ: GDD {gg} fs² → {tau(gg):.0f} fs')
        fig.subplots_adjust(left=0.15, right=0.98, bottom=0.16, top=0.96)
        fig.savefig(HERE / 'figs' / 'gdd_two_step.png', dpi=250, facecolor='none')
        plt.close(fig)


def gdd_one(size=(6.4, 4.2)):
    """v5.7（2026-12-03 ユーザー）: GDD → パルス幅を 1 枚の横長のグラフで。x は左ほど GDD が大きい（+8000 → −2000 fs²）ので、
    左の大きなパルスが GCM で大きく縮み、プリズム対でくびれ（GDD = 0、フーリエ限界 71 fs）へ近づく。
    段は曲線と違う色のまっすぐな矢印で（曲線と同じ色の曲がった矢印は分かりにくかった）: GCM = 紫、プリズム対 = 青"""
    t0 = 71.0
    tau = lambda g: t0 * np.sqrt(1 + (4 * np.log(2) * g / t0 ** 2) ** 2)
    C_G = C_P = '0.25'                                   # v6.6（ユーザー）: 紫・水色はやめて、目立たない濃い灰色
    with plt.rc_context({'font.size': 17, 'axes.labelsize': 17, 'xtick.labelsize': 15, 'ytick.labelsize': 15}):
        fig, ax = plt.subplots(figsize=size)   # v6.4: 3 のグラフ 3 枚は同じ大きさ（GS3）
        g = np.linspace(-2000, 8000, 600)
        ax.plot(g, tau(g), color=NAVY, lw=3.0)
        ax.axhline(t0, color='0.5', ls='--', lw=1.6)
        for gg in (7000, 1000, 0):
            ax.plot(gg, tau(gg), 'o', ms=8, color=NAVY, zorder=5)
            print(f'GDD のグラフ（1 枚）: GDD {gg} fs² → {tau(gg):.0f} fs')
        # 段は曲線から離して上の空きに横向きの矢印で（どこからどこまでを GCM・プリズム対が受け持つか）。点から点線を立てる
        YB = 318
        for gg in (7000, 1000, 0):
            ax.plot([gg, gg], [tau(gg) + 8, YB], color='0.45', ls=':', lw=1.6, zorder=2)
        kw = dict(arrowstyle='-|>', lw=3.2, mutation_scale=22, shrinkA=2, shrinkB=2)
        ax.annotate('', xy=(1000, YB), xytext=(7000, YB), arrowprops=dict(kw, color=C_G))
        ax.annotate('', xy=(0, YB), xytext=(1000, YB), arrowprops=dict(kw, color=C_P, mutation_scale=16))
        # v12.7（2026-12-04 ユーザー: prism が矢印と関係ない所にあり、文字も小さい）: GCM・prism とも、それぞれの矢印の真ん中の真下に
        # 同じ大きさ（15 → 18）で。点線と重なってよい（字の後ろは面の色で抜く）
        lbl = dict(fontsize=18, ha='center', va='top', bbox=dict(boxstyle='round,pad=0.1', fc=PANEL, ec='none'))
        ax.text(4000, YB - 10, 'GCM', color=C_G, **lbl)        # v6.6: −6000 fs² などは横軸で分かるので書かない
        ax.text(500, YB - 10, 'prism', color=C_P, **lbl)
        ax.text(7150, tau(7000) - 4, f'{tau(7000):.0f} fs', fontsize=15, ha='right', va='top')
        ax.text(7900, t0 - 6, f'Fourier limit {t0:.0f} fs', fontsize=17, ha='left', va='top', color='0.3')   # v12.7（ユーザー）: 14 → 17
        tag(ax, 'calc.')
        ax.set_xlim(8000, -2000); ax.set_ylim(0, 345)
        ax.set_xticks([8000, 4000, 0]); ax.set_yticks([0, 100, 200, 300])   # v6.4: 小さく描くので目盛りを間引く
        ax.set_xlabel(r'GDD (fs$^2$)'); ax.set_ylabel('Pulse width (fs)')
        ax.yaxis.tick_right(); ax.yaxis.set_label_position('right')   # v6.6（ユーザー）: 縦軸は空いている右の辺へ
        fig.tight_layout()
        fig.savefig(HERE / 'figs' / 'gdd_one.png', dpi=250, facecolor='none')
        # v5.11（ユーザー）: GCM → プリズム対の切り替わり（GDD = 1000 fs² の点線）の位置を、ポスターに貼るときと同じく白い余白を切った絵の
        # 横の割合で anchors.json に書く（上の拡大図の区切りの破線をここにそろえる。build_poster.py の trimmed() と同じ切り方）
        from PIL import Image, ImageChops
        xs = ax.transData.transform((1000, 0))[0] / fig.bbox.width
        im = Image.open(HERE / 'figs' / 'gdd_one.png').convert('RGBA')   # v8.0: 透明な背景 → 白の上に置いてから余白を測る
        _w = Image.new('RGBA', im.size, (255, 255, 255, 255)); _w.alpha_composite(im); im = _w.convert('RGB')
        bb = ImageChops.difference(im, Image.new('RGB', im.size, (255, 255, 255))).convert('L').point(lambda v: 255 if v > 12 else 0).getbbox()
        x0, x1 = max(bb[0] - 12, 0), min(bb[2] + 12, im.width)
        d = json.loads(ANCH.read_text()) if ANCH.exists() else {}
        d['gdd_one.png'] = {'split': (xs * im.width - x0) / (x1 - x0)}
        ANCH.write_text(json.dumps(d, indent=1))
        print(f"GDD のグラフの切り替わりの位置（横の割合）: {d['gdd_one.png']['split']:.3f}")
        plt.close(fig)


gate_width()
GS3 = (6.4, 4.4)                                         # v6.4（ユーザー）: 3 の下に横一列に並べる 3 枚（GDD・実測の LO・実効ゲート）の同じ大きさ
# v5.2（2026-12-03 ユーザー）: 3(i) の下に GDD の計算と実測の LO を横に並べる。貼る大きさ（約 3.9 in）で描き、文字は 2 割小さく
with plt.rc_context({'font.size': 17, 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'axes.linewidth': 1.9}):
    gate_waveform(size=GS3, k=0.78)                # v5.7: 3(ii) の実効ゲートも GDD のグラフと同じ横長で
    if (ROOT / '01_data' / 'raw' / '2026-08-25_LOパルス幅FROG').exists():   # measured FROG data is not included in this repository
        lo_pulse(size=GS3, k=0.78)                     # v6.3（ユーザー）: 3(i) の GDD のグラフの下に、同じ横長で
gdd_one(size=GS3)                                        # v5.7: 3(i) は 1 枚の横長の GDD のグラフ
with plt.rc_context({'font.size': 24, 'axes.labelsize': 20, 'xtick.labelsize': 17, 'ytick.labelsize': 17}):
    chirp()                                              # v5.4（ユーザー）: 3(i) の GDD のグラフは大きく（ふつうの大きさの版。軸の文字も大きく）
print('saved')
