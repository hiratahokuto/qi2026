"""QI2026 ポスターの GDD のグラフ: 71 fs（フーリエ限界）のガウスパルスに GDD が残ると、パルス幅が何 fs に広がるか。
光路で付く約 +7000 fs² を、GCM（GTI チャープミラー）で約 −6000 fs²、プリズム対で約 −1000 fs² 補償する流れを描く。
    τ(GDD) = τ0 √(1 + (4 ln2 · GDD / τ0²)²)（ガウスパルスの式）
- figs/gdd_one.png
実行: python gdd_pulse_broadening.py
"""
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
        plt.close(fig)


gdd_one(size=(6.4, 4.4))
print('saved')
