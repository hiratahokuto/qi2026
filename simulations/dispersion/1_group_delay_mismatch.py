"""
群遅延差による時間分解能の低下
=================================
PPMgSLT結晶におけるSFG実験の時間分解能を、群遅延差と空間的ウォークオフを
統合的に考慮して計算するスクリプト。

参考文献:
  Lim et al. (2013) - Temperature-Dependent Sellmeier Equation for Refractive
  Index of 1.0 mol % Mg-Doped Stoichiometric Lithium Tantalate
"""

import numpy as np
from scipy.optimize import brentq
from scipy.signal import fftconvolve
import matplotlib.pyplot as plt

# グラフ用フォント設定
plt.rcParams.update(plt.rcParamsDefault)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Meiryo', 'DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif']
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['font.size'] = 14
plt.rcParams['figure.dpi'] = 120

# =============================================================================
# ユーザー入力パラメーター
# =============================================================================

# --- 結晶パラメーター ---
LAMBDA_PP = 8.48                # 分極反転周期 Λ [μm]
AUTO_CALC_TEMP = True           # 位相整合温度を自動計算するか（Falseの場合は以下の設定値を使用）
MANUAL_TEMP = 25.0              # 任意の結晶温度 [℃] （AUTO_CALC_TEMP = False の時のみ有効）

# --- 光軸間距離 ---
D_X = 2.0                      # ゲート光に対する水平方向の距離 [mm]
D_Y = 2.0                      # ゲート光に対する垂直方向の距離 [mm]

# --- ゲートパルス ---
FWHM_GATE = 71                  # ゲートパルスの FWHM [fs]

# --- 光学系 ---
FOCAL_LENGTH = 30               # 集光レンズの焦点距離 [mm]
W_IN_1E2 = 1.0                  # レンズ入射時の1/e^2ビーム半径（もつれ光） [mm]

# --- 波長 ---
LAMBDA_ENTANGLED = 1584         # もつれ光の波長 [nm]
LAMBDA_GATE = 792               # ゲート光の波長 [nm]

# --- 計算パラメーター ---
L_MAX = 1.0                     # 結晶長の最大値 [mm]
N_POINTS_L = 101                # 結晶長の分割数

# --- ピンポイントで FWHM を知りたい結晶長 ---
L_QUERY = 0.5                   # この結晶長での FWHM をターミナルに出力 [mm]

# =============================================================================
# 単位変換（ユーザー入力 → SI）
# =============================================================================
_LAMBDA_PP     = LAMBDA_PP * 1e-6        # μm → m
_D_X           = D_X * 1e-3              # mm → m
_D_Y           = D_Y * 1e-3              # mm → m
_FWHM_GATE     = FWHM_GATE * 1e-15       # fs → s
_FOCAL_LENGTH  = FOCAL_LENGTH * 1e-3     # mm → m
_W_IN_1E2      = W_IN_1E2 * 1e-3         # mm → m
_LAMBDA_ENT    = LAMBDA_ENTANGLED * 1e-9  # nm → m
_LAMBDA_GATE   = LAMBDA_GATE * 1e-9      # nm → m
_L_MAX         = L_MAX * 1e-3            # mm → m
_L_QUERY       = L_QUERY * 1e-3         # mm → m

# 物理定数
C_LIGHT = 2.99792458e8       # 光速 [m/s]


# =============================================================================
# セルマイヤー方程式（PPMgSLT, 異常光線 n_e）
# =============================================================================
# Lim et al. (2013) の温度依存セルマイヤー方程式
# n_e^2(λ, T) = A + (B + b(T)) / (λ^2 - (C + c(T))^2) + E / (λ^2 - F^2) + D*λ^2
# λ は μm 単位、T は ℃ 単位

_A = 4.54773
_B = 0.0774167
_C = 0.22025
_D = -0.0226143
_E = 2.39494
_F = 7.45352


def _b(T_celsius):
    """温度依存項 b(T)"""
    T_kelvin = T_celsius + 273.15
    return 4.23526e-8 * T_kelvin**2


def _c(T_celsius):
    """温度依存項 c(T)"""
    T_kelvin = T_celsius + 273.15
    return -6.53227e-8 * T_kelvin**2


def n_e(lambda_um, T_celsius):
    """
    PPMgSLT 異常光線の屈折率 n_e(λ, T)

    Parameters
    ----------
    lambda_um : float or ndarray
        波長 [μm]
    T_celsius : float
        温度 [℃]

    Returns
    -------
    float or ndarray
        屈折率 n_e
    """
    lam2 = lambda_um**2
    b_val = _b(T_celsius)
    c_val = _c(T_celsius)
    ne2 = (_A
           + (_B + b_val) / (lam2 - (_C + c_val)**2)
           + _E / (lam2 - _F**2)
           + _D * lam2)
    return np.sqrt(ne2)


def n_g(lambda_um, T_celsius, d_lambda=1e-5):
    """
    群屈折率 n_g(λ, T) = n - λ * dn/dλ を数値微分で計算

    Parameters
    ----------
    lambda_um : float
        波長 [μm]
    T_celsius : float
        温度 [℃]
    d_lambda : float
        数値微分の刻み幅 [μm]

    Returns
    -------
    float
        群屈折率 n_g
    """
    n_plus = n_e(lambda_um + d_lambda, T_celsius)
    n_minus = n_e(lambda_um - d_lambda, T_celsius)
    dn_dlam = (n_plus - n_minus) / (2 * d_lambda)
    n_val = n_e(lambda_um, T_celsius)
    return n_val - lambda_um * dn_dlam


# =============================================================================
# 位相整合温度の探索
# =============================================================================

def delta_k(T_celsius, lambda_pp):
    """
    位相不整合量 Δk を計算

    Δk = 2π * (n_e(λ_SFG, T)/λ_SFG - n_e(1.584, T)/1.584
              - n_e(0.792, T)/0.792 - 1/Λ)

    Parameters
    ----------
    T_celsius : float
        温度 [℃]
    lambda_pp : float
        分極反転周期 [m]

    Returns
    -------
    float
        Δk [1/m]
    """
    # SFG の波長: 1/λ_SFG = 1/λ_entangled + 1/λ_gate
    lambda_sfg_m = 1.0 / (1.0 / _LAMBDA_ENT + 1.0 / _LAMBDA_GATE)
    lambda_sfg_um = lambda_sfg_m * 1e6
    lambda_entangled_um = _LAMBDA_ENT * 1e6
    lambda_gate_um = _LAMBDA_GATE * 1e6
    lambda_pp_um = lambda_pp * 1e6

    dk = 2 * np.pi * (
        n_e(lambda_sfg_um, T_celsius) / lambda_sfg_um
        - n_e(lambda_entangled_um, T_celsius) / lambda_entangled_um
        - n_e(lambda_gate_um, T_celsius) / lambda_gate_um
        - 1.0 / lambda_pp_um
    )
    # μm^-1 → m^-1
    return dk * 1e6


def find_phase_matching_temperature(lambda_pp, T_min=0, T_max=300):
    """
    Δk = 0 を満たす位相整合温度を探索

    Parameters
    ----------
    lambda_pp : float
        分極反転周期 [m]
    T_min, T_max : float
        探索範囲 [℃]

    Returns
    -------
    float
        位相整合温度 [℃]
    """
    # まず符号が変わる区間を探す
    T_array = np.linspace(T_min, T_max, 1000)
    dk_array = np.array([delta_k(T, lambda_pp) for T in T_array])

    # 符号変化の検出
    sign_changes = np.where(np.diff(np.sign(dk_array)))[0]
    if len(sign_changes) == 0:
        raise ValueError(
            f"指定した温度範囲 [{T_min}, {T_max}] ℃ で位相整合条件を満たす温度が見つかりません。\n"
            f"分極反転周期 Λ = {lambda_pp*1e6:.2f} μm を確認してください。"
        )

    # 最初の符号変化点でブレント法を適用
    idx = sign_changes[0]
    T_opt = brentq(lambda T: delta_k(T, lambda_pp), T_array[idx], T_array[idx + 1])
    return T_opt


# =============================================================================
# 幾何学計算
# =============================================================================

def compute_geometry(d_x, d_y, f, w_in, T_celsius):
    """
    光軸間距離から交差角・ビームウェスト・オーバーラップ長を計算

    Parameters
    ----------
    d_x : float
        水平方向の光軸間距離 [m]
    d_y : float
        垂直方向の光軸間距離 [m]
    f : float
        焦点距離 [m]
    w_in : float
        レンズ入射時のビーム半径 [m]
    T_celsius : float
        結晶温度 [℃]

    Returns
    -------
    dict
        theta_air : 空気中での交差角 [rad]
        theta_crystal : 結晶内での交差角 [rad]
        w0 : ビームウェスト [m]
        L_overlap : オーバーラップ長 [m]
    """
    d = np.sqrt(d_x**2 + d_y**2)

    if d < 1e-12:
        # 同軸の場合: 交差角 = 0、オーバーラップ長 = ∞
        w0 = _LAMBDA_ENT * f / (np.pi * w_in)
        return {
            'theta_air': 0.0,
            'theta_crystal': 0.0,
            'w0': w0,
            'L_overlap': np.inf,
            'd': d,
        }

    # 空気中での交差角
    theta_air = np.arctan(d / f)

    # 結晶内での交差角（スネルの法則）
    n_entangled = n_e(_LAMBDA_ENT * 1e6, T_celsius)
    theta_crystal = np.arcsin(np.sin(theta_air) / n_entangled)

    # ビームウェスト（焦点でのスポット半径）
    w0 = _LAMBDA_ENT * f / (np.pi * w_in)

    # オーバーラップ長（ひし形の幾何モデル）
    # L_overlap = 2*w0*(1 + cos(θ_crystal)) / sin(θ_crystal)
    L_overlap = 2 * w0 * (1 + np.cos(theta_crystal)) / np.sin(theta_crystal)

    return {
        'theta_air': theta_air,
        'theta_crystal': theta_crystal,
        'w0': w0,
        'L_overlap': L_overlap,
        'd': d,
    }


# =============================================================================
# ウォークオフ時間の計算
# =============================================================================

def walkoff_time(L, T_celsius, theta_crystal, L_overlap):
    """
    幾何学的制約を含むウォークオフ時間 ΔT の計算

    ΔT = L_eff / c * |n_g(792nm, T) - n_g(1584nm, T) / cos(θ_crystal)|

    Parameters
    ----------
    L : float or ndarray
        結晶長 [m]
    T_celsius : float
        結晶温度 [℃]
    theta_crystal : float
        結晶内の交差角 [rad]
    L_overlap : float
        オーバーラップ長 [m]

    Returns
    -------
    float or ndarray
        ウォークオフ時間 [s]
    """
    # 実効的な相互作用長
    L_eff = np.minimum(L, L_overlap)

    # 群屈折率
    ng_gate = n_g(_LAMBDA_GATE * 1e6, T_celsius)
    ng_entangled = n_g(_LAMBDA_ENT * 1e6, T_celsius)

    # 斜め入射による補正
    if theta_crystal > 1e-12:
        ng_entangled_eff = ng_entangled / np.cos(theta_crystal)
    else:
        ng_entangled_eff = ng_entangled

    delta_T = L_eff / C_LIGHT * np.abs(ng_gate - ng_entangled_eff)
    return delta_T


def walkoff_time_simple(L, T_celsius):
    """
    幾何学的補正なしのウォークオフ時間 ΔT の計算

    ΔT = L / c * |n_g(792nm, T) - n_g(1584nm, T)|

    Parameters
    ----------
    L : float or ndarray
        結晶長 [m]
    T_celsius : float
        結晶温度 [℃]

    Returns
    -------
    float or ndarray
        ウォークオフ時間 [s]
    """
    ng_gate = n_g(_LAMBDA_GATE * 1e6, T_celsius)
    ng_entangled = n_g(_LAMBDA_ENT * 1e6, T_celsius)
    return L / C_LIGHT * np.abs(ng_gate - ng_entangled)


# =============================================================================
# 畳み込みによる実効パルス幅 FWHM の計算
# =============================================================================

def compute_effective_fwhm(delta_T, fwhm_gate):
    """
    ガウシアンゲートパルス G(t) と矩形波 Rect(t; ΔT) の畳み込みから
    実効パルス f_eff(t) の FWHM を計算

    Parameters
    ----------
    delta_T : float
        ウォークオフ時間 [s]
    fwhm_gate : float
        ゲートパルスの FWHM [s]

    Returns
    -------
    float
        実効パルス幅 FWHM [s]
    """
    if delta_T < 1e-18:
        # ウォークオフがほぼゼロ → ゲートパルスそのままの幅
        return fwhm_gate

    # ガウシアンの標準偏差
    sigma = fwhm_gate / (2 * np.sqrt(2 * np.log(2)))

    # 時間軸の設定（十分広い範囲）
    t_range = max(5 * sigma, 3 * delta_T)
    dt = min(sigma / 50, delta_T / 50)  # 十分な分解能
    t = np.arange(-t_range, t_range, dt)

    # ガウシアンパルス
    G = np.exp(-t**2 / (2 * sigma**2))

    # 矩形波
    Rect = np.where(np.abs(t) <= delta_T / 2, 1.0, 0.0)

    # 畳み込み
    f_eff = fftconvolve(G, Rect, mode='same')

    # 正規化
    f_eff /= np.max(f_eff)

    # FWHM を半値から求める
    half_max = 0.5
    above_half = np.where(f_eff >= half_max)[0]
    if len(above_half) < 2:
        return fwhm_gate
    fwhm_eff = (above_half[-1] - above_half[0]) * dt

    return fwhm_eff


# =============================================================================
# メイン計算
# =============================================================================

def main():
    print("=" * 60)
    print("群遅延差による時間分解能の低下 — PPMgSLT結晶")
    print("=" * 60)

    # --- Step 1: 位相整合温度の決定 ---
    if AUTO_CALC_TEMP:
        print("\n[Step 1] 位相整合温度の探索...")
        T_opt = find_phase_matching_temperature(_LAMBDA_PP)
        print(f"  分極反転周期 Λ = {LAMBDA_PP:.2f} μm")
        print(f"  位相整合温度 T = {T_opt:.2f} ℃")
    else:
        print("\n[Step 1] 手動設定の温度を使用...")
        T_opt = MANUAL_TEMP
        print(f"  分極反転周期 Λ = {LAMBDA_PP:.2f} μm")
        print(f"  設定温度 T = {T_opt:.1f} ℃")

    # --- Step 2: 群屈折率の計算 ---
    print("\n[Step 2] 群屈折率の計算...")
    ng_792 = n_g(_LAMBDA_GATE * 1e6, T_opt)
    ng_1584 = n_g(_LAMBDA_ENT * 1e6, T_opt)
    print(f"  n_g({LAMBDA_GATE:.0f} nm)  = {ng_792:.6f}")
    print(f"  n_g({LAMBDA_ENTANGLED:.0f} nm) = {ng_1584:.6f}")
    print(f"  Δn_g = |n_g({LAMBDA_GATE:.0f}) - n_g({LAMBDA_ENTANGLED:.0f})| = {abs(ng_792 - ng_1584):.6f}")

    # --- Step 3: 幾何学パラメーターの計算 ---
    print("\n[Step 3] 幾何学パラメーターの計算...")
    geom = compute_geometry(_D_X, _D_Y, _FOCAL_LENGTH, _W_IN_1E2, T_opt)
    print(f"  光軸間距離 d = √(d_x² + d_y²) = {geom['d']*1e3:.2f} mm")
    print(f"  空気中の交差角 θ_air = {np.degrees(geom['theta_air']):.4f}°")
    print(f"  結晶内の交差角 θ_crystal = {np.degrees(geom['theta_crystal']):.4f}°")
    print(f"  ビームウェスト w₀ = {geom['w0']*1e6:.1f} μm")
    if np.isfinite(geom['L_overlap']):
        print(f"  オーバーラップ長 L_overlap = {geom['L_overlap']*1e3:.3f} mm")
    else:
        print(f"  オーバーラップ長 L_overlap = ∞（同軸入射）")

    # --- Step 4: 結晶長に対する FWHM の計算 ---
    print("\n[Step 4] 結晶長スキャンによる FWHM の計算...")

    # プロット範囲を L_overlap を超えるよう自動拡張（飽和挙動を可視化）
    if np.isfinite(geom['L_overlap']):
        L_scan_max = max(_L_MAX, geom['L_overlap'] * 1.3)
    else:
        L_scan_max = _L_MAX
    print(f"  スキャン範囲: 0 〜 {L_scan_max*1e3:.2f} mm")

    L_array = np.linspace(0, L_scan_max, N_POINTS_L)
    fwhm_array = np.zeros_like(L_array)
    fwhm_array_simple = np.zeros_like(L_array)

    for i, L in enumerate(L_array):
        dt_walkoff = walkoff_time(L, T_opt, geom['theta_crystal'], geom['L_overlap'])
        fwhm_array[i] = compute_effective_fwhm(dt_walkoff, _FWHM_GATE)
        dt_simple = walkoff_time_simple(L, T_opt)
        fwhm_array_simple[i] = compute_effective_fwhm(dt_simple, _FWHM_GATE)

    # --- Step 5: プロット ---
    print("\n[Step 5] グラフの描画...")
    fig, ax = plt.subplots(figsize=(10, 6))

    L_mm = L_array * 1e3         # m → mm
    fwhm_fs = fwhm_array * 1e15  # s → fs
    fwhm_fs_simple = fwhm_array_simple * 1e15

    # 幾何補正あり（実線）
    ax.plot(L_mm, fwhm_fs, color='#E63946', linewidth=2.0, label=(
        f'With geometry (d = {geom["d"]*1e3:.1f} mm, '
        rf'$\theta$ = {np.degrees(geom["theta_air"]):.1f}°)'
    ))

    # 幾何補正なし（破線）
    ax.plot(L_mm, fwhm_fs_simple, color='#E63946', linewidth=2.0, linestyle='--',
            label=r'Without geometry ($\Delta T = L/c\,|\Delta n_g|$)')

    # ゲートパルスの元の FWHM を破線で表示
    ax.axhline(y=FWHM_GATE, color='gray', linestyle='--', linewidth=1.0,
               alpha=0.7, label=f'Fourier limit pulse = {FWHM_GATE:.0f} fs')

    # オーバーラップ長に対応する結晶長を縦線で表示
    if np.isfinite(geom['L_overlap']):
        ax.axvline(x=geom['L_overlap'] * 1e3, color='#457B9D', linestyle=':',
                   linewidth=1.5, alpha=0.7,
                   label=rf'$L_{{overlap}}$ = {geom["L_overlap"]*1e3:.2f} mm')

    # 実際の結晶長の範囲（0 〜 L_MAX）に帯を追加
    ax.axvspan(0, L_MAX, alpha=0.1, color='green', label=f'Available Crystal Length (0-{L_MAX:.1f} mm)')

    ax.set_xlabel('PPMgSLT Length [mm]', fontsize=16, labelpad=10, fontweight='bold')
    ax.set_ylabel('Gate Pulse FWHM [fs]', fontsize=16, labelpad=10, fontweight='bold')
    ax.set_title(
        rf'Group Delay Mismatch  '
        rf'($\Lambda$ = {LAMBDA_PP:.2f} μm, '
        rf'T = {T_opt:.1f} °C)',
        fontsize=16, fontweight='bold'
    )
    ax.legend(fontsize=12, loc='upper left')
    ax.set_xlim(L_mm[0], L_mm[-1])
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='both', labelsize=14)
    for spine in ax.spines.values():
        spine.set_linewidth(2.0)

    plt.tight_layout()
    plt.show()

    # --- L_QUERY での FWHM を直接計算 ---
    dt_query = walkoff_time(_L_QUERY, T_opt, geom['theta_crystal'], geom['L_overlap'])
    fwhm_query_fs = compute_effective_fwhm(dt_query, _FWHM_GATE) * 1e15
    dt_query_fs = dt_query * 1e15

    dt_query_simple = walkoff_time_simple(_L_QUERY, T_opt)
    fwhm_query_simple_fs = compute_effective_fwhm(dt_query_simple, _FWHM_GATE) * 1e15
    dt_query_simple_fs = dt_query_simple * 1e15

    print("\n" + "=" * 60)
    print("結果サマリー")
    print("=" * 60)
    print(f"\n  ┌─ L_QUERY = {L_QUERY:.3f} mm の結果 ───────────────────┐")
    print(f"  │  【幾何補正あり】")
    print(f"  │    ウォークオフ時間 ΔT = {dt_query_fs:.1f} fs")
    print(f"  │    実効ゲート FWHM    = {fwhm_query_fs:.1f} fs")
    print(f"  │  【幾何補正なし】")
    print(f"  │    ウォークオフ時間 ΔT = {dt_query_simple_fs:.1f} fs")
    print(f"  │    実効ゲート FWHM    = {fwhm_query_simple_fs:.1f} fs")
    print(f"  └────────────────────────────────────────────────────┘")
    print(f"\n  ※ JTI_群遅延ΔT_fs = {dt_query_fs:.1f}（幾何補正あり）をフォトン解析.py に設定してください。")

    print(f"\n  参考（スキャン内補間値）:")
    print(f"    L = {L_MAX:.1f} mm での FWHM: "
          f"{fwhm_fs[np.argmin(np.abs(L_array - _L_MAX))]:.1f} fs")
    if np.isfinite(geom['L_overlap']):
        idx_overlap = np.argmin(np.abs(L_array - geom['L_overlap']))
        print(f"    L = L_overlap ({geom['L_overlap']*1e3:.2f} mm) での FWHM: "
              f"{fwhm_fs[idx_overlap]:.1f} fs  ← これ以降 FWHM は飽和")
        fwhm_at_end = fwhm_fs[-1]
        print(f"    L = {L_scan_max*1e3:.2f} mm での FWHM: {fwhm_at_end:.1f} fs")


if __name__ == '__main__':
    main()
