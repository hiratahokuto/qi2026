import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft2, fftshift, fftfreq
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import find_peaks
import warnings
import os


# ====================================================================================
# パラメータ設定
# ====================================================================================
# 実験パラメータ
params = {
    'CWL': 792,         # nm (ポンプ光の中心波長)
    'FWHM': 9.5,        # nm (ポンプ光のFWHM)
    'L': 30,            # mm (結晶長)
    'Lambda_0': 46.1,   # μm (分極反転周期)
    'T': 150             # °C (結晶温度)
}

# グラフ設定
# JSI
num_pixels = 1000
lambda_s_min, lambda_s_max = 1530, 1650  # nm
lambda_i_min, lambda_i_max = 1530, 1650  # nm　　# 1550, 1620 nmがデフォルト
#JTI
display_range_ps = 3  # 表示時間範囲 [ps]
jti_tick_interval_ps = 10     # JTI軸の目盛り間隔 [ps]
zero_padding_factor = 10      # ゼロパディング倍率
mask_threshold_ratio = 1e-6   # マスク閾値比率
apply_window = False          # ウィンドウ関数適用（2026-10-14 に False へ。窓は JTI の線を太く歪めるため。詳細: Research-Obsidian/計算関連/位相推定.md Sprint 1）


# オプションO
single = 'F'                  # シングルパス励起 ('T'/'F')
projection = 'F'              # 射影グラフの有無 ('T'/'F')
pump_crystal = 'F'            # ポンプ分布・位相整合関数の追加表示 ('T'/'F')
time_response = 'F'           # 時間応答関数の畳み込み ('T'/'F')
response_fwhm_s = 40000         # signal軸方向のFWHM [fs]
response_mean_s = 0           # signal軸方向の平均 [fs]
response_fwhm_i = 40000         # idler軸方向のFWHM [fs]
response_mean_i = 0           # idler軸方向の平均 [fs]
stage = 'F'                   # ステージ移動距離ベースの時間ステップを使用 ('T'/'F')
step = 10*2                     # ステージ移動距離 [μm] (stage='T'の場合)


# ====================================================================================

# 物理定数
C_LIGHT, NM_TO_M, S_TO_PS, HZ_TO_THZ, PS_TO_FS = 299792458, 1e-9, 1e12, 1e-12, 1e3

# 屈折率関数（KTP結晶）
def refractive_index(wavelength, ray_type, T):
    """KTP結晶の屈折率計算（温度補正付き）"""
    wl_um = wavelength / 1000
    
    if ray_type == 'o':  # o-ray (pump, signal)
        n0 = np.sqrt(2.09930 + (0.922683 / (1 - 0.0467695 / wl_um**2)) - 0.0138408 * wl_um**2)
        dn = ((6.2897e-6 + 6.3061e-6/wl_um - 6.0629e-6/wl_um**2 + 2.6486e-6/wl_um**3) * (T-25) +
              (-0.14445e-8 + 2.2244e-8/wl_um - 3.5770e-8/wl_um**2 + 1.3470e-8/wl_um**3) * (T-25)**2)
    else:  # e-ray (idler)
        n0 = np.sqrt(2.12725 + (1.18431 / (1 - 0.0514852 / wl_um**2)) + 
                     (0.6603 / (1 - 100.00507 / wl_um**2)) - 0.00968956 * wl_um**2)
        dn = ((9.9587e-6 + 9.9228e-6/wl_um - 8.9603e-6/wl_um**2 + 4.1010e-6/wl_um**3) * (T-25) +
              (-1.1882e-8 + 10.459e-8/wl_um - 9.8136e-8/wl_um**2 + 3.1481e-8/wl_um**3) * (T-25)**2)
    
    return n0 + dn

def pump_distribution(lambda_s, lambda_i, params):
    """ポンプ光の分布関数（ガウシアン）"""
    sigma_inv = (params['FWHM'] / params['CWL']**2) / (2 * np.sqrt(2 * np.log(2)))
    return np.exp(-((1/lambda_s + 1/lambda_i - 1/params['CWL'])**2) / (2 * sigma_inv**2))

def phase_matching(lambda_s, lambda_i, params):
    """結晶の位相整合関数（sinc）"""
    pump_wl = 1 / (1/lambda_s + 1/lambda_i)
    n_s = refractive_index(lambda_s, 'o', params['T'])
    n_i = refractive_index(lambda_i, 'e', params['T'])
    n_p = refractive_index(pump_wl, 'o', params['T'])
    
    delta_k = (2*np.pi/pump_wl * n_p - 2*np.pi/lambda_s * n_s - 2*np.pi/lambda_i * n_i +
               2*np.pi / (params['Lambda_0'] * 1000))
    arg = delta_k * params['L'] * 1e6 / 2
    return np.sin(arg + 1e-15) / (arg + 1e-15)

def JSA(lambda_s, lambda_i, params):
    """Joint Spectral Amplitude計算"""
    return pump_distribution(lambda_s, lambda_i, params) * phase_matching(lambda_s, lambda_i, params)

def apply_mask(data, threshold_ratio):
    """マスク処理"""
    threshold = np.max(np.abs(data)) * threshold_ratio
    mask = np.abs(data) > threshold
    return data * mask, mask

def gaussian_kernel(time_axis, fwhm, mean=0.0):
    """ガウシアンカーネル生成"""
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    return np.exp(-((time_axis - mean)**2) / (2 * sigma**2))

def apply_time_response(jti_data, time_axis, fwhm_s, mean_s, fwhm_i, mean_i):
    """JTIに時間応答関数を畳み込み"""
    # 時間軸の間隔を取得
    dt = time_axis[1] - time_axis[0]
    
    # FWHMをピクセル単位のsigmaに変換
    sigma_s_pixels = (fwhm_s / (2 * np.sqrt(2 * np.log(2)))) / dt
    sigma_i_pixels = (fwhm_i / (2 * np.sqrt(2 * np.log(2)))) / dt
    
    # 平均値のシフト（簡単のため、ここでは畳み込みのみ実装）
    # 各軸方向にガウシアンフィルタを適用
    jti_convolved = gaussian_filter1d(jti_data, sigma=sigma_s_pixels, axis=0)
    jti_convolved = gaussian_filter1d(jti_convolved, sigma=sigma_i_pixels, axis=1)
    
    return jti_convolved

def resample_jti_to_custom_step(jti_data, original_time, target_step_ps):
    """JTIを指定された時間ステップでリサンプリング"""
    # 元の範囲を保持して新しい時間軸を作成
    time_min, time_max = original_time.min(), original_time.max()
    
    # 指定されたステップで新しい時間軸を作成（元の範囲を確実にカバー）
    n_points = int(np.ceil((time_max - time_min) / target_step_ps)) + 1
    new_time = np.linspace(time_min, time_max, n_points)
    
    # 実際のステップサイズを確認
    actual_step = new_time[1] - new_time[0] if len(new_time) > 1 else target_step_ps
    
    # 過度に細かい場合は制限（元のサイズの3倍まで）
    if len(new_time) > len(original_time) * 3:
        new_time = np.linspace(time_min, time_max, len(original_time) * 3)
        print(f"時間ステップを調整: 要求{target_step_ps:.3f}ps -> 実際{actual_step:.3f}ps")
    
    # 2D補間器を作成
    interpolator = RegularGridInterpolator((original_time, original_time), jti_data, 
                                         method='linear', bounds_error=False, fill_value=0)
    
    # 新しいグリッドでサンプリング
    new_grid_s, new_grid_i = np.meshgrid(new_time, new_time, indexing='ij')
    points = np.column_stack([new_grid_s.ravel(), new_grid_i.ravel()])
    jti_resampled = interpolator(points).reshape(len(new_time), len(new_time))
    
    return jti_resampled, new_time

# グリッド作成
lambda_s_vals = np.linspace(lambda_s_min, lambda_s_max, num_pixels)
lambda_i_vals = np.linspace(lambda_i_min, lambda_i_max, num_pixels)
Lambda_s, Lambda_i = np.meshgrid(lambda_s_vals, lambda_i_vals, indexing="ij")

freq_s_vals = np.linspace(C_LIGHT/(lambda_s_max*NM_TO_M), C_LIGHT/(lambda_s_min*NM_TO_M), num_pixels)
freq_i_vals = np.linspace(C_LIGHT/(lambda_i_max*NM_TO_M), C_LIGHT/(lambda_i_min*NM_TO_M), num_pixels)
Omega_s, Omega_i = np.meshgrid(freq_s_vals, freq_i_vals, indexing="ij")

# プロット設定
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.weight': 'bold', 'axes.titleweight': 'bold', 'axes.labelweight': 'bold',
    'font.size': 14, 'figure.dpi': 120
})

# === 計算実行 ===
print(f"温度 {params['T']}°C でのJSA/JSI/JTI計算中...")

# JSA計算（波長・周波数空間）
if single.upper() == 'T':
    # 単一方向励起のみ（往路のみ）
    JSA_wl = JSA(Lambda_s, Lambda_i, params)
    JSA_freq = JSA(C_LIGHT/(Omega_s*NM_TO_M), C_LIGHT/(Omega_i*NM_TO_M), params)
    print("単一方向励起モード（往路のみ）")
else:
    # 往復励起の和
    JSA_wl = JSA(Lambda_s, Lambda_i, params) + JSA(Lambda_i, Lambda_s, params)
    JSA_freq = JSA(C_LIGHT/(Omega_s*NM_TO_M), C_LIGHT/(Omega_i*NM_TO_M), params) + \
               JSA(C_LIGHT/(Omega_i*NM_TO_M), C_LIGHT/(Omega_s*NM_TO_M), params)
    print("往復励起モード（往路+復路）")

# JSI計算とマスク処理
JSI = np.abs(JSA_wl)**2
JSI_masked, jsi_mask = apply_mask(JSI, mask_threshold_ratio)
JSI_normalized = JSI_masked / np.max(JSI_masked) if np.max(JSI_masked) > 0 else JSI_masked

# JSA周波数空間のマスク処理
JSA_freq_masked, jsa_mask = apply_mask(JSA_freq, mask_threshold_ratio)

print(f"マスク処理: JSI {100*np.sum(jsi_mask)/jsi_mask.size:.1f}%, JSA {100*np.sum(jsa_mask)/jsa_mask.size:.1f}%")

# JTI計算
if apply_window:
    window = np.outer(np.hanning(num_pixels), np.hanning(num_pixels))
    JSA_freq_masked *= window

if zero_padding_factor > 1:
    padded_size = num_pixels * zero_padding_factor
    pad_width = (padded_size - num_pixels) // 2
    JSA_freq_padded = np.pad(JSA_freq_masked, pad_width, mode='constant')
else:
    JSA_freq_padded = JSA_freq_masked
    padded_size = num_pixels

JTI = np.abs(fftshift(fft2(fftshift(JSA_freq_padded))))**2
JTI_normalized = JTI / np.max(JTI) if np.max(JTI) > 0 else JTI

# 時間軸とプロット範囲
df = freq_s_vals[1] - freq_s_vals[0]
time_ps = fftshift(fftfreq(padded_size, d=df)) * S_TO_PS
center_idx = padded_size // 2
half_range = min(int(display_range_ps / (time_ps.max() - time_ps.min()) * padded_size), padded_size // 2 - 1)
plot_slice = slice(center_idx - half_range, center_idx + half_range)

time_plot = time_ps[plot_slice]
JTI_plot = JTI_normalized[plot_slice, plot_slice]

# ステージ移動距離ベースの時間ステップでのリサンプリング（オプション）
if stage.upper() == 'T':
    # 元の表示範囲を保存
    original_time_min, original_time_max = time_plot.min(), time_plot.max()
    
    # ステージ移動距離[μm]を時間[ps]に変換
    # 光速: c = 299792458 m/s = 2.99792458 × 10^8 μm/s
    # 時間[s] = 距離[μm] / 光速[μm/s]
    # 時間[ps] = 距離[μm] / (2.99792458 × 10^8) × 10^12
    step_um_to_ps = step / (C_LIGHT * 1e6) * 1e12  # μm -> ps変換
    target_step_ps = step_um_to_ps
    
    JTI_plot, time_plot_resampled = resample_jti_to_custom_step(JTI_plot, time_plot, target_step_ps)
    print(f"ステージ移動距離ベースでリサンプリング: {step} μm/pixel = {step_um_to_ps:.3f} ps/pixel")
    
    # 元の表示範囲内のデータのみを抽出
    time_mask = (time_plot_resampled >= original_time_min) & (time_plot_resampled <= original_time_max)
    
    if np.any(time_mask):
        time_indices = np.where(time_mask)[0]
        start_idx, end_idx = time_indices[0], time_indices[-1] + 1
        time_plot = time_plot_resampled[start_idx:end_idx]
        JTI_plot = JTI_plot[start_idx:end_idx, start_idx:end_idx]
    else:
        # マスクが見つからない場合は元の範囲を維持
        time_plot = time_plot_resampled
        print("警告: 元の表示範囲でのデータが見つかりません")

# 時間分解能の表示
dt_ps = time_plot[1] - time_plot[0] if len(time_plot) > 1 else 0
dt_fs = dt_ps * PS_TO_FS
print(f"実際の時間分解能: {dt_ps:.3f} ps/pixel = {dt_fs:.1f} fs/pixel")
print(f"JTI表示範囲: {time_plot.min():.2f} ~ {time_plot.max():.2f} ps ({len(time_plot)} pixels)")

# 時間応答関数の畳み込み（オプション）
if time_response.upper() == 'T':
    # fs単位をps単位に変換して関数に渡す
    fwhm_s_ps = response_fwhm_s / PS_TO_FS
    mean_s_ps = response_mean_s / PS_TO_FS
    fwhm_i_ps = response_fwhm_i / PS_TO_FS
    mean_i_ps = response_mean_i / PS_TO_FS
    
    JTI_plot = apply_time_response(JTI_plot, time_plot, 
                                   fwhm_s_ps, mean_s_ps, 
                                   fwhm_i_ps, mean_i_ps)
    # 正規化
    JTI_plot = JTI_plot / np.max(JTI_plot) if np.max(JTI_plot) > 0 else JTI_plot
    print(f"時間応答関数を適用: FWHM_s={response_fwhm_s}fs, FWHM_i={response_fwhm_i}fs")

# 射影計算
jti_proj_s = np.sum(JTI_plot, axis=1)
jti_proj_i = np.sum(JTI_plot, axis=0)
jti_proj_s /= np.max(jti_proj_s) if np.max(jti_proj_s) > 0 else 1
jti_proj_i /= np.max(jti_proj_i) if np.max(jti_proj_i) > 0 else 1

# -45度方向（左上-右下、Δτs=-Δτi）のスライスから変調周期を計算
# スライス = 対角線上(τ, -τ)のJTI値のみ。2D配列から直接取得（補間なし）
# 補正: (Δτs, Δτi)=(τ,-τ) のとき (Δτs-Δτi)=2τ。τのピーク間隔→(Δτs-Δτi)の周期は×2
DIAG_CORRECTION = 2.0  # τ座標から物理座標(Δτs-Δτi)への変換係数

# imshow(JTI_plot.T): 表示は x=Δτs(列), y=Δτi(行)。JTI_plot.T[i,j]=JTI_plot[j,i] で (Δτs,Δτi)=(time_plot[j],time_plot[i])
# よって JTI_plot[j,i] が (Δτs,Δτi)=(time_plot[j],time_plot[i])。対角Δτs=-Δτi は time_plot[j]=-time_plot[i]
# 左上→右下: τを time_plot.min()→max で走らせ、(τ,-τ)をサンプル。j:Δτs=τ, i:Δτi=-τ
tau_diag = np.linspace(time_plot.min(), time_plot.max(), len(time_plot))
diag_profile = np.zeros_like(tau_diag)
for k, tau in enumerate(tau_diag):
    j = np.argmin(np.abs(time_plot - tau))       # Δτs ≈ τ
    i = np.argmin(np.abs(time_plot + tau))       # Δτi ≈ -τ
    diag_profile[k] = JTI_plot[j, i]             # JTI_plot[Δτs_idx, Δτi_idx]
diag_profile /= np.max(diag_profile) if np.max(diag_profile) > 0 else 1

peaks_idx, _ = find_peaks(diag_profile, height=0.1, distance=5)
if len(peaks_idx) >= 2:
    peak_positions_tau_ps = tau_diag[peaks_idx]
    peak_spacings_tau_ps = np.abs(np.diff(peak_positions_tau_ps))
    # τ座標のピーク間隔を(Δτs-Δτi)の変調周期[fs]に変換
    peak_spacings_fs = peak_spacings_tau_ps * DIAG_CORRECTION * PS_TO_FS
    変調周期_fs = np.median(peak_spacings_fs)
    print("=" * 50)
    print("変調周期 (-45度方向、(Δτs-Δτi)座標)")
    print("=" * 50)
    print(f"変調周期: {変調周期_fs:.2f} fs")
    print("=" * 50)
else:
    変調周期_fs = np.nan
    print("=" * 50)
    print("変調周期 (-45度方向射影)")
    print("=" * 50)
    print("変調周期: 検出できず (2つ以上のピークが必要)")
    print("=" * 50)

print("計算完了")

# === プロット ===
# 1サブプロットあたりの正方形の1辺 [inch]（全グラフ同サイズ）
subplot_size = 5.0
# ラベル・タイトル用の余白（幅=高さ×n で正方形を確保）
label_pad = 0.8

time_range = time_plot.max() - time_plot.min()
jti_extent = [time_plot.min() - 0.05*time_range, time_plot.max() + 0.05*time_range] * 2
wl_extent = [lambda_s_min, lambda_s_max, lambda_i_min, lambda_i_max]

if pump_crystal.upper() == 'T':
    # 4プロット横並び: Pump, Crystal, JSI, JTI の順、全正方形
    n_plots = 4
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(n_plots * subplot_size + label_pad * 2, subplot_size + label_pad * 2),
                                              constrained_layout=True)
    
    # ポンプ分布・位相整合の計算
    pump_dist = pump_distribution(Lambda_s, Lambda_i, params)
    phase_match = phase_matching(Lambda_s, Lambda_i, params)
    pump_dist_norm = np.abs(pump_dist)**2
    pump_dist_norm = pump_dist_norm / np.max(pump_dist_norm) if np.max(pump_dist_norm) > 0 else pump_dist_norm
    phase_match_norm = np.abs(phase_match)**2
    phase_match_norm = phase_match_norm / np.max(phase_match_norm) if np.max(phase_match_norm) > 0 else phase_match_norm
    
    # 1. Pump（aspect='equal'で正方形）
    ax1.imshow(pump_dist_norm.T, extent=wl_extent, origin='lower', cmap='jet', aspect='equal', interpolation='none')
    ax1.set(xlabel=r'$\lambda_s$ [nm]', ylabel=r'$\lambda_i$ [nm]', title='Pump Distribution')
    
    # 2. Crystal（aspect='equal'で正方形）
    ax2.imshow(phase_match_norm.T, extent=wl_extent, origin='lower', cmap='jet', aspect='equal', interpolation='none')
    ax2.set(xlabel=r'$\lambda_s$ [nm]', ylabel=r'$\lambda_i$ [nm]', title='Phase Matching')
    
    # 3. JSI（双軸なしでaspect='equal'、正方形に）
    ax3.imshow(JSI_normalized.T, extent=wl_extent, origin='lower', cmap='jet', aspect='equal', interpolation='none')
    ax3.set(xlabel=r'$\lambda_s$ [nm]', ylabel=r'$\lambda_i$ [nm]', title='JSI')
    
    # 4. JTI（aspect='equal'で正方形）
    ax4.imshow(JTI_plot.T, extent=jti_extent, origin='lower', cmap='jet', aspect='equal', interpolation='none')
    ax4.set(xlabel=r'$\Delta \tau_s$ [ps]', ylabel=r'$\Delta \tau_i$ [ps]', title='JTI')
    ax4.set_xlim(jti_extent[0], jti_extent[1])
    ax4.set_ylim(jti_extent[2], jti_extent[3])
    max_time = max(abs(time_plot.min()), abs(time_plot.max()))
    tick_min = int(np.floor(-max_time / jti_tick_interval_ps)) * jti_tick_interval_ps
    tick_max = int(np.ceil(max_time / jti_tick_interval_ps)) * jti_tick_interval_ps
    time_ticks = np.arange(tick_min, tick_max + 0.1, jti_tick_interval_ps).astype(int)
    time_ticks = time_ticks[(time_ticks >= jti_extent[0]) & (time_ticks <= jti_extent[1])]
    ax4.set_xticks(time_ticks)
    ax4.set_yticks(time_ticks)
    
    axes_list = [ax1, ax2, ax3, ax4]
else:
    n_plots = 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(n_plots * subplot_size + label_pad * 2, subplot_size + label_pad * 2),
                                   constrained_layout=True)

    # JSI（aspect='equal'で正方形）
    ax1.imshow(JSI_normalized.T, extent=wl_extent, origin='lower', cmap='jet', aspect='equal', interpolation='none')
    ax1.set(xlabel=r'$\lambda_s$ [nm]', ylabel=r'$\lambda_i$ [nm]', title='JSI')

    # JTI
    ax2.imshow(JTI_plot.T, extent=jti_extent, origin='lower', cmap='jet', aspect='equal', interpolation='none')
    ax2.set(xlabel=r'$\Delta \tau_s$ [ps]', ylabel=r'$\Delta \tau_i$ [ps]', title='JTI')
    ax2.set_xlim(jti_extent[0], jti_extent[1])
    ax2.set_ylim(jti_extent[2], jti_extent[3])
    max_time = max(abs(time_plot.min()), abs(time_plot.max()))
    tick_min = int(np.floor(-max_time / jti_tick_interval_ps)) * jti_tick_interval_ps
    tick_max = int(np.ceil(max_time / jti_tick_interval_ps)) * jti_tick_interval_ps
    time_ticks = np.arange(tick_min, tick_max + 0.1, jti_tick_interval_ps).astype(int)
    time_ticks = time_ticks[(time_ticks >= jti_extent[0]) & (time_ticks <= jti_extent[1])]
    ax2.set_xticks(time_ticks)
    ax2.set_yticks(time_ticks)
    
    axes_list = [ax1, ax2]

for ax in axes_list:
    ax.tick_params(labelsize=14, width=2, length=6)
    for spine in ax.spines.values():
        spine.set_linewidth(2)

# constrained_layoutで余白・ラベルかぶりを自動調整

# 射影グラフ（オプション）
if projection.upper() == 'T':
    fig2, (ax3, ax4, ax5) = plt.subplots(1, 3, figsize=(18, 6))
    
    ax3.plot(time_plot, jti_proj_s, color='gray', linewidth=3)
    ax3.set(xlabel=r'$\Delta\tau_s$ [ps]', ylabel='Normalized Intensity', title=r'JTI Projection along $\Delta\tau_s$')
    ax3.grid(True, linestyle='--', alpha=0.7)
    
    ax4.plot(time_plot, jti_proj_i, color='gray', linewidth=3)
    ax4.set(xlabel=r'$\Delta\tau_i$ [ps]', ylabel='Normalized Intensity', title=r'JTI Projection along $\Delta\tau_i$')
    ax4.grid(True, linestyle='--', alpha=0.7)
    
    # -45度方向（左上-右下、Δτs=-Δτi）の射影
    ax5.plot(tau_diag, diag_profile, 'g-', linewidth=3)
    ax5.set(xlabel=r'$\tau$ (along $\Delta\tau_s=-\Delta\tau_i$) [ps]', ylabel='Normalized Intensity',
            title=r'JTI Projection along -45° diagonal')
    ax5.grid(True, linestyle='--', alpha=0.7)
    
    for ax in [ax3, ax4, ax5]:
        ax.tick_params(labelsize=14, width=2, length=6)
        for spine in ax.spines.values():
            spine.set_linewidth(2)
    
    fig2.tight_layout()

# JTI最大値位置表示
if not np.any(np.isnan(JTI_normalized)):
    max_idx = np.unravel_index(np.argmax(JTI_normalized), JTI_normalized.shape)
    print(f"JTI最大値位置: Δτs = {time_ps[max_idx[0]]:.2f} ps, Δτi = {time_ps[max_idx[1]]:.2f} ps")

plt.show()
print("完了")