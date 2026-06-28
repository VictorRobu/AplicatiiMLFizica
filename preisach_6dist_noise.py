
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
import os, joblib, warnings
warnings.filterwarnings('ignore')

DATASET_DIR = 'preisach_6dist'
OUT_DIR = 'preisach_6dist_noise'
MODELS_DIR = f'{OUT_DIR}/saved_models'
SEED = 42
TEST_SIZE = 0.2
NOISE_LEVELS = [0.01, 0.05, 0.10, 0.20]
TRAIN_NOISE = 0.10

os.makedirs(f'{OUT_DIR}/figures', exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
np.random.seed(SEED)


def add_noise(M, sigma):
    """Zgomot gaussian."""
    return M + np.random.normal(0, sigma, M.shape)


# ═══════════════════════════════════════
#  METODA 1: DENOISING ML
# ═══════════════════════════════════════

def train_denoiser(M_clean_tr, noise_sigma):
    """noisy → clean via PCA + MLP."""
    print(f"\n  [1] DENOISING ML (antrenat la σ={noise_sigma})")

    M_noisy_tr = add_noise(M_clean_tr, noise_sigma)

    pca = PCA(n_components=40, random_state=SEED)
    pca.fit(M_clean_tr)

    scX = StandardScaler(); scY = StandardScaler()
    X_tr = scX.fit_transform(M_noisy_tr)
    y_tr = scY.fit_transform(pca.transform(M_clean_tr))

    model = MLPRegressor(hidden_layer_sizes=(512, 256, 128),
                          max_iter=500, early_stopping=True,
                          random_state=SEED)
    model.fit(X_tr, y_tr)

    return {'model': model, 'pca': pca, 'scX': scX, 'scY': scY,
            'train_noise': noise_sigma}


def apply_denoiser(denoiser, M_noisy):
    X = denoiser['scX'].transform(M_noisy)
    y_pca = denoiser['scY'].inverse_transform(denoiser['model'].predict(X))
    return denoiser['pca'].inverse_transform(y_pca)


# ═══════════════════════════════════════
#  METODA 2: SMOOTHING GAUSSIAN
# ═══════════════════════════════════════

def smooth_gaussian(M_noisy, sigma=3):
    n_pts = M_noisy.shape[1] // 2
    out = np.zeros_like(M_noisy)
    for i in range(len(M_noisy)):
        out[i, :n_pts] = gaussian_filter1d(M_noisy[i, :n_pts], sigma)
        out[i, n_pts:] = gaussian_filter1d(M_noisy[i, n_pts:], sigma)
    return out


# ═══════════════════════════════════════
#  METODA 3: SMOOTHING SAVITZKY-GOLAY
# ═══════════════════════════════════════

def smooth_savgol(M_noisy, window=21, poly=3):
    n_pts = M_noisy.shape[1] // 2
    w = min(window, n_pts - (1 - n_pts % 2))
    if w % 2 == 0: w -= 1
    if w < poly + 2: w = poly + 2 + (1 - (poly+2) % 2)
    out = np.zeros_like(M_noisy)
    for i in range(len(M_noisy)):
        out[i, :n_pts] = savgol_filter(M_noisy[i, :n_pts], w, poly)
        out[i, n_pts:] = savgol_filter(M_noisy[i, n_pts:], w, poly)
    return out


# ═══════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════

if __name__ == '__main__':
    print(f"\n{'='*60}")
    print(f"  PREISACH 6DIST NOISE HANDLING")
    print(f"{'='*60}")

    M = np.load(f'{DATASET_DIR}/M_matrix.npy').astype(np.float64)
    df = pd.read_csv(f'{DATASET_DIR}/metadata.csv')
    print(f"  Curbe: {M.shape}")
    print(f"  Combinatii Hc x Hi:")
    cross = df.groupby(['hc_dist_type','hi_dist_type']).size().unstack(fill_value=0)
    print(cross.to_string())

    
    combo_label = (df['hc_dist_type'] + '_' + df['hi_dist_type']).values
    M_tr, M_te, c_tr, c_te = train_test_split(
        M, combo_label, test_size=TEST_SIZE, random_state=SEED,
        stratify=combo_label)
    print(f"  Train: {len(M_tr)}  Test: {len(M_te)}")

   
    denoiser = train_denoiser(M_tr, TRAIN_NOISE)
    joblib.dump(denoiser, f'{MODELS_DIR}/denoiser.joblib')
    print(f"    ✓ Salvat: {MODELS_DIR}/denoiser.joblib")

    # ═════════════════════════════
    #  EVALUARE GENERALA
    # ═════════════════════════════
    print(f"\n{'='*60}\n  EVALUARE GENERALA (toate combinatiile)\n{'='*60}")
    print(f"  {'Sigma':>6} {'Noisy':>9} {'Denoise':>9} {'Gauss':>9} {'SavGol':>9}")
    print(f"  {'-'*48}")

    results = {'sigma': [], 'noisy': [], 'denoise': [], 'gauss': [], 'savgol': []}

    for sigma in NOISE_LEVELS:
        M_noisy = add_noise(M_te, sigma)
        r2_noisy = r2_score(M_te.flatten(), M_noisy.flatten())
        M_denoised = apply_denoiser(denoiser, M_noisy)
        r2_denoise = r2_score(M_te.flatten(), M_denoised.flatten())
        M_gauss = smooth_gaussian(M_noisy, sigma=3)
        r2_gauss = r2_score(M_te.flatten(), M_gauss.flatten())
        M_savgol = smooth_savgol(M_noisy)
        r2_savgol = r2_score(M_te.flatten(), M_savgol.flatten())

        results['sigma'].append(sigma)
        results['noisy'].append(r2_noisy)
        results['denoise'].append(r2_denoise)
        results['gauss'].append(r2_gauss)
        results['savgol'].append(r2_savgol)

        print(f"  {sigma:>6.2f} {r2_noisy:>9.4f} {r2_denoise:>9.4f} "
              f"{r2_gauss:>9.4f} {r2_savgol:>9.4f}")

    # ═════════════════════════════
    #  EVALUARE PER COMBINATIE 
    # ═════════════════════════════
    print(f"\n{'='*60}")
    print(f"  EVALUARE PER COMBINATIE (la σ=0.10)")
    print(f"{'='*60}")
    print(f"  {'Combo':<25} {'Noisy':>9} {'Denoise':>9} {'Gauss':>9} {'SavGol':>9}")
    print(f"  {'-'*65}")

    per_combo = {}
    sigma_demo = 0.10
    M_noisy = add_noise(M_te, sigma_demo)
    M_denoised = apply_denoiser(denoiser, M_noisy)
    M_gauss = smooth_gaussian(M_noisy, sigma=3)
    M_savgol = smooth_savgol(M_noisy)

    for combo in sorted(set(c_te)):
        mask = c_te == combo
        if mask.sum() < 5: continue
        r2_n = r2_score(M_te[mask].flatten(), M_noisy[mask].flatten())
        r2_d = r2_score(M_te[mask].flatten(), M_denoised[mask].flatten())
        r2_g = r2_score(M_te[mask].flatten(), M_gauss[mask].flatten())
        r2_s = r2_score(M_te[mask].flatten(), M_savgol[mask].flatten())
        per_combo[combo] = (r2_n, r2_d, r2_g, r2_s)
        print(f"  {combo:<25} {r2_n:>9.4f} {r2_d:>9.4f} {r2_g:>9.4f} {r2_s:>9.4f}")

    # ═════════════════════════════
    #  GRAFICE
    # ═════════════════════════════
    print(f"\n  Grafice...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.patch.set_facecolor('#0d1117')

    
    ax = axes[0]; ax.set_facecolor('#161b22')
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
    ax.tick_params(colors='#8b949e')
    ax.plot(results['sigma'], results['noisy'], 'o-', color='#888',
            label='Fara procesare', lw=2)
    ax.plot(results['sigma'], results['denoise'], 'o-', color='#00d4ff',
            label='Denoising ML', lw=2)
    ax.plot(results['sigma'], results['gauss'], 's-', color='#7fff00',
            label='Gaussian', lw=2)
    ax.plot(results['sigma'], results['savgol'], '^-', color='#ff6b6b',
            label='Savitzky-Golay', lw=2)
    ax.set_xlabel('Nivel zgomot σ', color='#8b949e')
    ax.set_ylabel('R²', color='#8b949e')
    ax.set_title('Metode Denoising', color='#e6edf3', fontsize=12)
    ax.legend(facecolor='#21262d', labelcolor='#e6edf3')
    ax.grid(True, alpha=0.1)

    
    ax = axes[1]; ax.set_facecolor('#161b22')
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
    ax.tick_params(colors='#8b949e')
    sigma_demo = 0.10
    idx = 0
    M_clean_ex = M_te[idx]
    M_noisy_ex = M_te[idx] + np.random.normal(0, sigma_demo, M_te.shape[1])
    M_denoised_ex = apply_denoiser(denoiser, M_noisy_ex.reshape(1, -1))[0]
    n_pts = len(M_clean_ex) // 2
    H = np.concatenate([np.linspace(-1, 1, n_pts), np.linspace(1, -1, n_pts)])
    ax.plot(H[:n_pts], M_noisy_ex[:n_pts], color='#888', lw=0.8,
            alpha=0.6, label='Zgomotos')
    ax.plot(H[:n_pts], M_clean_ex[:n_pts], color='#00d4ff', lw=2,
            label='Curat (real)')
    ax.plot(H[:n_pts], M_denoised_ex[:n_pts], color='#ff6b6b', lw=1.5,
            ls='--', label='Denoised ML')
    ax.set_xlabel('H', color='#8b949e'); ax.set_ylabel('M', color='#8b949e')
    ax.set_title(f'Exemplu denoising (σ={sigma_demo}, combo: {c_te[idx]})',
                 color='#e6edf3', fontsize=11)
    ax.legend(facecolor='#21262d', labelcolor='#e6edf3')
    ax.grid(True, alpha=0.1)

    fig.suptitle('Preisach 6dist — Noise Handling', color='#e6edf3',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/figures/noise_comparison.png',
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ noise_comparison.png")

    
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor('#0d1117'); ax.set_facecolor('#161b22')
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
    ax.tick_params(colors='#8b949e')

    combos = list(per_combo.keys())
    x = np.arange(len(combos))
    width = 0.2
    n_vals = [per_combo[c][0] for c in combos]
    d_vals = [per_combo[c][1] for c in combos]
    g_vals = [per_combo[c][2] for c in combos]
    s_vals = [per_combo[c][3] for c in combos]
    ax.bar(x - 1.5*width, n_vals, width, label='Fara', color='#888')
    ax.bar(x - 0.5*width, d_vals, width, label='Denoise ML', color='#00d4ff')
    ax.bar(x + 0.5*width, g_vals, width, label='Gaussian', color='#7fff00')
    ax.bar(x + 1.5*width, s_vals, width, label='SavGol', color='#ff6b6b')
    ax.set_xticks(x)
    ax.set_xticklabels(combos, rotation=20, ha='right', color='#e6edf3', fontsize=9)
    ax.set_ylabel('R²', color='#8b949e')
    ax.set_title(f'Per Combinatie (σ={sigma_demo})', color='#e6edf3', fontsize=12)
    ax.legend(facecolor='#21262d', labelcolor='#e6edf3')
    ax.grid(True, alpha=0.1, axis='y')
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/figures/per_combinatie.png',
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ per_combinatie.png")

    
    pd.DataFrame(results).to_csv(f'{OUT_DIR}/rezultate_noise.csv', index=False)
    print(f"  ✓ rezultate_noise.csv")

    
    print(f"\n{'='*60}\n  REZUMAT\n{'='*60}")
    print(f"  Denoiser antrenat la σ={TRAIN_NOISE}, salvat in {MODELS_DIR}/")
    print(f"\n  Cea mai buna metoda per nivel:")
    for i, sigma in enumerate(results['sigma']):
        methods = {'Denoise ML': results['denoise'][i],
                   'Gaussian': results['gauss'][i],
                   'SavGol': results['savgol'][i]}
        best = max(methods, key=methods.get)
        print(f"    σ={sigma:.2f}: {best} (R²={methods[best]:.4f})")
    print(f"\n  Folosire pe date reale:")
    print(f"    Optiune --denoise in preisach_6dist_inverse_predict.py")
    print(f"{'='*60}\n")
