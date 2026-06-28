
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib, os, sys
from sklearn.metrics import r2_score

from preisach_model import PreisachModel

MODELS_DIR = 'preisach_6dist_ml/saved_models'
OUT_DIR = 'preisach_6dist_predictions'
os.makedirs(OUT_DIR, exist_ok=True)


# ═══════════════════════════════════════
#  AUTO-SCALING
# ═══════════════════════════════════════

def compute_scale_factor(params, ranges):
    
    k_min = 1.0; k_max = float('inf')
    for name, v in params.items():
        if name in ranges:
            lo, hi = ranges[name]
            k_min = max(k_min, v / hi)
            if lo > 0: k_max = min(k_max, v / lo)
    if k_min <= 1.0:
        return 1.0, 'in_range'
    elif k_min <= k_max:
        return k_min, 'scaled'
    return k_min, 'no_solution'


def check_ranges(params, ranges):
    out = []
    for name, v in params.items():
        if name in ranges:
            lo, hi = ranges[name]
            if v < lo: out.append(f"{name}={v:.3f} < min={lo:.3f}")
            elif v > hi: out.append(f"{name}={v:.3f} > max={hi:.3f}")
    return out


# ═══════════════════════════════════════
#  PREDICTIE
# ═══════════════════════════════════════

def predict(hc_center, sigma_hc, sigma_hi,
            hc_dist='lognormal', hi_dist='gaussian',
            auto_scale=True):
    """Prezice M(H) cu ML + simulare reala."""

    
    if hc_center <= 0 or sigma_hc <= 0 or sigma_hi <= 0:
        print(f"  EROARE: toti parametrii pozitivi")
        return None
    if hc_dist not in PreisachModel.HC_DIST_TYPES:
        print(f"  EROARE: hc_dist invalid. Valid: {PreisachModel.HC_DIST_TYPES}")
        return None
    if hi_dist not in PreisachModel.HI_DIST_TYPES:
        print(f"  EROARE: hi_dist invalid. Valid: {PreisachModel.HI_DIST_TYPES}")
        return None

    print(f"\n{'='*60}\n  PREDICTIE PREISACH 6DIST (Forward)\n{'='*60}")
    print(f"  Input:")
    print(f"    hc_center = {hc_center}")
    print(f"    sigma_hc  = {sigma_hc}")
    print(f"    sigma_hi  = {sigma_hi}")
    print(f"    hc_dist   = {hc_dist}")
    print(f"    hi_dist   = {hi_dist}")

    
    model_path = f'{MODELS_DIR}/model_S1.joblib'
    if not os.path.exists(model_path):
        print(f"\n  EROARE: {model_path} nu exista.")
        print(f"  Ruleaza: python preisach_6dist_ml.py")
        return None

    try:
        data = joblib.load(model_path)
        H_norm = np.load(f'{MODELS_DIR}/H_grid.npy')
    except Exception as e:
        print(f"  EROARE incarcare: {e}")
        return None

    print(f"\n  Model: {data['model_name']} (R²_val={data['R2_validation']:.4f})")

   
    params_orig = {'hc_center': hc_center, 'sigma_hc': sigma_hc, 'sigma_hi': sigma_hi}
    scale = 1.0
    hc_use, shc_use, shi_use = hc_center, sigma_hc, sigma_hi

    if auto_scale:
        scale, status = compute_scale_factor(params_orig, data['X_ranges'])
        if status == 'in_range':
            print(f"\n  ✓ Parametri in interval")
        elif status == 'scaled':
            hc_use = hc_center / scale; shc_use = sigma_hc / scale; shi_use = sigma_hi / scale
            print(f"\n  → AUTO-SCALING factor={scale:.3f}")
            print(f"     hc={hc_use:.4f} σhc={shc_use:.4f} σhi={shi_use:.4f}")
        else:
            hc_use = hc_center / scale; shc_use = sigma_hc / scale; shi_use = sigma_hi / scale
            print(f"\n  ⚠⚠ Niciun factor uniform nu functioneaza, predictie nesigura")

   
    hc_onehot = [int(hc_dist == t) for t in PreisachModel.HC_DIST_TYPES]
    hi_onehot = [int(hi_dist == t) for t in PreisachModel.HI_DIST_TYPES]
    X_in = np.array([[hc_use, shc_use, shi_use] + hc_onehot + hi_onehot])
    X_s = data['scaler_X'].transform(X_in)
    y_pca = data['model'].predict(X_s)
    y_pca_uns = data['scaler_y'].inverse_transform(y_pca)
    M_ml = data['pca'].inverse_transform(y_pca_uns)[0]
    H_final = H_norm * scale

    
    print(f"\n  Simulare Preisach reala...")
    n_pts = len(H_norm) // 2
    H_real = np.concatenate([np.linspace(-scale, scale, n_pts),
                              np.linspace(scale, -scale, n_pts)])
    try:
        model_real = PreisachModel(
            hc_center=hc_center, sigma_hc=sigma_hc, sigma_hi=sigma_hi,
            hc_dist_type=hc_dist, hi_dist_type=hi_dist)
        M_real = model_real.simulate(H_real)
    except Exception as e:
        print(f"  EROARE simulare: {e}")
        return None

    
    r2 = r2_score(M_real, M_ml)
    rmse = float(np.sqrt(np.mean((M_real - M_ml)**2)))
    mae = float(np.mean(np.abs(M_real - M_ml)))
    max_err = float(np.max(np.abs(M_real - M_ml)))

    print(f"\n  COMPARATIE (ML vs Real):")
    print(f"    R²       = {r2:.4f}")
    print(f"    RMSE     = {rmse:.4f}")
    print(f"    MAE      = {mae:.4f}")
    print(f"    Max err  = {max_err:.4f}")

    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#0d1117')

    ax = axes[0]; ax.set_facecolor('#161b22')
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
    ax.tick_params(colors='#8b949e')
    ax.plot(H_real[:n_pts], M_real[:n_pts], color='#00d4ff', lw=2, label='Real')
    ax.plot(H_real[n_pts:], M_real[n_pts:], color='#00d4ff', lw=2, ls='--')
    ax.plot(H_final[:n_pts], M_ml[:n_pts], color='#ff6b6b', lw=1.5, label='ML')
    ax.plot(H_final[n_pts:], M_ml[n_pts:], color='#ff6b6b', lw=1.5, ls='--')
    ax.axhline(0, color='#444', lw=0.5); ax.axvline(0, color='#444', lw=0.5)
    title = f'M(H) — Hc:{hc_dist} Hi:{hi_dist}\nhc={hc_center} σhc={sigma_hc} σhi={sigma_hi}'
    if scale > 1.001: title += f' (scale={scale:.2f})'
    ax.set_title(title, color='#e6edf3', fontsize=10)
    ax.set_xlabel('H', color='#8b949e'); ax.set_ylabel('M', color='#8b949e')
    ax.legend(facecolor='#21262d', labelcolor='#e6edf3', fontsize=9)
    ax.grid(True, alpha=0.1); ax.set_ylim(-1.05, 1.05)

    ax = axes[1]; ax.set_facecolor('#161b22')
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
    ax.tick_params(colors='#8b949e')
    err = M_ml - M_real
    ax.plot(H_final[:n_pts], err[:n_pts], color='#ffaa00', lw=1.5)
    ax.plot(H_final[n_pts:], err[n_pts:], color='#ffaa00', lw=1.5, ls='--')
    ax.axhline(0, color='white', lw=0.5, alpha=0.5)
    ax.set_title(f'Eroare ML-Real\nR²={r2:.4f} RMSE={rmse:.4f}', color='#e6edf3')
    ax.set_xlabel('H', color='#8b949e'); ax.set_ylabel('Eroare', color='#8b949e')
    ax.grid(True, alpha=0.1)

    fig.suptitle('Preisach 6dist: ML vs Real', color='#e6edf3',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    safe = f'pred_{hc_dist}_{hi_dist}_hc{hc_center:.2f}_shc{sigma_hc:.2f}_shi{sigma_hi:.2f}'
    out = f'{OUT_DIR}/{safe}.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"\n  ✓ {out}")

    return {'H': H_final, 'M_ml': M_ml, 'M_real': M_real,
            'R2': r2, 'RMSE': rmse, 'MAE': mae, 'MaxErr': max_err,
            'scale': scale}


# ═══════════════════════════════════════
#  CLI
# ═══════════════════════════════════════

def get_input():
    print(f"\n{'='*60}\n  INPUT PARAMETRI 6DIST\n{'='*60}")
    print(f"  Intervale: hc∈[0.05,0.40]  σhc∈[0.03,0.20]  σhi∈[0.03,0.20]")
    print(f"  Hc dist: {PreisachModel.HC_DIST_TYPES}")
    print(f"  Hi dist: {PreisachModel.HI_DIST_TYPES}\n")
    try:
        hc = float(input("  hc_center = "))
        shc = float(input("  sigma_hc  = "))
        shi = float(input("  sigma_hi  = "))
        hc_d = input("  hc_dist (lognormal/gaussian/lorentzian) = ").strip().lower()
        if hc_d not in PreisachModel.HC_DIST_TYPES:
            print(f"  Default: lognormal"); hc_d = 'lognormal'
        hi_d = input("  hi_dist (gaussian/lorentzian) = ").strip().lower()
        if hi_d not in PreisachModel.HI_DIST_TYPES:
            print(f"  Default: gaussian"); hi_d = 'gaussian'
        return hc, shc, shi, hc_d, hi_d
    except (ValueError, KeyboardInterrupt):
        return None


if __name__ == '__main__':
    if len(sys.argv) >= 4:
        try:
            hc = float(sys.argv[1]); shc = float(sys.argv[2]); shi = float(sys.argv[3])
            hc_d = sys.argv[4] if len(sys.argv) >= 5 else 'lognormal'
            hi_d = sys.argv[5] if len(sys.argv) >= 6 else 'gaussian'
            predict(hc, shc, shi, hc_d, hi_d)
        except ValueError:
            print("Format: python preisach_6dist_predict.py hc shc shi [hc_dist] [hi_dist]")
    else:
        result = get_input()
        if result:
            predict(*result)
            while True:
                try:
                    ans = input("\n  Inca o predictie? (y/n): ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    break
                if ans != 'y': break
                result = get_input()
                if result: predict(*result)
