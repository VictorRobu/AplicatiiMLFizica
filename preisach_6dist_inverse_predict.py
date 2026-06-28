
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, sys, joblib, argparse
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d

from preisach_model import PreisachModel

_trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

MODELS_DIR = 'preisach_6dist_inverse/saved_models'
OUT_DIR = 'preisach_6dist_inverse_predictions'
os.makedirs(OUT_DIR, exist_ok=True)


# ═══════════════════════════════════════
#  CLASE NECESARE PT UNPICKLING
# ═══════════════════════════════════════

class WeightedStackingRegressor:
    """Definitie minima pentru unpickling joblib."""
    def __init__(self, seed=42):
        self.base_models = []; self.weights = None
        self.meta = None; self.fitted_models = []

    def predict(self, X):
        preds = [m.predict(X) for _, m in self.fitted_models]
        weighted = sum(w * p for w, p in zip(self.weights, preds))
        if self.meta is not None:
            return (weighted + self.meta.predict(np.hstack(preds))) / 2
        return weighted


class ClassifierCNN2Ch(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 32, 7, padding=3),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(10))
        self.fc = nn.Sequential(
            nn.Linear(128*10, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_classes))

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


# ═══════════════════════════════════════
#  PRE-PROCESARE CURBA
# ═══════════════════════════════════════

def detect_branches(H, M):
    H = np.asarray(H, dtype=np.float64); M = np.asarray(M, dtype=np.float64)
    if len(H) < 4:
        raise ValueError(f"Curba prea scurta ({len(H)} puncte)")
    idx_max = int(np.argmax(H))
    if idx_max < 2 or idx_max > len(H) - 3:
        idx_max = len(H) // 2
    return H[:idx_max+1], M[:idx_max+1], H[idx_max:], M[idx_max:]


def preprocess_curve(H_raw, M_raw, M_sat=None, n_pts=200):
    H_raw = np.asarray(H_raw, dtype=np.float64)
    M_raw = np.asarray(M_raw, dtype=np.float64)
    if np.any(np.isnan(H_raw)) or np.any(np.isnan(M_raw)):
        raise ValueError("NaN in curba")
    if np.any(np.isinf(H_raw)) or np.any(np.isinf(M_raw)):
        raise ValueError("Inf in curba")

    print(f"  H input: [{H_raw.min():.3f}, {H_raw.max():.3f}] ({len(H_raw)} puncte)")
    print(f"  M input: [{M_raw.min():.3f}, {M_raw.max():.3f}]")

    H_up_raw, M_up_raw, H_dn_raw, M_dn_raw = detect_branches(H_raw, M_raw)
    print(f"  Detectat: {len(H_up_raw)} asc, {len(H_dn_raw)} desc")

    H_scale = max(abs(H_raw.min()), abs(H_raw.max()))
    if H_scale <= 0: raise ValueError("H = 0 peste tot")
    H_up_n = H_up_raw / H_scale; H_dn_n = H_dn_raw / H_scale
    print(f"  H scale: {H_scale:.4f}")

    if M_sat is not None:
        M_scale = float(M_sat)
        print(f"  M_sat (user): {M_scale:.4f}")
    else:
        M_scale = max(abs(M_raw.min()), abs(M_raw.max()))
        asym = abs(abs(M_raw.max()) - abs(M_raw.min())) / M_scale
        if asym > 0.1:
            print(f"  ⚠ Asimetrie {asym:.1%} — foloseste --M-sat daca stii M_sat")

    M_up_n = M_up_raw / M_scale; M_dn_n = M_dn_raw / M_scale
    print(f"  M scale: {M_scale:.4f}")

    H_up_t = np.linspace(-1.0, 1.0, n_pts)
    H_dn_t = np.linspace(1.0, -1.0, n_pts)
    s_up = np.argsort(H_up_n); s_dn = np.argsort(H_dn_n)
    M_up = np.interp(H_up_t, H_up_n[s_up], M_up_n[s_up])
    M_dn = np.interp(H_dn_t[::-1], H_dn_n[s_dn], M_dn_n[s_dn])[::-1]

    H_full = np.concatenate([H_up_t, H_dn_t]).astype(np.float32)
    M_full = np.concatenate([M_up, M_dn]).astype(np.float32)
    print(f"  ✓ Pre-procesat: 400 puncte, H ∈ [-1, +1]")
    return H_full, M_full, H_scale, M_scale


# ═══════════════════════════════════════
#  FEATURES
# ═══════════════════════════════════════

def compute_derivative(M, H, global_max=None):
    n_pts = len(M) // 2
    dM = np.zeros_like(M)
    for s, e in [(0, n_pts), (n_pts, 2*n_pts)]:
        dH = np.diff(H[s:e]); dH[dH==0] = 1e-10
        d1 = np.diff(M[s:e]) / dH
        dM[s:e-1] = d1; dM[e-1] = d1[-1]
    mx = global_max if global_max is not None else np.abs(dM).max()
    if mx > 0: dM = dM / mx
    return dM.astype(np.float32)


def compute_d2M(M, H, global_max=None):
    n_pts = len(M) // 2
    d2M = np.zeros_like(M)
    for s, e in [(0, n_pts), (n_pts, 2*n_pts)]:
        dH = np.diff(H[s:e]); dH[dH==0] = 1e-10
        d1 = np.diff(M[s:e]) / dH
        d2 = np.diff(d1) / dH[:-1]
        d2M[s:e-2] = d2
        d2M[e-2] = d2[-1] if len(d2) > 0 else 0
        d2M[e-1] = d2M[e-2]
    mx = global_max if global_max is not None else np.abs(d2M).max()
    if mx > 0: d2M = d2M / mx
    return d2M.astype(np.float32)


def extract_physics(H, M):
    n_pts = len(M) // 2
    H_up, M_up = H[:n_pts], M[:n_pts]
    H_dn, M_dn = H[n_pts:], M[n_pts:]
    feat = np.zeros(12, dtype=np.float32)

    sc = np.where(np.diff(np.sign(M_up)))[0]
    if len(sc) > 0:
        idx = sc[0]; dy = M_up[idx+1] - M_up[idx]
        Hc = abs(H_up[idx] - M_up[idx]*(H_up[idx+1]-H_up[idx])/dy) if abs(dy)>1e-15 else abs(H_up[idx])
    else: Hc = 0
    feat[0] = Hc

    sc2 = np.where(np.diff(np.sign(H_dn)))[0]
    if len(sc2) > 0:
        idx = sc2[0]; dh = H_dn[idx+1] - H_dn[idx]
        Mr = abs(M_dn[idx] - H_dn[idx]*(M_dn[idx+1]-M_dn[idx])/dh) if abs(dh)>1e-15 else abs(M_dn[idx])
    else: Mr = abs(M_dn[n_pts//2])
    feat[1] = Mr; feat[2] = abs(M_up[-1])

    dH = np.diff(H_up); dH[dH==0] = 1e-10
    dMdH = np.diff(M_up) / dH
    feat[3] = dMdH[min(sc[0],len(dMdH)-1)] if len(sc)>0 else dMdH[n_pts//2]
    d2 = np.diff(dMdH); feat[4] = np.max(np.abs(d2)) if len(d2)>0 else 0
    feat[5] = abs(_trapz(M_up, H_up) - _trapz(M_dn, H_dn))
    feat[6] = Mr / feat[2] if feat[2] > 1e-10 else 0

    h_mid = Hc / 2
    feat[7] = np.interp(h_mid, H_dn[::-1], M_dn[::-1]) - np.interp(h_mid, H_up, M_up)
    dMdH_s = gaussian_filter1d(dMdH, sigma=3)
    thr = dMdH_s.max() * 0.5
    above = np.where(dMdH_s > thr)[0]
    feat[8] = H_up[above[-1]] - H_up[above[0]] if len(above) > 1 else 0
    dMdH_n = dMdH_s / (dMdH_s.sum() + 1e-10)
    mean_h = np.sum(H_up[:-1] * dMdH_n)
    var_h = np.sum((H_up[:-1]-mean_h)**2 * dMdH_n)
    feat[9] = np.sum((H_up[:-1]-mean_h)**4 * dMdH_n) / var_h**2 if var_h > 1e-10 else 0
    feat[10] = np.sum((H_up[:-1]-mean_h)**3 * dMdH_n) / var_h**1.5 if var_h > 1e-10 else 0
    feat[11] = np.interp(0.8, H_up, M_up) / (np.interp(0.5, H_up, M_up) + 1e-10)

    return feat


def apply_denoiser(M_noisy_2d):
    denoiser_path = 'preisach_6dist_noise/saved_models/denoiser.joblib'
    if not os.path.exists(denoiser_path):
        print(f"  ⚠ Denoiser inexistent ({denoiser_path})")
        print(f"     Ruleaza intai: python preisach_6dist_noise.py")
        return None
    d = joblib.load(denoiser_path)
    X = d['scX'].transform(M_noisy_2d)
    y_pca = d['scY'].inverse_transform(d['model'].predict(X))
    return d['pca'].inverse_transform(y_pca)


def read_csv_curve(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Inexistent: {csv_path}")
    df = pd.read_csv(csv_path)
    cols = [c.strip().lower() for c in df.columns]
    H_names = ['h','field','magnetic_field','b','happlied']
    M_names = ['m','magnetization','magnetisation','mz','moment']
    H_col = M_col = None
    for i, c in enumerate(cols):
        if H_col is None and c in H_names: H_col = df.columns[i]
        if M_col is None and c in M_names: M_col = df.columns[i]
    if H_col is None or M_col is None:
        H_col, M_col = df.columns[0], df.columns[1]
        print(f"  ⚠ Folosesc primele 2 col: '{H_col}', '{M_col}'")
    else:
        print(f"  Detectat: H='{H_col}' M='{M_col}'")
    return df[H_col].values, df[M_col].values


# ═══════════════════════════════════════
#  PREDICTIE
# ═══════════════════════════════════════

def predict_inverse(H_input, M_input, M_sat=None, denoise=False, M_original=None):
   
    print(f"\n{'='*60}\n  PREDICTIE INVERSA 6DIST\n{'='*60}")

    if not os.path.exists(f'{MODELS_DIR}/config.joblib'):
        print(f"\n  EROARE: Modelele nu exista in {MODELS_DIR}")
        print(f"  Ruleaza: python preisach_6dist_inverse.py")
        return None

    try:
        config = joblib.load(f'{MODELS_DIR}/config.joblib')
    except Exception as e:
        print(f"  EROARE: {e}")
        return None

    print(f"  Model R²={config['test_R2']:.4f} "
          f"acc_Hc={config['test_acc_hc']:.1%} "
          f"acc_Hi={config['test_acc_hi']:.1%}")

    
    print(f"\n  Pre-procesare...")
    try:
        H_norm, M_norm, H_scale, M_scale = preprocess_curve(H_input, M_input, M_sat=M_sat)
    except ValueError as e:
        print(f"  EROARE: {e}")
        return None

    
    if denoise:
        print(f"\n  Aplicare denoiser ML...")
        M_clean = apply_denoiser(M_norm.reshape(1, -1))
        if M_clean is not None:
            M_norm = M_clean[0].astype(np.float32)
            print(f"    ✓ Curba curatata")

   
    dM_max = config.get('dM_max', None)
    d2M_max = config.get('d2M_max', None)
    dM = compute_derivative(M_norm, H_norm, global_max=dM_max)
    d2M = compute_d2M(M_norm, H_norm, global_max=d2M_max)
    phys = extract_physics(H_norm, M_norm)

    HC_DIST = config['hc_dist_names']
    HI_DIST = config['hi_dist_names']

    
    print(f"\n  Clasificare...")
    cnn_hc_data = torch.load(f'{MODELS_DIR}/cnn_hc.pt',
                              map_location=DEVICE, weights_only=False)
    cnn_hc = ClassifierCNN2Ch(n_classes=3).to(DEVICE)
    cnn_hc.load_state_dict(cnn_hc_data['state_dict'])
    cnn_hc.eval()

    X_cnn = np.stack([M_norm, dM], axis=0)[None]
    X_t = torch.FloatTensor(X_cnn).to(DEVICE)
    with torch.no_grad():
        probs_hc = torch.softmax(cnn_hc(X_t), dim=1).cpu().numpy()[0]
    hc_pred = int(np.argmax(probs_hc))
    hc_conf = float(probs_hc.max())
    print(f"    CNN-Hc: {HC_DIST[hc_pred]} (prob={hc_conf:.3f})")
    print(f"      " + ", ".join(f"{n}={p:.3f}" for n,p in zip(HC_DIST, probs_hc)))

   
    cnn_hi_data = torch.load(f'{MODELS_DIR}/cnn_hi.pt',
                              map_location=DEVICE, weights_only=False)
    cnn_hi = ClassifierCNN2Ch(n_classes=2).to(DEVICE)
    cnn_hi.load_state_dict(cnn_hi_data['state_dict'])
    cnn_hi.eval()
    with torch.no_grad():
        probs_hi = torch.softmax(cnn_hi(X_t), dim=1).cpu().numpy()[0]
    hi_pred = int(np.argmax(probs_hi))
    hi_conf = float(probs_hi.max())
    print(f"    CNN-Hi: {HI_DIST[hi_pred]} (prob={hi_conf:.3f})")
    print(f"      " + ", ".join(f"{n}={p:.3f}" for n,p in zip(HI_DIST, probs_hi)))

    
    sk = joblib.load(f'{MODELS_DIR}/sklearn_classifiers.joblib')
    phys_s = sk['scaler'].transform(phys.reshape(1, -1))
    sk_hc_pred = int(sk['hc_classifier'].predict(phys_s)[0])
    sk_hi_pred = int(sk['hi_classifier'].predict(phys_s)[0])
    print(f"    sklearn Hc: {HC_DIST[sk_hc_pred]} | Hi: {HI_DIST[sk_hi_pred]}")

    
    avg_conf = (hc_conf + hi_conf) / 2
    threshold = config['confidence_threshold']
    combo_name = f'{HC_DIST[hc_pred]}_{HI_DIST[hi_pred]}'

    if avg_conf >= threshold:
        reg_path = f'{MODELS_DIR}/regressor_{combo_name}.joblib'
        if os.path.exists(reg_path):
            reg_name = combo_name
            print(f"\n  → specialist regressor ({combo_name})")
        else:
            reg_name = 'generic'
            print(f"\n  → generic (specialist {combo_name} negasit)")
    else:
        reg_name = 'generic'
        print(f"\n  → generic (avg_conf {avg_conf:.3f} < {threshold})")

    reg = joblib.load(f'{MODELS_DIR}/regressor_{reg_name}.joblib')

    
    X_full = np.concatenate([M_norm, dM, d2M, phys_s[0]]).astype(np.float32)
    X_pca = reg['pca'].transform(X_full.reshape(1, -1))
    X_pca_s = reg['scaler_X'].transform(X_pca)
    params_norm = reg['scaler_y'].inverse_transform(reg['model'].predict(X_pca_s))[0]

    
    params_orig = params_norm * H_scale if H_scale != 1.0 else params_norm

   
    print(f"\n{'='*60}\n  REZULTAT\n{'='*60}")
    print(f"  Hc dist: {HC_DIST[hc_pred]} (conf={hc_conf:.3f})")
    print(f"  Hi dist: {HI_DIST[hi_pred]} (conf={hi_conf:.3f})")
    pnames = config['param_names']
    if H_scale != 1.0:
        print(f"  Parametri (normalizati):")
        for n, v in zip(pnames, params_norm): print(f"    {n:<12} = {v:.4f}")
        print(f"  Parametri (scala originala, × {H_scale:.4f}):")
    else:
        print(f"  Parametri:")
    for n, v in zip(pnames, params_orig): print(f"    {n:<12} = {v:.4f}")

   
    print(f"\n  Reconstructie curba cu params prezisi...")
    M_reconstructed = None
    r2_recon = None
    rmse_recon = None
    try:
       
        hc_clamped  = float(np.clip(params_norm[0], 0.01, 0.50))
        shc_clamped = float(np.clip(params_norm[1], 0.01, 0.25))
        shi_clamped = float(np.clip(params_norm[2], 0.01, 0.25))

        if (hc_clamped  != float(params_norm[0]) or
            shc_clamped != float(params_norm[1]) or
            shi_clamped != float(params_norm[2])):
            print(f"    ⚠ Params clamped la intervale valide:")
            print(f"       hc:  {params_norm[0]:.4f} -> {hc_clamped:.4f}")
            print(f"       σhc: {params_norm[1]:.4f} -> {shc_clamped:.4f}")
            print(f"       σhi: {params_norm[2]:.4f} -> {shi_clamped:.4f}")
            print(f"      (Zgomot mare → predictie nesigura, vezi figura)")

        
        model_pred = PreisachModel(
            hc_center=hc_clamped,
            sigma_hc=shc_clamped,
            sigma_hi=shi_clamped,
            hc_dist_type=HC_DIST[hc_pred],
            hi_dist_type=HI_DIST[hi_pred])
        M_reconstructed = model_pred.simulate(H_norm).astype(np.float32)

        
        from sklearn.metrics import r2_score
        r2_recon = r2_score(M_norm, M_reconstructed)
        rmse_recon = float(np.sqrt(np.mean((M_norm - M_reconstructed)**2)))
        max_err = float(np.max(np.abs(M_norm - M_reconstructed)))

        print(f"    R²   input vs reconstruit = {r2_recon:.4f}")
        print(f"    RMSE input vs reconstruit = {rmse_recon:.4f}")
        print(f"    Max err                   = {max_err:.4f}")

        
        if M_original is not None and len(M_original) == len(M_norm):
            r2_vs_orig = r2_score(M_original, M_reconstructed)
            rmse_vs_orig = float(np.sqrt(np.mean((M_original - M_reconstructed)**2)))
            print(f"    R²   original vs reconstruit = {r2_vs_orig:.4f}")
            print(f"    RMSE original vs reconstruit = {rmse_vs_orig:.4f}")

        if r2_recon > 0.98:
            print(f"    ✓ Reconstructie excelenta — params prezisi sunt corecti")
        elif r2_recon > 0.90:
            print(f"    ~ Reconstructie buna — params aproximativi")
        else:
            print(f"    ⚠ Reconstructie slaba — params posibili gresiti")
    except Exception as e:
        print(f"    EROARE reconstructie: {e}")

   
    if M_reconstructed is not None:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    else:
        fig, axes = plt.subplots(1, 1, figsize=(9, 5))
        axes = [axes]
    fig.patch.set_facecolor('white')

    
    ax = axes[0]; ax.set_facecolor('white')
    for sp in ax.spines.values(): sp.set_edgecolor('#cccccc')
    ax.tick_params(colors='#333333')
    n2 = len(H_norm) // 2
    H_plot = H_norm * H_scale

    
    if M_original is not None and len(M_original) == len(M_norm):
        ax.plot(H_plot[:n2], M_original[:n2], color='#7fff00', lw=2.5,
                label='Original (curat)', zorder=4, alpha=0.95)
        ax.plot(H_plot[n2:], M_original[n2:], color='#7fff00', lw=2.5,
                ls='--', zorder=4, alpha=0.95)

   
    input_label = 'Input (zgomotos)' if M_original is not None else 'Input'
    ax.plot(H_plot[:n2], M_norm[:n2], color='#1f77b4', lw=1.5,
            label=input_label, zorder=3, alpha=0.7)
    ax.plot(H_plot[n2:], M_norm[n2:], color='#1f77b4', lw=1.5,
            ls='--', zorder=3, alpha=0.7)

    
    if M_reconstructed is not None:
        ax.plot(H_plot[:n2], M_reconstructed[:n2], color='#ff6b6b', lw=1.5,
                label=f'Reconstruit (R²={r2_recon:.4f})', zorder=2, alpha=0.9)
        ax.plot(H_plot[n2:], M_reconstructed[n2:], color='#ff6b6b', lw=1.5,
                ls='--', zorder=2, alpha=0.9)

    ax.axhline(0, color='#999999', lw=0.5); ax.axvline(0, color='#999999', lw=0.5)
    ax.set_xlabel('H', color='#333333'); ax.set_ylabel('M', color='#333333')
    ax.grid(True, alpha=0.1); ax.set_ylim(-1.1, 1.1)
    title = (f'Hc:{HC_DIST[hc_pred]}({hc_conf:.2f}) | '
             f'Hi:{HI_DIST[hi_pred]}({hi_conf:.2f})\n'
             f'hc={params_orig[0]:.4f} σhc={params_orig[1]:.4f} σhi={params_orig[2]:.4f}')
    ax.set_title(title, color='#222222', fontsize=10)
    ax.legend(facecolor='white', labelcolor='#222222', edgecolor='#cccccc', fontsize=9)

    
    if M_reconstructed is not None:
        ax = axes[1]; ax.set_facecolor('white')
        for sp in ax.spines.values(): sp.set_edgecolor('#cccccc')
        ax.tick_params(colors='#333333')

       
        if M_original is not None and len(M_original) == len(M_norm):
            err_input = M_norm - M_original
            err_recon = M_reconstructed - M_original
            ax.plot(H_plot[:n2], err_input[:n2], color='#1f77b4', lw=1,
                    alpha=0.6, label='Input − Original')
            ax.plot(H_plot[n2:], err_input[n2:], color='#1f77b4', lw=1,
                    ls='--', alpha=0.6)
            ax.plot(H_plot[:n2], err_recon[:n2], color='#ff6b6b', lw=1.5,
                    label='Reconstruit − Original')
            ax.plot(H_plot[n2:], err_recon[n2:], color='#ff6b6b', lw=1.5, ls='--')
            ax.set_ylabel('Eroare', color='#333333')
            ax.set_title('Eroarea fata de curba originala',
                         color='#222222', fontsize=10)
            ax.legend(facecolor='white', labelcolor='#222222', edgecolor='#cccccc', fontsize=8)
        else:
            err = M_norm - M_reconstructed
            ax.plot(H_plot[:n2], err[:n2], color='#ffaa00', lw=1.5)
            ax.plot(H_plot[n2:], err[n2:], color='#ffaa00', lw=1.5, ls='--')
            ax.set_ylabel('Eroare (Input − Reconstruit)', color='#333333')
            ax.set_title(f'Eroarea reconstructiei\nRMSE={rmse_recon:.4f}',
                         color='#222222', fontsize=10)

        ax.axhline(0, color='#999999', lw=0.5, alpha=0.5)
        ax.set_xlabel('H', color='#333333')
        ax.grid(True, alpha=0.1)

    fig.suptitle('Predictie Inversa Preisach 6dist + Reconstructie',
                 color='#222222', fontsize=12, fontweight='bold')
    plt.tight_layout()
    out = f'{OUT_DIR}/prediction.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\n  ✓ {out}")

    return {
        'hc_dist': HC_DIST[hc_pred], 'hi_dist': HI_DIST[hi_pred],
        'hc_conf': hc_conf, 'hi_conf': hi_conf,
        'params': {n: float(v) for n, v in zip(pnames, params_orig)},
        'params_normalized': {n: float(v) for n, v in zip(pnames, params_norm)},
        'H_scale': float(H_scale), 'M_scale': float(M_scale),
        'M_reconstructed': M_reconstructed,
        'r2_reconstruction': r2_recon,
    }


# ═══════════════════════════════════════
#  DEMO
# ═══════════════════════════════════════

def demo(noise_sigma=0.0, hc_dist='lognormal', hi_dist='gaussian', denoise=False):
    print(f"\n  DEMO: genereaza curba {hc_dist}-{hi_dist}")
    hc, shc, shi = 0.2, 0.1, 0.1
    print(f"  Params reali: hc={hc}, σhc={shc}, σhi={shi}")

    H = np.concatenate([np.linspace(-1, 1, 200), np.linspace(1, -1, 200)])
    model = PreisachModel(hc_center=hc, sigma_hc=shc, sigma_hi=shi,
                           hc_dist_type=hc_dist, hi_dist_type=hi_dist)
    M_clean = model.simulate(H).astype(np.float32)
    M = M_clean.copy()

    if noise_sigma > 0:
        print(f"  Zgomot σ={noise_sigma} adaugat\n")
        M = M + np.random.normal(0, noise_sigma, M.shape)
       
        result = predict_inverse(H, M, denoise=denoise, M_original=M_clean)
    else:
        result = predict_inverse(H, M, denoise=denoise)

    if not result: return

    print(f"\n  --- VERIFICARE ---")
    for n, real in zip(['hc_center','sigma_hc','sigma_hi'], [hc, shc, shi]):
        pred = result['params'][n]
        print(f"    {n}: real={real:.4f} pred={pred:.4f} eroare={abs(pred-real):.4f}")
    ok_hc = result['hc_dist'] == hc_dist
    ok_hi = result['hi_dist'] == hi_dist
    print(f"    Hc dist: real={hc_dist} pred={result['hc_dist']} {'✓' if ok_hc else '✗'}")
    print(f"    Hi dist: real={hi_dist} pred={result['hi_dist']} {'✓' if ok_hi else '✗'}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predictie inversa Preisach 6dist')
    parser.add_argument('csv', nargs='?', help='CSV cu coloane H, M')
    parser.add_argument('--M-sat', type=float, default=None)
    parser.add_argument('--demo-noise', type=float, default=0.0)
    parser.add_argument('--hc-dist', default='lognormal',
                         choices=PreisachModel.HC_DIST_TYPES)
    parser.add_argument('--hi-dist', default='gaussian',
                         choices=PreisachModel.HI_DIST_TYPES)
    parser.add_argument('--denoise', action='store_true',
                         help='Aplica denoiser ML inainte de predictie')
    args = parser.parse_args()

    if args.csv:
        try:
            H, M = read_csv_curve(args.csv)
            predict_inverse(H, M, M_sat=args.M_sat, denoise=args.denoise)
        except (FileNotFoundError, ValueError) as e:
            print(f"  EROARE: {e}")
    else:
        demo(noise_sigma=args.demo_noise,
             hc_dist=args.hc_dist, hi_dist=args.hi_dist,
             denoise=args.denoise)
