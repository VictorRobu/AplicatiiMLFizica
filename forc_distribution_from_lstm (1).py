
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, sys, time
from scipy.ndimage import gaussian_filter1d, gaussian_filter

import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────
#  CONFIGURARE
# ─────────────────────────────────────────────

MODEL_PATH   = 'pipeline_output/model.pt'
OUT_DIR      = 'forc_reconstruction'
N_HR         = 50       
N_POINTS     = 200      
N_SHOW       = 6        
SMOOTH_SIGMA = 3        
SMOOTH_RHO   = 1.5     

HC_MAX = 2.0
HI_MAX = 1.0
N_HC   = 400
N_HI   = 300
H_SAT  = HC_MAX + HI_MAX + 0.2

os.makedirs(f'{OUT_DIR}/figures', exist_ok=True)


# ─────────────────────────────────────────────
#  MODELUL PREISACH 
# ─────────────────────────────────────────────

class PreisachModel:
    def __init__(self, hc_median=0.3, sigma_log_hc=0.5, sigma_hi=0.3):
        self.mu_log_hc = np.log(hc_median)
        self.hc = np.linspace(1e-4, HC_MAX, N_HC)
        self.hi = np.linspace(-HI_MAX, HI_MAX, N_HI)
        self.hc_grid, self.hi_grid = np.meshgrid(self.hc, self.hi)
        self.alpha = self.hi_grid + self.hc_grid
        self.beta  = self.hi_grid - self.hc_grid
        self.state = -np.ones_like(self.alpha)
        lognorm = (1/(self.hc_grid * sigma_log_hc * np.sqrt(2*np.pi))) * \
                  np.exp(-(np.log(self.hc_grid)-self.mu_log_hc)**2 / (2*sigma_log_hc**2))
        gauss = np.exp(-self.hi_grid**2 / (2*sigma_hi**2))
        self.weight = lognorm * gauss
        self.weight /= np.sum(self.weight)

    def reset(self):
        self.state[:] = -1

    def saturate_positive(self):
        self.state[:] = 1

    def update(self, H):
        self.state[H >= self.alpha] = 1
        self.state[H <= self.beta]  = -1

    def simulate(self, H_seq):
        M = []
        for H in H_seq:
            self.update(H)
            M.append(np.sum(self.state * self.weight))
        return np.array(M)


# ─────────────────────────────────────────────
#  LSTM MODEL 
# ─────────────────────────────────────────────

class UniversalLSTM(nn.Module):
    def __init__(self, n_params=3, hidden=128, n_layers=2, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(1 + n_params, 64), nn.ReLU(), nn.Linear(64, 64))
        self.lstm = nn.LSTM(input_size=64, hidden_size=hidden,
                             num_layers=n_layers, batch_first=True,
                             dropout=dropout if n_layers > 1 else 0)
        self.output_proj = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, params, H_seq):
        B, T = H_seq.shape
        params_exp = params.unsqueeze(1).expand(-1, T, -1)
        x = torch.cat([H_seq.unsqueeze(-1), params_exp], dim=-1)
        x = self.input_proj(x)
        out, _ = self.lstm(x)
        return self.output_proj(out).squeeze(-1)


# ─────────────────────────────────────────────
#  GENERARE FORC 
# ─────────────────────────────────────────────

def generate_forc_real(params, n_Hr=N_HR, n_points=N_POINTS):
   
    hc_med, sig_lhc, sig_hi = params
    model = PreisachModel(hc_median=hc_med, sigma_log_hc=sig_lhc,
                           sigma_hi=sig_hi)

    Hr_vals = np.linspace(H_SAT * 0.9, -H_SAT * 0.9, n_Hr)
    H_common = np.linspace(-H_SAT, H_SAT, n_points)
    M_forc = np.full((n_Hr, n_points), np.nan)

    for k, Hr in enumerate(Hr_vals):
        model.saturate_positive()
        H_prep = np.linspace(H_SAT, Hr, 50)
        model.simulate(H_prep)

        n_measure = max(20, int(n_points * (H_SAT - Hr) / (2 * H_SAT)))
        H_measure = np.linspace(Hr, H_SAT, n_measure)
        M_measure = model.simulate(H_measure)

        valid = H_common >= Hr - 1e-10
        M_forc[k, valid] = np.interp(H_common[valid], H_measure, M_measure)

    return Hr_vals, H_common, M_forc


# ─────────────────────────────────────────────
#  GENERARE FORC
# ─────────────────────────────────────────────

def generate_forc_lstm(lstm_model, params_raw, scP, H_mean, H_std,
                        n_Hr=N_HR, n_points=N_POINTS):
    
    device = next(lstm_model.parameters()).device
    lstm_model.eval()

    Hr_vals = np.linspace(H_SAT * 0.9, -H_SAT * 0.9, n_Hr)
    H_common = np.linspace(-H_SAT, H_SAT, n_points)
    M_forc = np.full((n_Hr, n_points), np.nan)

    
    params_scaled = scP.transform(params_raw.reshape(1, -1))[0]
    params_t = torch.FloatTensor(params_scaled).unsqueeze(0).to(device)

    for k, Hr in enumerate(Hr_vals):
        
        valid = H_common >= Hr - 1e-10
        H_valid = H_common[valid]

        if len(H_valid) < 5:
            continue

        
        H_scaled = (H_valid - H_mean) / H_std
        H_t = torch.FloatTensor(H_scaled).unsqueeze(0).to(device)

        
        with torch.no_grad():
            M_pred = lstm_model(params_t, H_t).cpu().numpy()[0]

        M_forc[k, valid] = M_pred

    return Hr_vals, H_common, M_forc


# ─────────────────────────────────────────────
#  DISTRIBUTIA FORC
# ─────────────────────────────────────────────

def compute_forc_distribution(Hr_vals, H_common, M_forc):
   
    dH = np.diff(H_common)
    dH[dH == 0] = 1e-10
    n_Hr = len(Hr_vals)
    n_pts = len(H_common)

    dM_dH = np.full((n_Hr, n_pts - 1), np.nan)
    for k in range(n_Hr):
        dM_dH[k] = np.diff(M_forc[k]) / dH

    dHr = np.diff(Hr_vals)
    dHr[dHr == 0] = 1e-10

    rho = np.full((n_Hr - 1, n_pts - 1), np.nan)
    for j in range(n_pts - 1):
        rho[:, j] = -0.5 * np.diff(dM_dH[:, j]) / dHr

    return rho


# ─────────────────────────────────────────────
#  VIZUALIZARE
# ─────────────────────────────────────────────

def plot_forc_comparison(materials, out_dir):
   
    n_mat = len(materials)
    fig, axes = plt.subplots(4, n_mat, figsize=(5 * n_mat, 18))
    fig.patch.set_facecolor('#0d1117')

    cmap_forc = plt.cm.coolwarm
    cmap_rho  = 'RdBu_r'

    for col, mat in enumerate(materials):
        Hr     = mat['Hr']
        H_com  = mat['H_common']
        M_real = mat['M_real']
        M_lstm = mat['M_lstm']
        rho_real = mat['rho_real']
        rho_lstm = mat['rho_lstm']
        params   = mat['params']

        n_Hr = len(Hr)
        title = (f"hc={params[0]:.2f}  σlhc={params[1]:.2f}  "
                 f"σhi={params[2]:.2f}")

        for row in range(4):
            ax = axes[row, col]
            ax.set_facecolor('#161b22')
            for sp in ax.spines.values():
                sp.set_edgecolor('#30363d')
            ax.tick_params(colors='#8b949e', labelsize=7)
            ax.grid(True, alpha=0.08)

        
        ax = axes[0, col]
        for k in range(n_Hr):
            c = cmap_forc(k / max(n_Hr - 1, 1))
            valid = ~np.isnan(M_real[k])
            if valid.any():
                ax.plot(H_com[valid], M_real[k, valid],
                        color=c, lw=0.7, alpha=0.7)
        ax.set_title(title, color='#e6edf3', fontsize=8)
        ax.set_ylabel('M', color='#8b949e', fontsize=7)
        if col == 0:
            ax.set_ylabel('FORC Real\nM', color='#e6edf3', fontsize=8)

        
        ax = axes[1, col]
        for k in range(n_Hr):
            c = cmap_forc(k / max(n_Hr - 1, 1))
            valid = ~np.isnan(M_lstm[k])
            if valid.any():
                ax.plot(H_com[valid], M_lstm[k, valid],
                        color=c, lw=0.7, alpha=0.7)
        ax.set_xlabel('H', color='#8b949e', fontsize=7)
        if col == 0:
            ax.set_ylabel('FORC LSTM\nM', color='#e6edf3', fontsize=8)

        
        ax = axes[2, col]
        rho_abs = np.abs(rho_real[~np.isnan(rho_real)])
        vmax = np.percentile(rho_abs, 98) if len(rho_abs) > 0 else 1.0
        vmax = max(vmax, 1e-10)

        im = ax.imshow(rho_real, aspect='auto', cmap=cmap_rho,
                       vmin=-vmax, vmax=vmax,
                       extent=[H_com[0], H_com[-1], Hr[-1], Hr[0]],
                       interpolation='bilinear')
        ax.set_ylabel('H_r', color='#8b949e', fontsize=7)
        if col == 0:
            ax.set_ylabel('ρ Real\nH_r', color='#e6edf3', fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        
        ax = axes[3, col]
        rho_abs_l = np.abs(rho_lstm[~np.isnan(rho_lstm)])
        vmax_l = np.percentile(rho_abs_l, 98) if len(rho_abs_l) > 0 else 1.0
        vmax_l = max(vmax_l, 1e-10)
       
        vmax_use = max(vmax, vmax_l)

        im2 = ax.imshow(rho_lstm, aspect='auto', cmap=cmap_rho,
                        vmin=-vmax_use, vmax=vmax_use,
                        extent=[H_com[0], H_com[-1], Hr[-1], Hr[0]],
                        interpolation='bilinear')
        ax.set_xlabel('H', color='#8b949e', fontsize=7)
        ax.set_ylabel('H_r', color='#8b949e', fontsize=7)
        if col == 0:
            ax.set_ylabel('ρ LSTM\nH_r', color='#e6edf3', fontsize=8)
        plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle('FORC Distribution — Preisach Real vs LSTM Reconstructed\n'
                 'LSTM-ul a invatat implicit distributia Preisach',
                 color='#e6edf3', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = f'{out_dir}/figures/forc_distribution_comparison.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ {path}")


def plot_rho_error(materials, out_dir):
    
    n_mat = len(materials)
    fig, axes = plt.subplots(1, n_mat, figsize=(5 * n_mat, 4))
    fig.patch.set_facecolor('#0d1117')
    if n_mat == 1:
        axes = [axes]

    for col, mat in enumerate(materials):
        ax = axes[col]
        ax.set_facecolor('#161b22')
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363d')
        ax.tick_params(colors='#8b949e', labelsize=7)

        rho_diff = np.abs(mat['rho_real'] - mat['rho_lstm'])
        rho_diff = np.nan_to_num(rho_diff, nan=0.0)

        vmax = np.percentile(rho_diff[rho_diff > 0], 95) if (rho_diff > 0).any() else 1.0

        im = ax.imshow(rho_diff, aspect='auto', cmap='hot_r',
                       vmin=0, vmax=max(vmax, 1e-10),
                       extent=[mat['H_common'][0], mat['H_common'][-1],
                               mat['Hr'][-1], mat['Hr'][0]],
                       interpolation='bilinear')
        ax.set_xlabel('H', color='#8b949e', fontsize=7)
        ax.set_ylabel('H_r', color='#8b949e', fontsize=7)
        ax.set_title(f"hc={mat['params'][0]:.2f}  "
                     f"|Δρ|_max={np.nanmax(rho_diff):.4f}",
                     color='#e6edf3', fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle('|ρ_real - ρ_LSTM| — Eroare distributie FORC',
                 color='#e6edf3', fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/figures/forc_distribution_error.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ {path}")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':

    
    print(f"\n{'═'*65}")
    print(f"  FORC Distribution Reconstruction")
    print(f"{'═'*65}")

    if not os.path.exists(MODEL_PATH):
        print(f"  EROARE: {MODEL_PATH} nu exista!")
        print(f"  Ruleaza intai: python preisach_pipeline.py")
        sys.exit(1)

    checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    
    scP = StandardScaler()
    scP.mean_  = checkpoint['scP_mean']
    scP.scale_ = checkpoint['scP_scale']
    scP.var_   = scP.scale_ ** 2
    scP.n_features_in_ = len(scP.mean_)

    H_mean = checkpoint['H_mean']
    H_std  = checkpoint['H_std']


    lstm_weight = checkpoint['model_state']['lstm.weight_ih_l0']
    hidden_size = lstm_weight.shape[0] // 4  

    model = UniversalLSTM(n_params=3, hidden=hidden_size, n_layers=2)
    model.load_state_dict(checkpoint['model_state'])
    model = model.to(device)
    model.eval()
    print(f"  Model incarcat: hidden={hidden_size}")

    
    meta = pd.read_csv('pipeline_output/materials.csv')
    n_mat = min(N_SHOW, len(meta))

    
    idx_sorted = meta['Hc'].argsort().values
    idx_show = idx_sorted[np.linspace(0, len(idx_sorted)-1, n_mat, dtype=int)]

    print(f"  Materiale selectate: {n_mat}")
    print(f"  Generare FORC (real + LSTM)...\n")

   
    materials = []
    t0 = time.time()

    for i, mat_idx in enumerate(idx_show):
        row = meta.iloc[mat_idx]
        params = np.array([row['hc_median'], row['sigma_log_hc'],
                           row['sigma_hi']])

        print(f"  Material {i+1}/{n_mat}: hc={params[0]:.3f} "
              f"σlhc={params[1]:.3f} σhi={params[2]:.3f}")

        
        Hr, H_com, M_real = generate_forc_real(params)

        
        Hr_l, H_com_l, M_lstm = generate_forc_lstm(
            model, params, scP, H_mean, H_std)

        
        M_real_smooth = M_real.copy()
        M_lstm_smooth = M_lstm.copy()
        for k in range(len(Hr)):
            valid_r = ~np.isnan(M_real_smooth[k])
            if valid_r.sum() > 5:
                M_real_smooth[k, valid_r] = gaussian_filter1d(
                    M_real_smooth[k, valid_r], sigma=SMOOTH_SIGMA)
            valid_l = ~np.isnan(M_lstm_smooth[k])
            if valid_l.sum() > 5:
                M_lstm_smooth[k, valid_l] = gaussian_filter1d(
                    M_lstm_smooth[k, valid_l], sigma=SMOOTH_SIGMA)

        
        rho_real = compute_forc_distribution(Hr, H_com, M_real_smooth)
        rho_lstm = compute_forc_distribution(Hr_l, H_com_l, M_lstm_smooth)

        
        rho_real_s = rho_real.copy()
        rho_lstm_s = rho_lstm.copy()
        rho_real_s[np.isnan(rho_real_s)] = 0
        rho_lstm_s[np.isnan(rho_lstm_s)] = 0
        rho_real_s = gaussian_filter(rho_real_s, sigma=SMOOTH_RHO)
        rho_lstm_s = gaussian_filter(rho_lstm_s, sigma=SMOOTH_RHO)
       
        nan_mask = np.isnan(rho_real) & np.isnan(rho_lstm)
        rho_real_s[nan_mask] = np.nan
        rho_lstm_s[nan_mask] = np.nan

        
        valid = ~np.isnan(rho_real_s) & ~np.isnan(rho_lstm_s)
        if valid.any():
            corr = np.corrcoef(rho_real_s[valid], rho_lstm_s[valid])[0, 1]
            mae  = np.mean(np.abs(rho_real_s[valid] - rho_lstm_s[valid]))
            print(f"    ρ correlation: {corr:.4f}  MAE: {mae:.4f}  "
                  f"(smoothed σ_curve={SMOOTH_SIGMA} σ_rho={SMOOTH_RHO})")
        else:
            corr, mae = 0, 0

        materials.append({
            'params':   params,
            'Hr':       Hr,
            'H_common': H_com,
            'M_real':   M_real,
            'M_lstm':   M_lstm,
            'rho_real': rho_real_s,
            'rho_lstm': rho_lstm_s,
            'corr':     corr,
            'mae':      mae,
        })

    elapsed = time.time() - t0
    print(f"\n  Timp: {elapsed:.1f}s")

   
    print(f"\n  Generare grafice...")
    plot_forc_comparison(materials, OUT_DIR)
    plot_rho_error(materials, OUT_DIR)

   
    rows = []
    for mat in materials:
        rows.append({
            'hc_median':    mat['params'][0],
            'sigma_log_hc': mat['params'][1],
            'sigma_hi':     mat['params'][2],
            'rho_correlation': mat['corr'],
            'rho_mae':         mat['mae'],
        })
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT_DIR}/forc_metrics.csv', index=False)
    print(f"  ✓ {OUT_DIR}/forc_metrics.csv")

   
    corrs = [m['corr'] for m in materials]
    maes  = [m['mae'] for m in materials]
    print(f"\n{'═'*65}")
    print(f"  REZUMAT — FORC Distribution Reconstruction")
    print(f"{'═'*65}")
    print(f"  ρ Correlation:  mean={np.mean(corrs):.4f}  "
          f"median={np.median(corrs):.4f}")
    print(f"  ρ MAE:          mean={np.mean(maes):.4f}  "
          f"median={np.median(maes):.4f}")
    
    print(f"{'═'*65}\n")
