
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib, os, argparse
from sklearn.metrics import r2_score

# ────────────────────────────────────────────
#  Config
# ────────────────────────────────────────────
ML_DIR      = 'preisach_6dist_ml'
MODELS_DIR  = f'{ML_DIR}/saved_models'
OUT_DIR     = f'{ML_DIR}/figures'
N_POINTS_BRANCH = 200
HC_MAX, HI_MAX = 0.6, 0.3
N_HC, N_HI = 600, 500


COL_REAL = '#1f77b4'    
COL_PRED = '#d62728'     
TXT      = '#222222'
MUT      = '#555555'
GRIDC    = '#dddddd'


# ────────────────────────────────────────────
#  Model Preisach 
# ────────────────────────────────────────────
class PreisachModel:
    def __init__(self, n_hc=N_HC, n_hi=N_HI, hc_max=HC_MAX, hi_max=HI_MAX,
                 hc_center=0.2, sigma_hc=0.1, sigma_hi=0.1,
                 hc_dist_type='lognormal', hi_dist_type='gaussian'):
        self.hc = np.linspace(1e-4, hc_max, n_hc)
        self.hi = np.linspace(-hi_max, hi_max, n_hi)
        self.hc_grid, self.hi_grid = np.meshgrid(self.hc, self.hi)
        self.alpha = self.hi_grid + self.hc_grid
        self.beta  = self.hi_grid - self.hc_grid
        self.state = -np.ones_like(self.alpha)
        if hc_dist_type == 'lognormal':
            mu = np.log(max(hc_center, 1e-6))
            hc_d = (1/(self.hc_grid*sigma_hc*np.sqrt(2*np.pi))) * \
                   np.exp(-(np.log(self.hc_grid)-mu)**2/(2*sigma_hc**2))
        elif hc_dist_type == 'gaussian':
            hc_d = (1/(sigma_hc*np.sqrt(2*np.pi))) * \
                   np.exp(-(self.hc_grid-hc_center)**2/(2*sigma_hc**2))
        elif hc_dist_type == 'lorentzian':
            hc_d = (1/np.pi) * (sigma_hc / ((self.hc_grid-hc_center)**2 + sigma_hc**2))
        else:
            raise ValueError(hc_dist_type)
        if hi_dist_type == 'gaussian':
            hi_d = np.exp(-self.hi_grid**2 / (2*sigma_hi**2))
        elif hi_dist_type == 'lorentzian':
            hi_d = sigma_hi / (self.hi_grid**2 + sigma_hi**2)
        else:
            raise ValueError(hi_dist_type)
        self.weight = hc_d * hi_d
        self.weight /= np.sum(self.weight)
    def update(self, H):
        self.state[H >= self.alpha] = 1
        self.state[H <= self.beta]  = -1
    def magnetization(self):
        return np.sum(self.state * self.weight)
    def simulate(self, H_seq):
        M = []
        for H in H_seq:
            self.update(H); M.append(self.magnetization())
        return np.array(M)


def build_features(hc, shc, shi, hc_dist, hi_dist):
    
    return np.array([[
        hc, shc, shi,
        1.0 if hc_dist == 'lognormal'  else 0.0,
        1.0 if hc_dist == 'gaussian'   else 0.0,
        1.0 if hc_dist == 'lorentzian' else 0.0,
        1.0 if hi_dist == 'gaussian'   else 0.0,
        1.0 if hi_dist == 'lorentzian' else 0.0,
    ]], dtype=float)


def predict_curve(bundle, feats):
    
    scX = bundle['scaler_X']; scY = bundle['scaler_y']; pca = bundle['pca']
    model = bundle['model']
    X_s = scX.transform(feats)
    y_s = model.predict(X_s)
    y_pca = scY.inverse_transform(y_s)
    M = pca.inverse_transform(y_pca)
    return M.ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hc', type=float, default=0.20)
    ap.add_argument('--shc', type=float, default=0.10)
    ap.add_argument('--shi', type=float, default=0.10)
    ap.add_argument('--hc-dist', default='lognormal',
                    choices=['lognormal','gaussian','lorentzian'])
    ap.add_argument('--hi-dist', default='gaussian',
                    choices=['gaussian','lorentzian'])
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

   
    H_up = np.linspace(-1, 1, N_POINTS_BRANCH)
    H_dn = np.linspace(1, -1, N_POINTS_BRANCH)
    H = np.concatenate([H_up, H_dn])

   
    model = PreisachModel(hc_center=args.hc, sigma_hc=args.shc, sigma_hi=args.shi,
                          hc_dist_type=args.hc_dist, hi_dist_type=args.hi_dist)
    M_real = model.simulate(H)

    
    bundle_path = f'{MODELS_DIR}/model_S1.joblib'
    if not os.path.exists(bundle_path):
        raise FileNotFoundError(
            f"Nu gasesc {bundle_path}. Ruleaza intai:  python preisach_6dist_ml.py")
    bundle = joblib.load(bundle_path)
    feats = build_features(args.hc, args.shc, args.shi, args.hc_dist, args.hi_dist)
    M_pred = predict_curve(bundle, feats)

   
    if len(M_pred) != len(H):
       
        Hg_path = f'{MODELS_DIR}/H_grid.npy'
        if os.path.exists(Hg_path):
            H = np.load(Hg_path)
        n = min(len(M_pred), len(M_real), len(H))
        M_pred, M_real, H = M_pred[:n], M_real[:n], H[:n]

    r2 = r2_score(M_real, M_pred)
    rmse = float(np.sqrt(np.mean((M_real - M_pred)**2)))
    npb = len(H)//2
    err = M_real - M_pred

    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2), dpi=150)
    fig.patch.set_facecolor('white')
    for a in (ax1, ax2):
        a.set_facecolor('white')

    fig.suptitle('Predicție Directă Preisach 6dist + Reconstrucție',
                 fontsize=15, fontweight='bold', color=TXT, y=0.99)

   
    ax1.plot(H[:npb], M_real[:npb], color=COL_REAL, lw=2.4, label='Input')
    ax1.plot(H[npb:], M_real[npb:], color=COL_REAL, lw=2.4, ls=(0,(5,2)))
    ax1.plot(H[:npb], M_pred[:npb], color=COL_PRED, lw=2.0, label=f'Reconstruit (R²={r2:.4f})')
    ax1.plot(H[npb:], M_pred[npb:], color=COL_PRED, lw=2.0, ls=(0,(5,2)))

    ax1.axhline(0, color=GRIDC, lw=0.8, zorder=0)
    ax1.axvline(0, color=GRIDC, lw=0.8, zorder=0)
    ax1.set_xlabel('H', fontsize=13, color=TXT)
    ax1.set_ylabel('M', fontsize=13, color=TXT)
    ax1.set_title(f'{args.hc_dist} × {args.hi_dist}\n'
                  f'hc={args.hc:.4f}  σhc={args.shc:.4f}  σhi={args.shi:.4f}',
                  fontsize=12, color=TXT, pad=10)
    ax1.tick_params(colors=MUT, labelsize=10)
    for sp in ['top','right']:
        ax1.spines[sp].set_visible(False)
    ax1.spines['left'].set_color(GRIDC); ax1.spines['bottom'].set_color(GRIDC)
    ax1.legend(fontsize=11, frameon=True, edgecolor=GRIDC, facecolor='white', loc='upper left')
    ax1.set_xlim(-1.1, 1.1); ax1.set_ylim(-1.15, 1.15)

   
    COL_ERR = '#f5a623'
    ax2.plot(H[:npb], err[:npb], color=COL_ERR, lw=2.2)
    ax2.plot(H[npb:], err[npb:], color=COL_ERR, lw=2.2, ls=(0,(5,2)))
    ax2.axhline(0, color=GRIDC, lw=0.8, zorder=0)
    ax2.axvline(0, color=GRIDC, lw=0.8, zorder=0)
    ax2.set_xlabel('H', fontsize=13, color=TXT)
    ax2.set_ylabel('Eroare (Input − Reconstruit)', fontsize=12, color=TXT)
    ax2.set_title(f'Eroarea reconstrucției\nRMSE={rmse:.4f}',
                  fontsize=12, color=TXT, pad=10)
    ax2.tick_params(colors=MUT, labelsize=10)
    for sp in ['top','right']:
        ax2.spines[sp].set_visible(False)
    ax2.spines['left'].set_color(GRIDC); ax2.spines['bottom'].set_color(GRIDC)
    ax2.set_xlim(-1.1, 1.1)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = f'{OUT_DIR}/directa_prezis_vs_real.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"  R2 = {r2:.4f}  RMSE = {rmse:.4f}")
    print(f"  Salvat: {out}")


if __name__ == '__main__':
    main()
