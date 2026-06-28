

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.decomposition import PCA
import warnings
import os
import json
import time
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
#  CONFIGURARE
# ─────────────────────────────────────────────

DATASET_DIR = 'forc_dataset'
OUT_DIR     = 'forc_ml_results'
SEED        = 42
TEST_SIZE   = 0.2
PCA_VAR     = 0.99

FORC_MIN_AMPLITUDE = 0.05   
FORC_MIN_VALID_FRAC = 0.20  

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(f'{OUT_DIR}/figures', exist_ok=True)


# ─────────────────────────────────────────────
#  INCARCARE DATE
# ─────────────────────────────────────────────

def load_forc_dataset(dataset_dir):
    print(f"\n{'═'*70}")
    print(f"  Incarcare FORC dataset din: {dataset_dir}/")
    print(f"{'═'*70}")

    data = {
        'H_major':  np.load(f'{dataset_dir}/major_loops/H_major.npy'),
        'M_major':  np.load(f'{dataset_dir}/major_loops/M_major.npy'),
        'H_common': np.load(f'{dataset_dir}/forc/H_forc_common.npy'),
        'M_forc':   np.load(f'{dataset_dir}/forc/M_forc.npy'),
        'Hr':       np.load(f'{dataset_dir}/forc/Hr_values.npy'),
        'rho':      np.load(f'{dataset_dir}/forc/forc_distribution.npy'),
        'H_minor':  np.load(f'{dataset_dir}/minor_loops/H_minor.npy'),
        'M_minor':  np.load(f'{dataset_dir}/minor_loops/M_minor.npy'),
        'meta':     pd.read_csv(f'{dataset_dir}/materials_metadata.csv'),
        'minor_meta': pd.read_csv(f'{dataset_dir}/minor_loops/minor_metadata.csv'),
    }

    print(f"  Materiale  : {len(data['meta'])}")
    print(f"  Major loops: {data['M_major'].shape}")
    print(f"  FORC       : {data['M_forc'].shape}  H_common: {data['H_common'].shape}")
    print(f"  Rho        : {data['rho'].shape}")
    print(f"  Minor loops: {data['M_minor'].shape}")
    print(f"  Minor meta : {data['minor_meta'].shape}\n")

    return data


# ─────────────────────────────────────────────
#  METRICI 
# ─────────────────────────────────────────────

def compute_metrics(y_true, y_pred):
   
    y_true = np.atleast_2d(y_true)
    y_pred = np.atleast_2d(y_pred)

    if y_true.shape[1] == 1:
        
        r2 = float(r2_score(y_true.ravel(), y_pred.ravel()))
        r2_med = r2  # identic pt scalar
    else:
        r2_per = []
        for i in range(len(y_true)):
            var = np.var(y_true[i])
            if var < 1e-6:
                mse = np.mean((y_true[i] - y_pred[i]) ** 2)
                r2_per.append(1.0 if mse < 1e-4 else 0.0)
            else:
                r2_per.append(r2_score(y_true[i], y_pred[i]))
        r2     = float(np.mean(r2_per))
        r2_med = float(np.median(r2_per))

    rmse  = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae   = float(mean_absolute_error(y_true, y_pred))
    max_e = float(np.max(np.abs(y_true - y_pred)))
    return {'R2': r2, 'R2_med': r2_med, 'RMSE': rmse,
            'MAE': mae, 'MaxErr': max_e}


# ─────────────────────────────────────────────
#  MODELE
# ─────────────────────────────────────────────

def get_models():
    return {
        'Ridge':       Ridge(alpha=1.0),
        'SVR':         SVR(kernel='rbf', C=10, gamma='scale', epsilon=0.01),
        'ExtraTrees':  ExtraTreesRegressor(
                           n_estimators=200, random_state=SEED, n_jobs=-1),
        'MLP':         MLPRegressor(
                           hidden_layer_sizes=(256, 128, 64),
                           activation='relu', max_iter=500,
                           early_stopping=True, random_state=SEED),
    }


def wrap_multioutput(models):
    return {
        name: MultiOutputRegressor(m, n_jobs=-1) if name == 'SVR' else m
        for name, m in models.items()
    }


# ─────────────────────────────────────────────
#  PCA DINAMIC
# ─────────────────────────────────────────────

def fit_dynamic_pca(y_train, variance_target=PCA_VAR):
    pca_full = PCA(random_state=SEED)
    pca_full.fit(y_train)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = int(np.searchsorted(cum_var, variance_target) + 1)
    n_comp = min(n_comp, min(y_train.shape) - 1, 50)
    pca = PCA(n_components=n_comp, random_state=SEED)
    pca.fit(y_train)
    return pca, n_comp, np.sum(pca.explained_variance_ratio_) * 100


# ─────────────────────────────────────────────
#  TRAINING GENERIC
# ─────────────────────────────────────────────

def train_scenario(X, y, scenario_name):
    print(f"\n{'═'*70}")
    print(f"  {scenario_name}")
    print(f"  Input: {X.shape}  Output: {y.shape}")
    print(f"{'═'*70}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED)

    
    if y_train.shape[1] <= 5:
        pca = None
        y_train_for_scale = y_train
        y_test_for_scale  = y_test
        print(f"  Output dim={y_train.shape[1]} — fara PCA\n")
    else:
        pca, n_comp, var_exp = fit_dynamic_pca(y_train)
        y_train_for_scale = pca.transform(y_train)
        y_test_for_scale  = pca.transform(y_test)
        print(f"  PCA: {n_comp} componente → {var_exp:.1f}% varianta\n")

    scX = StandardScaler()
    scY = StandardScaler()
    X_train_s = scX.fit_transform(X_train)
    X_test_s  = scX.transform(X_test)
    y_train_s = scY.fit_transform(y_train_for_scale)

    models  = wrap_multioutput(get_models())
    results = {}
    preds   = {}

    print(f"  {'Model':<14} {'R²':>7} {'R²_med':>8} {'RMSE':>8} "
          f"{'MAE':>8} {'MaxErr':>8} {'Time':>6}")
    print(f"  {'─'*62}")

    for name, model in models.items():
        t0 = time.time()

        model.fit(X_train_s, y_train_s)
        y_pred_s   = model.predict(X_test_s)
        y_pred_scaled = scY.inverse_transform(
            y_pred_s.reshape(-1, y_train_s.shape[1]))

        if pca is not None:
            y_pred = pca.inverse_transform(y_pred_scaled)
        else:
            y_pred = y_pred_scaled

        m = compute_metrics(y_test, y_pred)
        m['time'] = round(time.time() - t0, 2)
        results[name] = m
        preds[name]   = (y_test, y_pred)

        print(f"  {name:<14} {m['R2']:>7.4f} {m['R2_med']:>8.4f} "
              f"{m['RMSE']:>8.4f} {m['MAE']:>8.4f} "
              f"{m['MaxErr']:>8.4f} {m['time']:>5}s")

    best = max(results, key=lambda k: results[k]['R2_med'])
    print(f"\n  ★ Best: {best} (R²_med={results[best]['R2_med']:.4f})")

    return results, preds


# ─────────────────────────────────────────────
#  PREPARARE DATE PER SCENARIU
# ─────────────────────────────────────────────

def prepare_S1(data):
    
    X = data['meta'][['hc_median', 'sigma_log_hc', 'sigma_hi']].values
    return X, data['M_major']


def prepare_S2(data):
   
    X = data['meta'][['Hc', 'Mr', 'Ms', 'area', 'squareness']].values
    return X, data['M_major']


def prepare_S3(data):
   
    meta    = data['meta']
    M_forc  = data['M_forc']     
    Hr      = data['Hr']        
    H_common = data['H_common'] 
    n_mat, n_Hr, n_pts = M_forc.shape

   
    n_out = 100

    X_list = []
    y_list = []
    n_skipped_flat  = 0
    n_skipped_nan   = 0

    for i in range(n_mat):
        params = meta.iloc[i][['hc_median', 'sigma_log_hc', 'sigma_hi']].values
        for k in range(n_Hr):
            M_curve = M_forc[i, k]
            Hr_val  = Hr[i, k]

            
            valid_mask = ~np.isnan(M_curve)
            valid_idx  = np.where(valid_mask)[0]

            
            if len(valid_idx) < n_pts * FORC_MIN_VALID_FRAC:
                n_skipped_nan += 1
                continue

            
            M_valid = M_curve[valid_mask]
            H_valid = H_common[valid_mask]

            
            amplitude = np.ptp(M_valid)
            if amplitude < FORC_MIN_AMPLITUDE:
                n_skipped_flat += 1
                continue

            
            H_resample = np.linspace(H_valid[0], H_valid[-1], n_out)
            M_resample = np.interp(H_resample, H_valid, M_valid)

            X_list.append(np.append(params, Hr_val))
            y_list.append(M_resample)

    X = np.array(X_list)
    y = np.array(y_list)
    print(f"  S3 pregatit: {X.shape[0]} samples "
          f"(filtrate: {n_skipped_flat} plate, {n_skipped_nan} NaN)")
    return X, y


def prepare_S4(data):
    """S4: params → distributia FORC ρ. NaN → 0."""
    meta = data['meta']
    rho  = data['rho'].copy()
    rho[np.isnan(rho)] = 0.0
    X = meta[['hc_median', 'sigma_log_hc', 'sigma_hi']].values
    return X, rho.reshape(len(rho), -1)


def prepare_S5(data):
   
    meta       = data['meta']
    minor_meta = data['minor_meta']
    M_minor    = data['M_minor']
    H_minor    = data['H_minor']
    n_mat, n_minor, n_total = M_minor.shape
    n_half = n_total // 2

   
    n_resample = 50 
    H_norm_grid = np.linspace(0, 1, n_resample)

    X_list = []
    y_list = []
    H_list = []

    for i in range(n_mat):
        params = meta.iloc[i][['hc_median', 'sigma_log_hc', 'sigma_hi']].values
        mat_loops = minor_meta[minor_meta['material_id'] == i]

        for k in range(n_minor):
            loop_info = mat_loops.iloc[k]
            H_rev1 = loop_info['H_rev1']
            H_rev2 = loop_info['H_rev2']
            amplitude = H_rev2 - H_rev1

            if amplitude < 0.05:
                continue  

            
            H_asc  = H_minor[i, k, :n_half]
            M_asc  = M_minor[i, k, :n_half]
            H_desc = H_minor[i, k, n_half:]
            M_desc = M_minor[i, k, n_half:]

            
            H_asc_norm  = (H_asc - H_rev1) / amplitude
            H_desc_norm = (H_desc - H_rev1) / amplitude

           
            M_asc_resamp  = np.interp(H_norm_grid, H_asc_norm, M_asc)
           
            sort_idx = np.argsort(H_desc_norm)
            M_desc_resamp = np.interp(H_norm_grid,
                                       H_desc_norm[sort_idx],
                                       M_desc[sort_idx])

            
            M_combined = np.concatenate([M_asc_resamp, M_desc_resamp])

            features = np.append(params, [H_rev1, H_rev2])
            X_list.append(features)
            y_list.append(M_combined)
            H_list.append(H_minor[i, k])

    X = np.array(X_list)
    y = np.array(y_list)
    H = np.array(H_list)
    print(f"  S5 pregatit: {X.shape[0]} samples "
          f"({n_mat} materiale × {n_minor} loops)")
    print(f"  Output: {y.shape[1]} valori "
          f"({n_resample} asc + {n_resample} desc, H normalizat)")
    return X, y, H


def prepare_S5_pointwise(data):
    
    meta       = data['meta']
    minor_meta = data['minor_meta']
    M_minor    = data['M_minor']
    H_minor    = data['H_minor']
    n_mat, n_minor, n_total = M_minor.shape
    n_half = n_total // 2

    X_list = []
    y_list = []

    for i in range(n_mat):
        params = meta.iloc[i][['hc_median', 'sigma_log_hc', 'sigma_hi']].values
        mat_loops = minor_meta[minor_meta['material_id'] == i]

        for k in range(n_minor):
            loop_info = mat_loops.iloc[k]
            H_rev1 = loop_info['H_rev1']
            H_rev2 = loop_info['H_rev2']
            amplitude = H_rev2 - H_rev1
            if amplitude < 0.05:
                continue

            H_loop = H_minor[i, k]
            M_loop = M_minor[i, k]

            
            step = max(1, n_half // 20) 

            
            for j in range(0, n_half, step):
                H_norm = (H_loop[j] - H_rev1) / amplitude
                X_list.append(np.append(params,
                    [H_rev1, H_rev2, H_norm, 0.0])) 
                y_list.append(M_loop[j])

            
            for j in range(n_half, n_total, step):
                H_norm = (H_loop[j] - H_rev1) / amplitude
                X_list.append(np.append(params,
                    [H_rev1, H_rev2, H_norm, 1.0]))  
                y_list.append(M_loop[j])

    X = np.array(X_list)
    y = np.array(y_list).reshape(-1, 1)
    print(f"  S5-point pregatit: {X.shape[0]} samples (punct cu punct)")
    return X, y


# ─────────────────────────────────────────────
#  VIZUALIZARI 
# ─────────────────────────────────────────────

def plot_scenario_comparison(all_results, out_dir):
    
    scenarios = list(all_results.keys())
    model_names = list(all_results[scenarios[0]].keys())

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor('#0d1117')

    colors = ['#00d4ff', '#ff6b6b', '#7fff00', '#ffaa00', '#cc77ff']
    x = np.arange(len(model_names))
    n_sc = len(scenarios)
    w = 0.8 / n_sc

    for ax_idx, metric in enumerate(['R2_med', 'RMSE', 'MAE']):
        ax = axes[ax_idx]
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#8b949e')
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363d')

        for sc_idx, sc_name in enumerate(scenarios):
            vals = [all_results[sc_name].get(m, {}).get(metric, 0)
                    for m in model_names]
            offset = (sc_idx - n_sc / 2 + 0.5) * w
            ax.bar(x + offset, vals, w, label=sc_name,
                   color=colors[sc_idx % len(colors)], alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels(model_names, color='#8b949e', fontsize=9)
        label = 'R² Median' if metric == 'R2_med' else metric
        ax.set_title(label, color='#e6edf3', fontsize=11)
        ax.legend(facecolor='#21262d', labelcolor='#e6edf3', fontsize=7)
        ax.grid(True, alpha=0.12, axis='y')

    fig.suptitle('Comparatie toate scenariile — FORC + Minor Loops',
                 color='#e6edf3', fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/figures/comparatie_scenarii.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ {path}")


def plot_best_curves(all_preds, all_results, data, out_dir,
                      X_test_S3=None, n_show=5):
   
    H_common = data['H_common']
    H_major  = data['H_major'][0]
    n_pts_major = data['H_major'].shape[1] // 2

    to_plot = []

   
    for sc in ['S1', 'S2']:
        if sc not in all_preds:
            continue
        best = max(all_results[sc], key=lambda k: all_results[sc][k]['R2_med'])
        y_true, y_pred = all_preds[sc][best]
        r2_med = all_results[sc][best]['R2_med']
        to_plot.append((sc, best, y_true, y_pred, r2_med, 'major', None))

    
    if 'S3' in all_preds and X_test_S3 is not None:
        best = max(all_results['S3'], key=lambda k: all_results['S3'][k]['R2_med'])
        y_true, y_pred = all_preds['S3'][best]
        r2_med = all_results['S3'][best]['R2_med']
        to_plot.append((sc, best, y_true, y_pred, r2_med, 'forc', X_test_S3))

   
    if 'S5' in all_preds:
        best = max(all_results['S5'], key=lambda k: all_results['S5'][k]['R2_med'])
        y_true, y_pred = all_preds['S5'][best]
        r2_med = all_results['S5'][best]['R2_med']
        to_plot.append(('S5', best, y_true, y_pred, r2_med, 'minor', None))

    n_sc = len(to_plot)
    if n_sc == 0:
        return

    fig, axes = plt.subplots(n_sc, n_show, figsize=(4 * n_show, 3.5 * n_sc),
                              squeeze=False)
    fig.patch.set_facecolor('#0d1117')
    colors_sc = {'S1': '#00d4ff', 'S2': '#ff6b6b', 'S3': '#7fff00',
                 'S4': '#ffaa00', 'S5': '#cc77ff'}

    for row, (sc_name, model_name, y_true, y_pred, r2_med, typ, extra) in \
            enumerate(to_plot):
        color = colors_sc.get(sc_name, '#00d4ff')

        for col in range(min(n_show, len(y_true))):
            ax = axes[row, col]
            ax.set_facecolor('#161b22')
            for sp in ax.spines.values():
                sp.set_edgecolor('#30363d')
            ax.tick_params(colors='#8b949e', labelsize=6)

            r2_s = r2_score(y_true[col], y_pred[col]) if np.var(y_true[col]) > 1e-6 else 1.0

            if typ == 'major':
                ax.plot(H_major[:n_pts_major], y_true[col][:n_pts_major],
                        color='white', lw=1.3, alpha=0.8)
                ax.plot(H_major[n_pts_major:], y_true[col][n_pts_major:],
                        color='white', lw=1.3, alpha=0.8, ls='--')
                ax.plot(H_major[:n_pts_major], y_pred[col][:n_pts_major],
                        color=color, lw=1.3, alpha=0.9)
                ax.plot(H_major[n_pts_major:], y_pred[col][n_pts_major:],
                        color=color, lw=1.3, alpha=0.9, ls='--')
                ax.set_xlabel('H', color='#8b949e', fontsize=6)

            elif typ == 'forc':
               
                n_out = y_true.shape[1]
                Hr_val = extra[col, -1] if extra is not None else -2.0
                H_sat  = H_common[-1]
                H_forc = np.linspace(Hr_val, H_sat, n_out)

                ax.plot(H_forc, y_true[col], color='white', lw=1.3, alpha=0.8,
                        label='Real')
                ax.plot(H_forc, y_pred[col], color=color, lw=1.3, alpha=0.9,
                        label='Prezis')
                ax.set_xlabel('H', color='#8b949e', fontsize=6)
                if col == 0:
                    ax.legend(facecolor='#21262d', labelcolor='#e6edf3',
                              fontsize=5)

            elif typ == 'minor':
               
                n_half = y_true.shape[1] // 2
                H_norm = np.linspace(0, 1, n_half)

                
                ax.plot(H_norm, y_true[col][:n_half],
                        color='white', lw=1.3, alpha=0.8)
                ax.plot(H_norm, y_pred[col][:n_half],
                        color=color, lw=1.3, alpha=0.9)

                
                ax.plot(H_norm, y_true[col][n_half:],
                        color='white', lw=1.3, alpha=0.8, ls='--')
                ax.plot(H_norm, y_pred[col][n_half:],
                        color=color, lw=1.3, alpha=0.9, ls='--')

                ax.set_xlabel('H norm [0,1]', color='#8b949e', fontsize=6)

            ax.set_title(f'R²={r2_s:.3f}', color='#e6edf3', fontsize=7)
            ax.grid(True, alpha=0.08)

            if col == 0:
                ax.set_ylabel(f'{sc_name}: {model_name}\nR²_med={r2_med:.3f}',
                              color='#e6edf3', fontsize=7)

    fig.suptitle('Curbe Real (alb) vs Prezis (colorat)\nCel mai bun model per scenariu',
                 color='#e6edf3', fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/figures/curbe_best_per_scenario.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ {path}")


def plot_forc_rho_comparison(all_preds, all_results, data, out_dir, n_show=4):
   
    if 'S4' not in all_preds:
        return

    best = max(all_results['S4'], key=lambda k: all_results['S4'][k]['R2_med'])
    y_true, y_pred = all_preds['S4'][best]

    rho_shape = data['rho'].shape[1:]
    H_common = data['H_common']
    Hr = data['Hr'][0]

    fig, axes = plt.subplots(2, n_show, figsize=(5 * n_show, 8))
    fig.patch.set_facecolor('#0d1117')

    for col in range(min(n_show, len(y_true))):
        rho_real = y_true[col].reshape(rho_shape)
        rho_pred = y_pred[col].reshape(rho_shape)

        rho_abs = np.abs(rho_real[~np.isnan(rho_real)]) if np.any(~np.isnan(rho_real)) else np.array([1.0])
        vmax = max(np.percentile(rho_abs, 98) if len(rho_abs) > 0 else 1.0, 1e-10)

        for row_idx, (rho_data, title) in enumerate([
            (rho_real, 'Real'), (rho_pred, 'Prezis')]):
            ax = axes[row_idx, col]
            ax.set_facecolor('#161b22')
            for sp in ax.spines.values():
                sp.set_edgecolor('#30363d')
            ax.tick_params(colors='#8b949e', labelsize=7)

            im = ax.imshow(rho_data, aspect='auto', cmap='RdBu_r',
                           vmin=-vmax, vmax=vmax,
                           extent=[H_common[0], H_common[-1], Hr[-1], Hr[0]],
                           interpolation='bilinear')
            ax.set_xlabel('H', color='#8b949e', fontsize=7)

            r2_s = r2_score(y_true[col], y_pred[col]) if row_idx == 1 else 0
            if row_idx == 0:
                ax.set_title(f'Sample {col}', color='#e6edf3', fontsize=8)
            else:
                ax.set_title(f'R²={r2_s:.3f}', color='#e6edf3', fontsize=8)
            if col == 0:
                ax.set_ylabel(f'{title}\nH_r', color='#e6edf3', fontsize=8)

    fig.suptitle(f'S4: Distributia FORC ρ(H, H_r) — Real vs Prezis\n'
                 f'Model: {best}  R²_med={all_results["S4"][best]["R2_med"]:.4f}',
                 color='#e6edf3', fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/figures/forc_rho_comparison.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ {path}")


# ─────────────────────────────────────────────
#  SUMMARY
# ─────────────────────────────────────────────

def print_summary(all_results):
    print(f"\n{'═'*80}")
    print(f"  REZUMAT FINAL — FORC + Minor Loops ML")
    print(f"  ★ = cel mai bun pe R² median")
    print(f"{'═'*80}")

    for sc_name, results in all_results.items():
        print(f"\n  {sc_name}:")
        print(f"  {'Model':<14} {'R²':>7} {'R²_med':>8} {'RMSE':>8} "
              f"{'MAE':>8} {'Time':>6}")
        print(f"  {'─'*52}")
        for name, m in results.items():
            print(f"  {name:<14} {m['R2']:>7.4f} {m['R2_med']:>8.4f} "
                  f"{m['RMSE']:>8.4f} {m['MAE']:>8.4f} "
                  f"{m.get('time', 0):>5}s")
        best = max(results, key=lambda k: results[k]['R2_med'])
        print(f"  ★ {best} (R²_med={results[best]['R2_med']:.4f})")

    print(f"\n{'═'*80}\n")


def save_results(all_results, out_dir):
    rows = []
    for sc_name, results in all_results.items():
        for model_name, m in results.items():
            rows.append({'scenario': sc_name, 'model': model_name, **m})
    df = pd.DataFrame(rows)
    df.to_csv(f'{out_dir}/rezultate_forc_ml.csv', index=False)
    print(f"  ✓ {out_dir}/rezultate_forc_ml.csv")

    with open(f'{out_dir}/rezultate_forc_ml.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"  ✓ {out_dir}/rezultate_forc_ml.json")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':

    
    data = load_forc_dataset(DATASET_DIR)

    all_results = {}
    all_preds   = {}

   
    X1, y1 = prepare_S1(data)
    r1, p1 = train_scenario(X1, y1, 'S1: Parametri → Curba Majora')
    all_results['S1'] = r1
    all_preds['S1']   = p1

   
    X2, y2 = prepare_S2(data)
    r2, p2 = train_scenario(X2, y2, 'S2: Proprietati → Curba Majora')
    all_results['S2'] = r2
    all_preds['S2']   = p2

    
    X3, y3 = prepare_S3(data)
    r3, p3 = train_scenario(X3, y3, 'S3: (Params, H_r) → Curba FORC (filtrat)')
    all_results['S3'] = r3
    all_preds['S3']   = p3

  
    _, X3_test, _, _ = train_test_split(X3, y3, test_size=TEST_SIZE,
                                         random_state=SEED)

    
    X4, y4 = prepare_S4(data)
    r4, p4 = train_scenario(X4, y4, 'S4: Params → Distributia FORC ρ')
    all_results['S4'] = r4
    all_preds['S4']   = p4

    
    X5, y5, H5 = prepare_S5(data)
    r5, p5 = train_scenario(X5, y5,
        'S5: (Params, Hrev) → Minor Loop (H normalizat)')
    all_results['S5'] = r5
    all_preds['S5']   = p5

   
    _, X3_test, _, _ = train_test_split(X3, y3, test_size=TEST_SIZE,
                                         random_state=SEED)

   
    print(f"\n{'═'*70}")
    print(f"  Generare grafice...")
    print(f"{'═'*70}")
    plot_scenario_comparison(all_results, OUT_DIR)
    plot_best_curves(all_preds, all_results, data, OUT_DIR,
                      X_test_S3=X3_test)
    plot_forc_rho_comparison(all_preds, all_results, data, OUT_DIR)

    
    print(f"\n  Salvare rezultate...")
    save_results(all_results, OUT_DIR)

    
    print_summary(all_results)

    print(f"  Fisierele sunt in: {OUT_DIR}/")
