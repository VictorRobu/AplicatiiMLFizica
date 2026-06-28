

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import json
import time
import sys


_trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))


# ─────────────────────────────────────────────
#  MODEL
# ─────────────────────────────────────────────

class PreisachModel:
    def __init__(self, n_hc=600, n_hi=500,
                 hc_max=2.0, hi_max=1.0,
                 hc_median=0.3, sigma_log_hc=0.5,
                 sigma_hi=0.3):
        self.mu_log_hc = np.log(hc_median)
        self.hc = np.linspace(1e-4, hc_max, n_hc)
        self.hi = np.linspace(-hi_max, hi_max, n_hi)
        self.hc_grid, self.hi_grid = np.meshgrid(self.hc, self.hi)
        self.alpha = self.hi_grid + self.hc_grid
        self.beta  = self.hi_grid - self.hc_grid
        self.state = -np.ones_like(self.alpha)
        self.weight = self._distribution(sigma_log_hc, sigma_hi)
        self.weight /= np.sum(self.weight)

    def _lognormal_hc(self, sigma):
        hc = self.hc_grid
        mu = self.mu_log_hc
        return (1 / (hc * sigma * np.sqrt(2 * np.pi))) * \
               np.exp(-(np.log(hc) - mu)**2 / (2 * sigma**2))

    def _gaussian_hi(self, sigma):
        return np.exp(-(self.hi_grid**2) / (2 * sigma**2))

    def _distribution(self, sigma_log_hc, sigma_hi):
        return self._lognormal_hc(sigma_log_hc) * self._gaussian_hi(sigma_hi)

    def reset(self):
        self.state[:] = -1

    def saturate_positive(self):
        
        self.state[:] = 1

    def update(self, H):
        self.state[H >= self.alpha] = 1
        self.state[H <= self.beta]  = -1

    def magnetization(self):
        return np.sum(self.state * self.weight)

    def simulate(self, H_sequence):
        M = []
        for H in H_sequence:
            self.update(H)
            M.append(self.magnetization())
        return np.array(M)


# ─────────────────────────────────────────────
#  PROGRESS BAR
# ─────────────────────────────────────────────

def print_progress(current, total, t_start, label='Material', bar_width=35):
    elapsed  = time.time() - t_start
    fraction = current / total
    filled   = int(bar_width * fraction)
    bar      = '█' * filled + '░' * (bar_width - filled)
    pct      = fraction * 100
    if current > 0:
        eta_sec = (elapsed / current) * (total - current)
        eta_str = (f"{eta_sec:.0f}s" if eta_sec < 60
                   else f"{eta_sec/60:.1f}min" if eta_sec < 3600
                   else f"{eta_sec/3600:.1f}h")
        elapsed_str = f"{elapsed:.1f}s" if elapsed < 60 else f"{elapsed/60:.1f}min"
    else:
        eta_str = "..."; elapsed_str = "0s"
    sys.stdout.write(
        f"\r  {label} {current:4d}/{total}  [{bar}]  {pct:5.1f}%"
        f"  Elapsed: {elapsed_str}  ETA: {eta_str}   "
    )
    sys.stdout.flush()
    if current == total:
        print()


# ─────────────────────────────────────────────
#  PHYSICAL PROPERTIES
# ─────────────────────────────────────────────

def _interp_zero_crossing(x, y):
    
    sign_changes = np.where(np.diff(np.sign(y)))[0]
    if len(sign_changes) == 0:
        return x[np.argmin(np.abs(y))]
    i = sign_changes[0]
    dx = x[i + 1] - x[i]
    dy = y[i + 1] - y[i]
    if abs(dy) < 1e-15:
        return x[i]
    return x[i] - y[i] * dx / dy


def compute_properties(H, M, n_points):
    
    H_up,   M_up   = H[:n_points], M[:n_points]
    H_down, M_down = H[n_points:], M[n_points:]

    Hc_up   = abs(_interp_zero_crossing(H_up, M_up))
    Hc_down = abs(_interp_zero_crossing(H_down, M_down))
    Hc      = float((Hc_up + Hc_down) / 2)
    Mr      = float(abs(_interp_zero_crossing(M_down, H_down)))
    Ms      = float(abs(M[n_points - 1]))
    area    = float(abs(_trapz(M_up, H_up) - _trapz(M_down, H_down)))
    squareness = Mr / Ms if Ms > 1e-10 else 0.0

    return {'Hc': Hc, 'Mr': Mr, 'Ms': Ms,
            'area': area, 'squareness': squareness}


# ─────────────────────────────────────────────
#  FORC GENERATION
# ─────────────────────────────────────────────

def generate_forc_curves(model, H_sat, n_Hr=50, n_points_forc=200):
   
    Hr_vals = np.linspace(H_sat * 0.95, -H_sat, n_Hr)
    H_common = np.linspace(-H_sat, H_sat, n_points_forc)

    M_forc = np.full((n_Hr, n_points_forc), np.nan)

    for k, Hr in enumerate(Hr_vals):
        
        model.saturate_positive()

      
        n_prep = max(50, n_points_forc // 2)
        H_prep = np.linspace(H_sat, Hr, n_prep)
        model.simulate(H_prep)

        
        n_measure = max(20, int(n_points_forc * (H_sat - Hr) / (2 * H_sat)))
        H_measure = np.linspace(Hr, H_sat, n_measure)
        M_measure = model.simulate(H_measure)

       
        valid_mask = H_common >= Hr - 1e-10
        M_forc[k, valid_mask] = np.interp(
            H_common[valid_mask], H_measure, M_measure)

    return Hr_vals, H_common, M_forc


def compute_forc_distribution(Hr_vals, H_common, M_forc):
    
    n_Hr = len(Hr_vals)
    n_pts = len(H_common)

    
    dH = np.diff(H_common)
    dH[dH == 0] = 1e-10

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
#  MINOR LOOPS GENERATION
# ─────────────────────────────────────────────

def generate_minor_loops(model, H_sat, n_minor=10, n_points_minor=100,
                          rng=None):
   
    if rng is None:
        rng = np.random.default_rng(42)

    H_minor = np.zeros((n_minor, 2 * n_points_minor))
    M_minor = np.zeros((n_minor, 2 * n_points_minor))
    minor_meta = []

    for k in range(n_minor):
        
        if k < n_minor // 2:
            
            H_a = rng.uniform(0.2 * H_sat, 0.9 * H_sat)
            H_rev1 = -H_a
            H_rev2 = +H_a
            tip = 'symmetric'
        else:
           
            H_rev1 = rng.uniform(-0.95 * H_sat, 0.0)
            H_rev2 = rng.uniform(0.0, 0.95 * H_sat)
            tip = 'asymmetric'

       
        model.reset()
        H_warmup = np.linspace(-H_sat, H_sat, 100)
        model.simulate(H_warmup)

        H_to_rev1 = np.linspace(H_sat, H_rev1, 100)
        model.simulate(H_to_rev1)

        
        H_up = np.linspace(H_rev1, H_rev2, n_points_minor)
        M_up = model.simulate(H_up)

       
        H_down = np.linspace(H_rev2, H_rev1, n_points_minor)
        M_down = model.simulate(H_down)

        H_minor[k] = np.concatenate([H_up, H_down])
        M_minor[k] = np.concatenate([M_up, M_down])

        minor_meta.append({
            'loop_id':  k,
            'H_rev1':   round(float(H_rev1), 6),
            'H_rev2':   round(float(H_rev2), 6),
            'amplitude': round(float(H_rev2 - H_rev1), 6),
            'type':     tip,
        })

    return H_minor, M_minor, minor_meta



def generate_forc_dataset(
    n_materials:     int   = 100,
    n_points:        int   = 200,    
    n_Hr:            int   = 50,     
    n_points_forc:   int   = 200,    
    n_minor:         int   = 10,    
    n_points_minor:  int   = 100,    
    n_hc:            int   = 200,    
    n_hi:            int   = 150,
    hc_max:          float = 2.0,
    hi_max:          float = 1.0,
    out_dir:         str   = 'forc_dataset',
    seed:            int   = 42,
):
   
    for subdir in ['major_loops', 'forc', 'minor_loops', 'figures']:
        os.makedirs(f'{out_dir}/{subdir}', exist_ok=True)

    rng = np.random.default_rng(seed=seed)
    H_sat = hc_max

    
    hc_median_vals    = rng.uniform(0.1,  1.5, n_materials)
    sigma_log_hc_vals = rng.uniform(0.1,  0.5, n_materials)
    sigma_hi_vals     = rng.uniform(0.1,  0.5, n_materials)

   
    H_major_all = np.zeros((n_materials, 2 * n_points))
    M_major_all = np.zeros((n_materials, 2 * n_points))
    M_forc_all  = np.full((n_materials, n_Hr, n_points_forc), np.nan)
    Hr_all      = np.zeros((n_materials, n_Hr))
    rho_all     = np.full((n_materials, n_Hr - 1, n_points_forc - 1), np.nan)
    H_forc_common = None  
    H_minor_all = np.zeros((n_materials, n_minor, 2 * n_points_minor))
    M_minor_all = np.zeros((n_materials, n_minor, 2 * n_points_minor))

    materials_meta = []
    all_minor_meta = []

    
    H_up_major   = np.linspace(-H_sat, H_sat, n_points)
    H_down_major = np.linspace( H_sat, -H_sat, n_points)
    H_major_fixed = np.concatenate([H_up_major, H_down_major])

    print(f"\n{'═'*70}")
    print(f"  PREISACH FORC + MINOR LOOPS DATASET")
    print(f"  Materiale    : {n_materials}")
    print(f"  Ciclu major  : {2*n_points} puncte")
    print(f"  FORC         : {n_Hr} curbe × {n_points_forc} puncte")
    print(f"  Minor loops  : {n_minor} per material × {2*n_points_minor} puncte")
    print(f"  Grid Preisach: {n_hc} × {n_hi}")
    print(f"  H_sat        : {H_sat}")
    print(f"  Output       : {out_dir}/")
    print(f"{'═'*70}\n")

    t_start = time.time()

    for i in range(n_materials):
        hc_med    = hc_median_vals[i]
        sig_lhc   = sigma_log_hc_vals[i]
        sig_hi    = sigma_hi_vals[i]

        
        model = PreisachModel(
            n_hc=n_hc, n_hi=n_hi,
            hc_max=hc_max, hi_max=hi_max,
            hc_median=hc_med,
            sigma_log_hc=sig_lhc,
            sigma_hi=sig_hi
        )

       
        model.reset()
        M_major = model.simulate(H_major_fixed)
        H_major_all[i] = H_major_fixed
        M_major_all[i] = M_major
        props = compute_properties(H_major_fixed, M_major, n_points)

       
        Hr_vals, H_common, M_forc = generate_forc_curves(
            model, H_sat, n_Hr=n_Hr, n_points_forc=n_points_forc)
        if H_forc_common is None:
            H_forc_common = H_common  
        M_forc_all[i] = M_forc
        Hr_all[i]     = Hr_vals

        rho = compute_forc_distribution(Hr_vals, H_common, M_forc)
        rho_all[i] = rho

        
        H_minor, M_minor, minor_meta = generate_minor_loops(
            model, H_sat, n_minor=n_minor,
            n_points_minor=n_points_minor, rng=rng)
        H_minor_all[i] = H_minor
        M_minor_all[i] = M_minor

        for mm in minor_meta:
            mm['material_id'] = i
        all_minor_meta.extend(minor_meta)

       
        materials_meta.append({
            'material_id':  i,
            'hc_median':    round(hc_med,  6),
            'sigma_log_hc': round(sig_lhc, 6),
            'sigma_hi':     round(sig_hi,  6),
            **{k: round(v, 6) for k, v in props.items()}
        })

        print_progress(i + 1, n_materials, t_start)

  
    elapsed = time.time() - t_start

  
    np.save(f'{out_dir}/major_loops/H_major.npy', H_major_all)
    np.save(f'{out_dir}/major_loops/M_major.npy', M_major_all)

    df_mat = pd.DataFrame(materials_meta)
    df_mat.to_csv(f'{out_dir}/materials_metadata.csv', index=False)

    df_props = df_mat[['material_id', 'Hc', 'Mr', 'Ms', 'area', 'squareness']]
    df_props.to_csv(f'{out_dir}/major_loops/properties.csv', index=False)

    
    np.save(f'{out_dir}/forc/H_forc_common.npy', H_forc_common)
    np.save(f'{out_dir}/forc/M_forc.npy', M_forc_all)
    np.save(f'{out_dir}/forc/Hr_values.npy', Hr_all)
    np.save(f'{out_dir}/forc/forc_distribution.npy', rho_all)

    
    np.save(f'{out_dir}/minor_loops/H_minor.npy', H_minor_all)
    np.save(f'{out_dir}/minor_loops/M_minor.npy', M_minor_all)
    pd.DataFrame(all_minor_meta).to_csv(
        f'{out_dir}/minor_loops/minor_metadata.csv', index=False)

   
    config = {
        'version':          'forc_minor_v1',
        'model':            'Lognormal(Hc) x Gaussian(Hi)',
        'n_materials':       n_materials,
        'n_points_major':    n_points,
        'n_Hr':              n_Hr,
        'n_points_forc':     n_points_forc,
        'n_minor':           n_minor,
        'n_points_minor':    n_points_minor,
        'n_hc':              n_hc,
        'n_hi':              n_hi,
        'hc_max':            hc_max,
        'hi_max':            hi_max,
        'H_sat':             H_sat,
        'seed':              seed,
        'parameter_ranges': {
            'hc_median':    [0.1, 1.5],
            'sigma_log_hc': [0.1, 0.5],
            'sigma_hi':     [0.1, 0.5],
        },
        'shapes': {
            'H_major':      list(H_major_all.shape),
            'M_major':      list(M_major_all.shape),
            'H_forc_common':list(H_forc_common.shape),
            'M_forc':       list(M_forc_all.shape),
            'Hr':           list(Hr_all.shape),
            'rho':          list(rho_all.shape),
            'H_minor':      list(H_minor_all.shape),
            'M_minor':      list(M_minor_all.shape),
        },
        'generation_time_seconds': round(elapsed, 2),
    }
    with open(f'{out_dir}/config.json', 'w') as f:
        json.dump(config, f, indent=2)

    print(f"\n{'─'*70}")
    print(f"  ✓ Gata! Timp total: {elapsed:.1f}s ({elapsed/60:.1f} minute)")
    print(f"  ✓ Major loops : {H_major_all.shape}")
    print(f"  ✓ FORC        : M={M_forc_all.shape}  H_common={H_forc_common.shape}  rho={rho_all.shape}")
    print(f"  ✓ Minor loops : {H_minor_all.shape}")
    print(f"  ✓ Materials   : {len(df_mat)}")
    print(f"{'─'*70}\n")

    return {
        'H_major': H_major_all,     'M_major': M_major_all,
        'H_forc_common': H_forc_common, 'M_forc': M_forc_all,
        'Hr':      Hr_all,          'rho':     rho_all,
        'H_minor': H_minor_all,     'M_minor': M_minor_all,
        'meta':    df_mat,          'minor_meta': pd.DataFrame(all_minor_meta),
    }


# ─────────────────────────────────────────────
#  VIZUALIZARI
# ─────────────────────────────────────────────

def plot_forc_examples(data, out_dir, n_show=4):
  
    n_mat = len(data['H_major'])
    idx_list = np.linspace(0, n_mat - 1, n_show, dtype=int)
    H_common = data['H_forc_common']

    fig, axes = plt.subplots(2, n_show, figsize=(5 * n_show, 9))
    fig.patch.set_facecolor('#0d1117')

    cmap = plt.cm.coolwarm

    for col, idx in enumerate(idx_list):
        row_meta = data['meta'].iloc[idx]

       
        ax = axes[0, col]
        ax.set_facecolor('#161b22')
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363d')
        ax.tick_params(colors='#8b949e', labelsize=7)

        n_pts_major = data['H_major'].shape[1] // 2
        H_maj = data['H_major'][idx]
        M_maj = data['M_major'][idx]
        ax.plot(H_maj[:n_pts_major], M_maj[:n_pts_major],
                color='white', lw=2, alpha=0.5, label='Major')
        ax.plot(H_maj[n_pts_major:], M_maj[n_pts_major:],
                color='white', lw=2, alpha=0.5, ls='--')

        n_Hr = data['Hr'][idx].shape[0]
        colors_forc = cmap(np.linspace(0, 1, n_Hr))
        for k in range(n_Hr):
            
            M_k = data['M_forc'][idx, k]
            valid = ~np.isnan(M_k)
            if valid.any():
                ax.plot(H_common[valid], M_k[valid],
                        color=colors_forc[k], lw=0.8, alpha=0.7)

        ax.set_title(
            f"hc_med={row_meta['hc_median']:.2f}  "
            f"σ_lhc={row_meta['sigma_log_hc']:.2f}  "
            f"σ_hi={row_meta['sigma_hi']:.2f}",
            color='#e6edf3', fontsize=8)
        ax.set_xlabel('H', color='#8b949e', fontsize=8)
        ax.set_ylabel('M', color='#8b949e', fontsize=8)
        ax.grid(True, alpha=0.1)
        if col == 0:
            ax.legend(facecolor='#21262d', labelcolor='#e6edf3', fontsize=7)

       
        ax2 = axes[1, col]
        ax2.set_facecolor('#161b22')
        for sp in ax2.spines.values():
            sp.set_edgecolor('#30363d')
        ax2.tick_params(colors='#8b949e', labelsize=7)

        rho = data['rho'][idx]
        
        rho_abs = np.abs(rho[~np.isnan(rho)]) if np.any(~np.isnan(rho)) else np.array([1.0])
        vmax = np.percentile(rho_abs, 98) if len(rho_abs) > 0 else 1.0
        if vmax < 1e-10:
            vmax = 1.0

        
        im = ax2.imshow(rho, aspect='auto', cmap='RdBu_r',
                        vmin=-vmax, vmax=vmax,
                        extent=[H_common[0], H_common[-1],
                                data['Hr'][idx, -1], data['Hr'][idx, 0]],
                        interpolation='bilinear')
        ax2.set_xlabel('H', color='#8b949e', fontsize=8)
        ax2.set_ylabel('H_r', color='#8b949e', fontsize=8)
        ax2.set_title('ρ(H, H_r)', color='#e6edf3', fontsize=8)
        plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.suptitle('FORC — First Order Reversal Curves\n'
                 'Sus: curbe FORC + ciclu major  |  Jos: distributia FORC ρ(H, H_r)',
                 color='#e6edf3', fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/figures/forc_examples.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ {path}")


def plot_minor_examples(data, out_dir, n_show=4):
    
    n_mat = len(data['H_major'])
    idx_list = np.linspace(0, n_mat - 1, n_show, dtype=int)
    n_pts_major = data['H_major'].shape[1] // 2

    fig, axes = plt.subplots(1, n_show, figsize=(5 * n_show, 5))
    fig.patch.set_facecolor('#0d1117')
    if n_show == 1:
        axes = [axes]

    colors_minor = plt.cm.plasma(np.linspace(0.2, 0.9, data['M_minor'].shape[1]))

    for col, idx in enumerate(idx_list):
        ax = axes[col]
        ax.set_facecolor('#161b22')
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363d')
        ax.tick_params(colors='#8b949e', labelsize=7)

        row_meta = data['meta'].iloc[idx]

       
        H_maj = data['H_major'][idx]
        M_maj = data['M_major'][idx]
        ax.plot(H_maj[:n_pts_major], M_maj[:n_pts_major],
                color='white', lw=2, alpha=0.4)
        ax.plot(H_maj[n_pts_major:], M_maj[n_pts_major:],
                color='white', lw=2, alpha=0.4, ls='--')

        
        n_minor = data['M_minor'].shape[1]
        n_pts_m = data['M_minor'].shape[2] // 2
        for k in range(n_minor):
            H_m = data['H_minor'][idx, k]
            M_m = data['M_minor'][idx, k]
            ax.plot(H_m[:n_pts_m], M_m[:n_pts_m],
                    color=colors_minor[k], lw=1.2, alpha=0.8)
            ax.plot(H_m[n_pts_m:], M_m[n_pts_m:],
                    color=colors_minor[k], lw=1.2, alpha=0.8, ls='--')

        ax.set_title(
            f"hc_med={row_meta['hc_median']:.2f}  "
            f"σ_lhc={row_meta['sigma_log_hc']:.2f}  "
            f"σ_hi={row_meta['sigma_hi']:.2f}",
            color='#e6edf3', fontsize=8)
        ax.set_xlabel('H', color='#8b949e', fontsize=8)
        ax.set_ylabel('M', color='#8b949e', fontsize=8)
        ax.grid(True, alpha=0.1)
        ax.axhline(0, color='#444', lw=0.5)
        ax.axvline(0, color='#444', lw=0.5)

    handles = [
        plt.Line2D([0], [0], color='white', lw=2, alpha=0.5, label='Ciclu major'),
        plt.Line2D([0], [0], color=colors_minor[0], lw=1.5, label='Simetric'),
        plt.Line2D([0], [0], color=colors_minor[-1], lw=1.5, label='Asimetric'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=3,
               facecolor='#21262d', labelcolor='#e6edf3', fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('Cicluri Minore — Simetrice + Asimetrice\n'
                 'Suprapuse pe ciclul major (alb)',
                 color='#e6edf3', fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/figures/minor_examples.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ {path}")


def plot_forc_distribution_gallery(data, out_dir, n_show=6):
   
    n_mat = len(data['rho'])
    idx_list = np.linspace(0, n_mat - 1, n_show, dtype=int)
    H_common = data['H_forc_common']

    ncols = min(3, n_show)
    nrows = (n_show + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    fig.patch.set_facecolor('#0d1117')
    axes = np.atleast_2d(axes).flatten()

    for k, idx in enumerate(idx_list):
        ax = axes[k]
        ax.set_facecolor('#161b22')
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363d')
        ax.tick_params(colors='#8b949e', labelsize=7)

        row_meta = data['meta'].iloc[idx]
        rho = data['rho'][idx]
        rho_abs = np.abs(rho[~np.isnan(rho)]) if np.any(~np.isnan(rho)) else np.array([1.0])
        vmax = np.percentile(rho_abs, 98) if len(rho_abs) > 0 else 1.0
        if vmax < 1e-10:
            vmax = 1.0

        im = ax.imshow(rho, aspect='auto', cmap='RdBu_r',
                       vmin=-vmax, vmax=vmax,
                       extent=[H_common[0], H_common[-1],
                               data['Hr'][idx, -1], data['Hr'][idx, 0]],
                       interpolation='bilinear')
        ax.set_xlabel('H', color='#8b949e', fontsize=8)
        ax.set_ylabel('H_r', color='#8b949e', fontsize=8)
        ax.set_title(
            f"hc_med={row_meta['hc_median']:.2f}  "
            f"σ_lhc={row_meta['sigma_log_hc']:.2f}  "
            f"σ_hi={row_meta['sigma_hi']:.2f}\n"
            f"Hc={row_meta['Hc']:.3f}",
            color='#e6edf3', fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    
    for k in range(n_show, len(axes)):
        axes[k].set_visible(False)

    fig.suptitle('Galerie Distributii FORC ρ(H, H_r)\n'
                 'Fiecare panou = material cu parametri diferiti',
                 color='#e6edf3', fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/figures/forc_distribution_gallery.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ {path}")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':

    
    N_MATERIALS     = 200      
    N_POINTS        = 200     
    N_HR            = 50       
    N_POINTS_FORC   = 200      
    N_MINOR         = 10       
    N_POINTS_MINOR  = 100      
    N_HC            = 200      
    N_HI            = 150
    HC_MAX          = 2.0
    HI_MAX          = 1.0
    OUT_DIR         = 'forc_dataset'
    SEED            = 42
    # ──────────────────────────────────────────

    data = generate_forc_dataset(
        n_materials    = N_MATERIALS,
        n_points       = N_POINTS,
        n_Hr           = N_HR,
        n_points_forc  = N_POINTS_FORC,
        n_minor        = N_MINOR,
        n_points_minor = N_POINTS_MINOR,
        n_hc           = N_HC,
        n_hi           = N_HI,
        hc_max         = HC_MAX,
        hi_max         = HI_MAX,
        out_dir        = OUT_DIR,
        seed           = SEED,
    )

    print("Generare figuri...")
    plot_forc_examples(data, OUT_DIR)
    plot_minor_examples(data, OUT_DIR)
    plot_forc_distribution_gallery(data, OUT_DIR)

   
