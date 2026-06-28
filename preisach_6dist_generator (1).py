
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, time
from itertools import product

_trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

# ═══════════════════════════════════════
#  CONFIGURARE
# ═══════════════════════════════════════

OUT_DIR = 'preisach_6dist'
N_CYCLES = 12000           
N_POINTS_BRANCH = 200     


N_HC = 600
N_HI = 500
HC_MAX = 0.6              
HI_MAX = 0.3


HC_CENTER_RANGE = [0.05, 0.40]
SIGMA_HC_RANGE  = [0.03, 0.20]
SIGMA_HI_RANGE  = [0.03, 0.20]


HC_DIST_TYPES = ['lognormal', 'gaussian', 'lorentzian']
HI_DIST_TYPES = ['gaussian', 'lorentzian']

SEED = 42

os.makedirs(f'{OUT_DIR}/figures', exist_ok=True)
rng = np.random.default_rng(SEED)


# ═══════════════════════════════════════
#  PREISACH MODEL 
# ═══════════════════════════════════════

class PreisachModel:
   
    def __init__(self, n_hc=N_HC, n_hi=N_HI,
                 hc_max=HC_MAX, hi_max=HI_MAX,
                 hc_center=0.2, sigma_hc=0.1, sigma_hi=0.1,
                 hc_dist_type='lognormal', hi_dist_type='gaussian'):

        self.hc = np.linspace(1e-4, hc_max, n_hc)
        self.hi = np.linspace(-hi_max, hi_max, n_hi)
        self.hc_grid, self.hi_grid = np.meshgrid(self.hc, self.hi)
        self.alpha = self.hi_grid + self.hc_grid
        self.beta = self.hi_grid - self.hc_grid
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
            raise ValueError(f"Hc dist necunoscuta: {hc_dist_type}")

        
        if hi_dist_type == 'gaussian':
            hi_d = np.exp(-self.hi_grid**2 / (2*sigma_hi**2))
        elif hi_dist_type == 'lorentzian':
            hi_d = sigma_hi / (self.hi_grid**2 + sigma_hi**2)
        else:
            raise ValueError(f"Hi dist necunoscuta: {hi_dist_type}")

        self.weight = hc_d * hi_d
        self.weight /= np.sum(self.weight)

    def reset(self):
        self.state[:] = -1

    def update(self, H):
        self.state[H >= self.alpha] = 1
        self.state[H <= self.beta] = -1

    def magnetization(self):
        return np.sum(self.state * self.weight)

    def simulate(self, H_seq):
        M = []
        for H in H_seq:
            self.update(H)
            M.append(self.magnetization())
        return np.array(M)


# ═══════════════════════════════════════
#  GENERARE PROPRIETATI FIZICE
# ═══════════════════════════════════════

def compute_properties(H, M, n_pts):
    """Calculeaza Hc, Mr, Ms, area, squareness."""
    H_up, M_up = H[:n_pts], M[:n_pts]
    H_dn, M_dn = H[n_pts:], M[n_pts:]

    
    sc = np.where(np.diff(np.sign(M_up)))[0]
    if len(sc) > 0:
        idx = sc[0]; dy = M_up[idx+1] - M_up[idx]
        Hc = abs(H_up[idx] - M_up[idx]*(H_up[idx+1]-H_up[idx])/dy) if abs(dy)>1e-15 else abs(H_up[idx])
    else:
        Hc = 0

    
    sc2 = np.where(np.diff(np.sign(H_dn)))[0]
    if len(sc2) > 0:
        idx = sc2[0]; dh = H_dn[idx+1] - H_dn[idx]
        Mr = abs(M_dn[idx] - H_dn[idx]*(M_dn[idx+1]-M_dn[idx])/dh) if abs(dh)>1e-15 else abs(M_dn[idx])
    else:
        Mr = abs(M_dn[n_pts//2])

    Ms = abs(M_up[-1])
    area = abs(_trapz(M_up, H_up) - _trapz(M_dn, H_dn))
    squareness = Mr / Ms if Ms > 1e-10 else 0

    return Hc, Mr, Ms, area, squareness


# ═══════════════════════════════════════
#  GENERARE DATASET
# ═══════════════════════════════════════

if __name__ == '__main__':
    print(f"\n{'='*60}")
    print(f"  GENERATOR PREISACH 6-DIST")
    print(f"{'='*60}")
    print(f"  Cicluri: {N_CYCLES}")
    print(f"  Grid: {N_HC}x{N_HI}")
    print(f"  Hc dist: {HC_DIST_TYPES}")
    print(f"  Hi dist: {HI_DIST_TYPES}")
    print(f"  Combinatii: {len(HC_DIST_TYPES)*len(HI_DIST_TYPES)}")
    print(f"  Per combinatie: ~{N_CYCLES // (len(HC_DIST_TYPES)*len(HI_DIST_TYPES))}")
    print(f"{'='*60}\n")

    
    H_up = np.linspace(-1, 1, N_POINTS_BRANCH)
    H_dn = np.linspace(1, -1, N_POINTS_BRANCH)
    H = np.concatenate([H_up, H_dn])

    
    combinations = list(product(HC_DIST_TYPES, HI_DIST_TYPES))
    n_per_combo = N_CYCLES // len(combinations)
    extra = N_CYCLES - n_per_combo * len(combinations)

    H_matrix = np.zeros((N_CYCLES, 2*N_POINTS_BRANCH), dtype=np.float32)
    M_matrix = np.zeros((N_CYCLES, 2*N_POINTS_BRANCH), dtype=np.float32)
    metadata = []

    idx = 0
    t_start = time.time()
    print()

    for combo_idx, (hc_dt, hi_dt) in enumerate(combinations):
        n = n_per_combo + (1 if combo_idx < extra else 0)
        t_combo_start = time.time()
        print(f"  [{combo_idx+1}/{len(combinations)}] {hc_dt}-{hi_dt}: {n} cicluri")

        update_every = max(1, n // 20)

        for i in range(n):
            
            hc_c = rng.uniform(*HC_CENTER_RANGE)
            shc = rng.uniform(*SIGMA_HC_RANGE)
            shi = rng.uniform(*SIGMA_HI_RANGE)

           
            model = PreisachModel(
                hc_center=hc_c, sigma_hc=shc, sigma_hi=shi,
                hc_dist_type=hc_dt, hi_dist_type=hi_dt)
            model.reset()
            M = model.simulate(H)

            
            H_matrix[idx] = H
            M_matrix[idx] = M

            
            Hc, Mr, Ms, area, squareness = compute_properties(H, M, N_POINTS_BRANCH)

            metadata.append({
                'idx': idx,
                'hc_dist_type': hc_dt,
                'hi_dist_type': hi_dt,
                'hc_center': hc_c,
                'sigma_hc': shc,
                'sigma_hi': shi,
                'Hc': Hc, 'Mr': Mr, 'Ms': Ms,
                'area': area, 'squareness': squareness,
                'hc_is_lognormal':  int(hc_dt == 'lognormal'),
                'hc_is_gaussian':   int(hc_dt == 'gaussian'),
                'hc_is_lorentzian': int(hc_dt == 'lorentzian'),
                'hi_is_gaussian':   int(hi_dt == 'gaussian'),
                'hi_is_lorentzian': int(hi_dt == 'lorentzian'),
            })
            idx += 1

            
            if (i+1) % update_every == 0 or (i+1) == n:
               
                pct_combo = (i+1) / n * 100
                
                pct_total = idx / N_CYCLES * 100
                
                elapsed = time.time() - t_start
                if idx > 0:
                    eta = elapsed * (N_CYCLES - idx) / idx
                    eta_str = f"{eta/60:.1f}min" if eta > 60 else f"{eta:.0f}s"
                else:
                    eta_str = "?"
                
                speed = idx / elapsed if elapsed > 0 else 0
                print(f"    combo: {i+1:>5}/{n} ({pct_combo:>5.1f}%) | "
                      f"total: {idx:>5}/{N_CYCLES} ({pct_total:>5.1f}%) | "
                      f"speed: {speed:.1f}/s | ETA: {eta_str}",
                      end='\r' if (i+1) < n else '\n', flush=True)

        
        t_combo = time.time() - t_combo_start
        print(f"    ✓ Terminat in {t_combo/60:.1f} min")

    print(f"\n  Total: {(time.time()-t_start)/60:.1f} min")

   
    df = pd.DataFrame(metadata)
    np.save(f'{OUT_DIR}/H_matrix.npy', H_matrix)
    np.save(f'{OUT_DIR}/M_matrix.npy', M_matrix)
    df.to_csv(f'{OUT_DIR}/metadata.csv', index=False)

    print(f"\n  ✓ {OUT_DIR}/H_matrix.npy {H_matrix.shape}")
    print(f"  ✓ {OUT_DIR}/M_matrix.npy {M_matrix.shape}")
    print(f"  ✓ {OUT_DIR}/metadata.csv {df.shape}")

    # ═════════════════════════════
    #  GRAFICE
    # ═════════════════════════════
    print(f"\n  Grafice...")

    
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    fig.patch.set_facecolor('#0d1117')

    ax = axes[0]; ax.set_facecolor('#161b22')
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
    ax.tick_params(colors='#8b949e')
    counts_hc = df['hc_dist_type'].value_counts()
    ax.bar(counts_hc.index, counts_hc.values,
           color=['#00d4ff', '#7fff00', '#ff6b6b'])
    ax.set_title('Distributii Hc', color='#e6edf3')
    ax.set_ylabel('Numar cicluri', color='#8b949e')

    ax = axes[1]; ax.set_facecolor('#161b22')
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
    ax.tick_params(colors='#8b949e')
    counts_hi = df['hi_dist_type'].value_counts()
    ax.bar(counts_hi.index, counts_hi.values, color=['#00d4ff', '#ffaa00'])
    ax.set_title('Distributii Hi', color='#e6edf3')
    ax.set_ylabel('Numar cicluri', color='#8b949e')

    fig.suptitle('Distributia samples per tip', color='#e6edf3',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/figures/dist_counts.png',
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ dist_counts.png")

    
    fig, axes = plt.subplots(len(HC_DIST_TYPES), len(HI_DIST_TYPES),
                              figsize=(10, 12))
    fig.patch.set_facecolor('#0d1117')

    for row, hc_dt in enumerate(HC_DIST_TYPES):
        for col, hi_dt in enumerate(HI_DIST_TYPES):
            ax = axes[row, col]; ax.set_facecolor('#161b22')
            for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
            ax.tick_params(colors='#8b949e', labelsize=7)

            
            mask = (df['hc_dist_type']==hc_dt) & (df['hi_dist_type']==hi_dt)
            indices = df[mask].index[:5].tolist()

            for i, ii in enumerate(indices):
                color = plt.cm.viridis(i / 5)
                ax.plot(H[:N_POINTS_BRANCH], M_matrix[ii, :N_POINTS_BRANCH],
                        color=color, lw=1, alpha=0.8)
                ax.plot(H[N_POINTS_BRANCH:], M_matrix[ii, N_POINTS_BRANCH:],
                        color=color, lw=1, alpha=0.8, ls='--')

            ax.axhline(0, color='#444', lw=0.5)
            ax.axvline(0, color='#444', lw=0.5)
            ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
            ax.set_title(f'Hc:{hc_dt} | Hi:{hi_dt}', color='#e6edf3', fontsize=9)
            ax.grid(True, alpha=0.08)

    fig.suptitle('Exemple curbe per combinatie', color='#e6edf3',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/figures/exemple_combinatii.png',
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ exemple_combinatii.png")

    
    print(f"\n{'='*60}")
    print(f"  REZUMAT")
    print(f"{'='*60}")
    print(f"  Total cicluri: {len(df)}")
    print(f"\n  Distributii Hc:")
    for dt, n in counts_hc.items():
        print(f"    {dt:<12} {n}")
    print(f"  Distributii Hi:")
    for dt, n in counts_hi.items():
        print(f"    {dt:<12} {n}")
    print(f"\n  Combinatii (Hc-Hi):")
    cross = df.groupby(['hc_dist_type', 'hi_dist_type']).size().unstack(fill_value=0)
    print(cross.to_string())
    print(f"\n  Intervale params:")
    for col in ['hc_center', 'sigma_hc', 'sigma_hi']:
        print(f"    {col}: [{df[col].min():.3f}, {df[col].max():.3f}]")
    print(f"  Proprietati:")
    for col in ['Hc', 'Mr', 'Ms', 'area', 'squareness']:
        print(f"    {col}: [{df[col].min():.3f}, {df[col].max():.3f}]")
    print(f"{'='*60}\n")
