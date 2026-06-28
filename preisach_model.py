
import numpy as np


class PreisachModel:
    
    HC_DIST_TYPES = ('lognormal', 'gaussian', 'lorentzian')
    HI_DIST_TYPES = ('gaussian', 'lorentzian')

    def __init__(self, n_hc=600, n_hi=500,
                 hc_max=0.6, hi_max=0.3,
                 hc_center=0.2, sigma_hc=0.1, sigma_hi=0.1,
                 hc_dist_type='lognormal', hi_dist_type='gaussian'):

        if hc_dist_type not in self.HC_DIST_TYPES:
            raise ValueError(f"Hc dist necunoscuta: {hc_dist_type}. "
                              f"Valide: {self.HC_DIST_TYPES}")
        if hi_dist_type not in self.HI_DIST_TYPES:
            raise ValueError(f"Hi dist necunoscuta: {hi_dist_type}. "
                              f"Valide: {self.HI_DIST_TYPES}")
        if hc_center <= 0:
            raise ValueError(f"hc_center trebuie pozitiv (e {hc_center})")
        if sigma_hc <= 0 or sigma_hi <= 0:
            raise ValueError("sigma trebuie pozitive")

        self.hc_dist_type = hc_dist_type
        self.hi_dist_type = hi_dist_type
        self.hc_center = hc_center
        self.sigma_hc = sigma_hc
        self.sigma_hi = sigma_hi

        
        self.hc = np.linspace(1e-4, hc_max, n_hc)
        self.hi = np.linspace(-hi_max, hi_max, n_hi)
        self.hc_grid, self.hi_grid = np.meshgrid(self.hc, self.hi)
        self.alpha = self.hi_grid + self.hc_grid
        self.beta = self.hi_grid - self.hc_grid
        self.state = -np.ones_like(self.alpha)

        if hc_dist_type == 'lognormal':
            mu = np.log(hc_center)
            hc_d = (1/(self.hc_grid * sigma_hc * np.sqrt(2*np.pi))) * \
                   np.exp(-(np.log(self.hc_grid) - mu)**2 / (2*sigma_hc**2))
        elif hc_dist_type == 'gaussian':
            hc_d = (1/(sigma_hc * np.sqrt(2*np.pi))) * \
                   np.exp(-(self.hc_grid - hc_center)**2 / (2*sigma_hc**2))
        elif hc_dist_type == 'lorentzian':
            hc_d = (1/np.pi) * (sigma_hc /
                                ((self.hc_grid - hc_center)**2 + sigma_hc**2))

        if hi_dist_type == 'gaussian':
            hi_d = np.exp(-self.hi_grid**2 / (2*sigma_hi**2))
        elif hi_dist_type == 'lorentzian':
            hi_d = sigma_hi / (self.hi_grid**2 + sigma_hi**2)

        self.weight = hc_d * hi_d
        total = self.weight.sum()
        if total > 0:
            self.weight /= total

    def reset(self):
        
        self.state[:] = -1

    def update(self, H):
        
        self.state[H >= self.alpha] = 1
        self.state[H <= self.beta] = -1

    def magnetization(self):
        
        return float(np.sum(self.state * self.weight))

    def simulate(self, H_seq):
       
        M = np.empty(len(H_seq))
        for i, H in enumerate(H_seq):
            self.update(H)
            M[i] = self.magnetization()
        return M

    def major_cycle(self, n_points_branch=200, h_min=-1.0, h_max=1.0):
        
        H_up = np.linspace(h_min, h_max, n_points_branch)
        H_dn = np.linspace(h_max, h_min, n_points_branch)
        H = np.concatenate([H_up, H_dn])
        self.reset()
        M = self.simulate(H)
        return H, M

    def __repr__(self):
        return (f"PreisachModel(hc_dist={self.hc_dist_type}, "
                f"hi_dist={self.hi_dist_type}, "
                f"hc={self.hc_center:.3f}, "
                f"σhc={self.sigma_hc:.3f}, σhi={self.sigma_hi:.3f})")



def all_combinations():
    
    from itertools import product
    return list(product(PreisachModel.HC_DIST_TYPES,
                         PreisachModel.HI_DIST_TYPES))


if __name__ == '__main__':
    
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    print("Test PreisachModel — toate combinatiile:")
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))
    fig.patch.set_facecolor('#0d1117')

    for (hc_dt, hi_dt), ax in zip(all_combinations(), axes.flatten()):
        ax.set_facecolor('#161b22')
        for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
        ax.tick_params(colors='#8b949e')

        model = PreisachModel(hc_center=0.2, sigma_hc=0.1, sigma_hi=0.1,
                               hc_dist_type=hc_dt, hi_dist_type=hi_dt)
        H, M = model.major_cycle()
        n = len(H) // 2
        ax.plot(H[:n], M[:n], color='#00d4ff', lw=1.5)
        ax.plot(H[n:], M[n:], color='#00d4ff', lw=1.5, ls='--')
        ax.set_title(f'Hc:{hc_dt} | Hi:{hi_dt}', color='#e6edf3', fontsize=10)
        ax.grid(True, alpha=0.1)
        ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
        print(f"  {hc_dt:<11} {hi_dt:<11} M=[{M.min():.3f}, {M.max():.3f}]")

    fig.suptitle('Test PreisachModel — Toate 6 Combinatiile',
                 color='#e6edf3', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('test_preisach_model.png', dpi=120,
                bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print("\n  ✓ test_preisach_model.png")
