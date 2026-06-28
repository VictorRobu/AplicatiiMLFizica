
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, time, sys, json, warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  Device: {DEVICE}")


# ═════════════════════════════════════════════
#  CONFIGURARE
# ═════════════════════════════════════════════


N_MATERIALS   = 1000
N_HC          = 400      
N_HI          = 300
HC_MAX        = 2.0
HI_MAX        = 1.0
N_POINTS      = 200      
N_HR          = 30       
N_POINTS_FORC = 150      
SEED          = 42

# Model
HIDDEN        = 256
N_LAYERS      = 2
BATCH_SIZE    = 64
EPOCHS        = 400
LR            = 1e-3
PATIENCE      = 25
LAMBDA_MONO   = 0.1
LAMBDA_BOUND  = 0.05
TEST_SIZE     = 0.2

OUT_DIR = 'pipeline_output'
os.makedirs(f'{OUT_DIR}/figures', exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)


# ═════════════════════════════════════════════
#  MODEL
# ═════════════════════════════════════════════

class PreisachModel:
    def __init__(self, n_hc=N_HC, n_hi=N_HI,
                 hc_max=HC_MAX, hi_max=HI_MAX,
                 hc_median=0.3, sigma_log_hc=0.5, sigma_hi=0.3):
        self.mu_log_hc = np.log(hc_median)
        self.hc = np.linspace(1e-4, hc_max, n_hc)
        self.hi = np.linspace(-hi_max, hi_max, n_hi)
        self.hc_grid, self.hi_grid = np.meshgrid(self.hc, self.hi)
        self.alpha = self.hi_grid + self.hc_grid
        self.beta  = self.hi_grid - self.hc_grid
        self.state = -np.ones_like(self.alpha)
        self.weight = self._distribution(sigma_log_hc, sigma_hi)
        self.weight /= np.sum(self.weight)

    def _distribution(self, sigma_log_hc, sigma_hi):
        hc, mu = self.hc_grid, self.mu_log_hc
        lognorm = (1/(hc * sigma_log_hc * np.sqrt(2*np.pi))) * \
                  np.exp(-(np.log(hc)-mu)**2 / (2*sigma_log_hc**2))
        gauss = np.exp(-self.hi_grid**2 / (2*sigma_hi**2))
        return lognorm * gauss

    def reset(self):
        self.state[:] = -1

    def saturate_positive(self):
        self.state[:] = 1

    def update(self, H):
        self.state[H >= self.alpha] = 1
        self.state[H <= self.beta]  = -1

    def magnetization(self):
        return np.sum(self.state * self.weight)

    def simulate(self, H_seq):
        return np.array([self._step(H) for H in H_seq])

    def _step(self, H):
        self.update(H)
        return self.magnetization()


# ═════════════════════════════════════════════
#  GENERATOR — 3 TIPURI DE CURBE
# ═════════════════════════════════════════════

def generate_dataset(n_materials=N_MATERIALS, seed=SEED):
   
    rng = np.random.default_rng(seed)
    H_sat = HC_MAX + HI_MAX + 0.2  

   
    hc_median_vals    = rng.uniform(0.1, 1.0, n_materials)
    sigma_log_hc_vals = rng.uniform(0.1, 0.5, n_materials)
    sigma_hi_vals     = rng.uniform(0.1, 0.5, n_materials)

    all_sequences = []   
    materials_meta = []

    print(f"\n{'═'*65}")
    print(f"  GENERARE DATASET")
    print(f"  Materiale: {n_materials}  H_sat: {H_sat:.1f}")
    print(f"  Grid: {N_HC}×{N_HI}  (ca la profesor)")
    print(f"{'═'*65}\n")

    t0 = time.time()

    for i in range(n_materials):
        hc_med = hc_median_vals[i]
        sig_lhc = sigma_log_hc_vals[i]
        sig_hi = sigma_hi_vals[i]
        params = np.array([hc_med, sig_lhc, sig_hi])

        model = PreisachModel(
            hc_median=hc_med,
            sigma_log_hc=sig_lhc,
            sigma_hi=sig_hi)

       
        model.reset()
        H_up   = np.linspace(-H_sat, H_sat, N_POINTS)
        H_down = np.linspace( H_sat, -H_sat, N_POINTS)
        H_major = np.concatenate([H_up, H_down])
        M_major = model.simulate(H_major)

        all_sequences.append((params, H_major, M_major, 'major', i))

       
        M_desc = M_major[N_POINTS:]
        H_desc = H_major[N_POINTS:]
        sign_changes = np.where(np.diff(np.sign(M_desc)))[0]
        if len(sign_changes) > 0:
            idx = sign_changes[0]
            dH = H_desc[idx+1] - H_desc[idx]
            dM = M_desc[idx+1] - M_desc[idx]
            Hc = abs(H_desc[idx] - M_desc[idx] * dH / dM) if abs(dM) > 1e-15 else abs(H_desc[idx])
        else:
            Hc = hc_med 

        
        Hr_vals = np.linspace(H_sat * 0.9, -H_sat * 0.9, N_HR)

        for Hr in Hr_vals:
            model.saturate_positive()
            
            H_prep = np.linspace(H_sat, Hr, 50)
            model.simulate(H_prep)
            
            H_forc = np.linspace(Hr, H_sat, N_POINTS_FORC)
            M_forc = model.simulate(H_forc)

            
            if np.ptp(M_forc) < 0.05:
                continue

            all_sequences.append((params, H_forc, M_forc, 'forc', i))

       
        for frac in [0.5, 0.8, 1.0, 1.3]:
            H_a = frac * Hc 
            if H_a < 0.05:
                continue
            if H_a > H_sat * 0.9:
                continue  

           
            model.reset()
            H_to_sat = np.linspace(-H_sat, H_sat, 100)
            model.simulate(H_to_sat)

          
            n_descend = 40
            H_descend = np.linspace(H_sat, -H_a, n_descend)
            M_descend = model.simulate(H_descend)

            
            n_minor = 80
            H_minor_up   = np.linspace(-H_a, H_a, n_minor)
            H_minor_down = np.linspace( H_a, -H_a, n_minor)
            H_minor_cycle = np.concatenate([H_minor_up, H_minor_down])

            model.simulate(H_minor_cycle) 
            model.simulate(H_minor_cycle)  
            M_minor = model.simulate(H_minor_cycle)  

            
            H_full = np.concatenate([H_descend, H_minor_cycle])
            M_full = np.concatenate([M_descend, M_minor])

            all_sequences.append((params, H_full, M_full, 'minor', i))

       
        materials_meta.append({
            'material_id': i,
            'hc_median': round(hc_med, 6),
            'sigma_log_hc': round(sig_lhc, 6),
            'sigma_hi': round(sig_hi, 6),
            'Hc': round(Hc, 6),
        })

        
        if (i+1) % 20 == 0 or i == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i+1) * (n_materials - i - 1)
            sys.stdout.write(f"\r  Material {i+1:4d}/{n_materials}  "
                           f"Elapsed: {elapsed:.0f}s  ETA: {eta:.0f}s  "
                           f"Secvente: {len(all_sequences)}   ")
            sys.stdout.flush()

    print(f"\r  Material {n_materials}/{n_materials}  "
          f"Gata! {time.time()-t0:.0f}s  "
          f"Total: {len(all_sequences)} secvente     ")

   
    types = [s[3] for s in all_sequences]
    for t in ['major', 'forc', 'minor']:
        print(f"    {t}: {types.count(t)}")

    return all_sequences, pd.DataFrame(materials_meta)




def prepare_sequences(all_sequences):
   
    params_list = [s[0] for s in all_sequences]
    H_list      = [s[1] for s in all_sequences]
    M_list      = [s[2] for s in all_sequences]
    labels      = np.array([s[3] for s in all_sequences])
    mat_ids     = np.array([s[4] for s in all_sequences])

    N = len(all_sequences)
    max_len = max(len(h) for h in H_list)

   
    params_all = np.array(params_list, dtype=np.float32)
    H_all  = np.zeros((N, max_len), dtype=np.float32)
    M_all  = np.zeros((N, max_len), dtype=np.float32)
    mask   = np.zeros((N, max_len), dtype=np.float32)
    lengths = np.zeros(N, dtype=np.int64)

    for i in range(N):
        L = len(H_list[i])
        H_all[i, :L]  = H_list[i]
        M_all[i, :L]  = M_list[i]
        mask[i, :L]   = 1.0
        lengths[i]    = L

    
    major_loops = {}
    for i in range(N):
        if labels[i] == 'major':
            mid = mat_ids[i]
            L = int(lengths[i])
            major_loops[mid] = (H_all[i, :L].copy(), M_all[i, :L].copy())

    
    scP = StandardScaler()
    params_scaled = scP.fit_transform(params_all)

    
    H_valid = H_all[mask > 0]
    H_mean, H_std = float(H_valid.mean()), float(H_valid.std())
    H_scaled = (H_all - H_mean) / H_std * mask

    print(f"  Pregatit: {N} secvente, max_len={max_len}")
    print(f"  H range: [{H_valid.min():.2f}, {H_valid.max():.2f}] "
          f"→ scaled μ=0, σ=1")

    return {
        'params': params_scaled,
        'H': H_scaled,
        'M': M_all,
        'mask': mask,
        'lengths': lengths,
        'labels': labels,
        'mat_ids': mat_ids,
        'major_loops': major_loops,
        'scP': scP,
        'H_mean': H_mean,
        'H_std': H_std,
        'H_raw': H_all,
        'params_raw': params_all,
    }




class UniversalLSTM(nn.Module):
   
    def __init__(self, n_params=3, hidden=HIDDEN, n_layers=N_LAYERS,
                 dropout=0.2):
        super().__init__()
        input_dim = 1 + n_params

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64))

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0)

        self.output_proj = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh())  # M ∈ [-1, 1]

    def forward(self, params, H_seq):
        B, T = H_seq.shape
        params_exp = params.unsqueeze(1).expand(-1, T, -1)
        x = torch.cat([H_seq.unsqueeze(-1), params_exp], dim=-1)
        x = self.input_proj(x)
        out, _ = self.lstm(x)
        return self.output_proj(out).squeeze(-1)


# ═════════════════════════════════════════════
#  PHYSICS-INFORMED LOSS
# ═════════════════════════════════════════════

class PhysicsLoss(nn.Module):
    def __init__(self, lam_mono=LAMBDA_MONO, lam_bound=LAMBDA_BOUND):
        super().__init__()
        self.lam_mono  = lam_mono
        self.lam_bound = lam_bound

    def forward(self, M_pred, M_true, H_seq, mask, weights=None):
        
        diff = (M_pred - M_true) * mask
        sq_err = diff ** 2

        if weights is not None:
          
            sq_err = sq_err * weights.unsqueeze(1)

        loss_mse = sq_err.sum() / mask.sum()

        
        dH = H_seq[:, 1:] - H_seq[:, :-1]
        dM = M_pred[:, 1:] - M_pred[:, :-1]
        mask_pair = mask[:, 1:] * mask[:, :-1]

        asc  = (dH > 0.01).float() * mask_pair
        desc = (dH < -0.01).float() * mask_pair
        mono_viol = (torch.relu(-dM) * asc + torch.relu(dM) * desc)
        loss_mono = mono_viol.sum() / (mask_pair.sum() + 1e-8)

       
        loss_bound = torch.relu(torch.abs(M_pred) - 1.0)
        loss_bound = (loss_bound * mask).sum() / (mask.sum() + 1e-8)

        total = loss_mse + self.lam_mono * loss_mono + self.lam_bound * loss_bound

        return total, {
            'mse': loss_mse.item(),
            'mono': loss_mono.item(),
            'bound': loss_bound.item(),
        }


# ═════════════════════════════════════════════
#  DATASET + TRAINING
# ═════════════════════════════════════════════

class SeqDataset(Dataset):
    def __init__(self, params, H, M, mask, weights=None):
        self.p = torch.FloatTensor(params)
        self.H = torch.FloatTensor(H)
        self.M = torch.FloatTensor(M)
        self.mask = torch.FloatTensor(mask)
        self.w = torch.FloatTensor(weights) if weights is not None \
                 else torch.ones(len(params))

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.p[i], self.H[i], self.M[i], self.mask[i], self.w[i]


def train(model, train_loader, val_data,
          epochs=EPOCHS, lr=LR, patience=PATIENCE):
    model = model.to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)
    criterion = PhysicsLoss()

    pv, Hv, Mv, mv = [torch.FloatTensor(x).to(DEVICE) for x in val_data]

    best_val, best_state, no_improve = float('inf'), None, 0
    history = {'train_mse': [], 'val_mse': [], 'mono': [], 'bound': []}

    print(f"\n  {'Epoch':>6} {'Train MSE':>10} {'Val MSE':>10} "
          f"{'Mono':>8} {'Bound':>8}")
    print(f"  {'─'*48}")

    for epoch in range(epochs):
        model.train()
        ep_mse, ep_mono, ep_bound, n = 0, 0, 0, 0

        for pb, Hb, Mb, mb, wb in train_loader:
            pb, Hb, Mb, mb, wb = [x.to(DEVICE) for x in [pb, Hb, Mb, mb, wb]]
            opt.zero_grad()
            Mp = model(pb, Hb)
            loss, d = criterion(Mp, Mb, Hb, mb, wb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            bs = len(pb)
            ep_mse += d['mse'] * bs
            ep_mono += d['mono'] * bs
            ep_bound += d['bound'] * bs
            n += bs

        ep_mse /= n; ep_mono /= n; ep_bound /= n

        model.eval()
        with torch.no_grad():
            Mp_val = model(pv, Hv)
            _, vd = criterion(Mp_val, Mv, Hv, mv)
        val_mse = vd['mse']
        sched.step(val_mse)

        history['train_mse'].append(ep_mse)
        history['val_mse'].append(val_mse)
        history['mono'].append(ep_mono)
        history['bound'].append(ep_bound)

        if val_mse < best_val - 1e-6:
            best_val = val_mse
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  {'stop':>6} — early stop la epoch {epoch+1}")
                break

        if (epoch+1) % 10 == 0 or epoch == 0:
            print(f"  {epoch+1:>6} {ep_mse:>10.6f} {val_mse:>10.6f} "
                  f"{ep_mono:>8.5f} {ep_bound:>8.5f}")

    if best_state:
        model.load_state_dict(best_state)

    print(f"  Gata! {epoch+1} epoci, best val MSE: {best_val:.6f}")
    return model, history


# ═════════════════════════════════════════════
#  EVALUARE
# ═════════════════════════════════════════════

def evaluate(model, data, idx_test):
    model.eval()
    labels = data['labels'][idx_test]
    lengths = data['lengths'][idx_test]

    p = torch.FloatTensor(data['params'][idx_test]).to(DEVICE)
    H = torch.FloatTensor(data['H'][idx_test]).to(DEVICE)

    with torch.no_grad():
        M_pred_list = []
        batch_size = BATCH_SIZE
        for start in range(0, len(p), batch_size):
            end = min(start + batch_size, len(p))
            M_batch = model(p[start:end], H[start:end]).cpu().numpy()
            M_pred_list.append(M_batch)
        M_pred = np.concatenate(M_pred_list, axis=0)

    M_true = data['M'][idx_test]
    results = {}

    print(f"\n  {'Tip':>8} {'R²_med':>8} {'R²_mean':>8} "
          f"{'RMSE':>8} {'Curbe':>6}")
    print(f"  {'─'*42}")

    for ctype in ['major', 'forc', 'minor']:
        mask_type = labels == ctype
        if not mask_type.any():
            continue

        idx_type = np.where(mask_type)[0]
        r2_list = []

        for j in idx_type:
            L = int(lengths[j])
            mt = M_true[j, :L]
            mp = M_pred[j, :L]
            if np.var(mt) > 1e-6:
                r2_list.append(r2_score(mt, mp))

        r2_arr = np.array(r2_list) if r2_list else np.array([0.0])

        
        rmse_sum, n_pts = 0, 0
        for j in idx_type:
            L = int(lengths[j])
            rmse_sum += np.sum((M_true[j,:L] - M_pred[j,:L])**2)
            n_pts += L
        rmse = float(np.sqrt(rmse_sum / n_pts))

        results[ctype] = {
            'R2_mean': float(r2_arr.mean()),
            'R2_med':  float(np.median(r2_arr)),
            'RMSE':    rmse,
            'n':       len(idx_type),
        }

        print(f"  {ctype:>8} {results[ctype]['R2_med']:>8.4f} "
              f"{results[ctype]['R2_mean']:>8.4f} "
              f"{results[ctype]['RMSE']:>8.4f} {len(idx_type):>6}")

    return results, M_pred


# ═════════════════════════════════════════════
#  VIZUALIZARI
# ═════════════════════════════════════════════

def plot_dataset_examples(all_sequences, meta, out_dir, n_show=4):
    
    n_mat = min(n_show, len(meta))
    fig, axes = plt.subplots(3, n_mat, figsize=(5*n_mat, 12))
    fig.patch.set_facecolor('#0d1117')

    
    mat_seqs = {}
    for s in all_sequences:
        mid = np.argmin(np.abs(
            meta['hc_median'].values - s[0][0]) +
            np.abs(meta['sigma_log_hc'].values - s[0][1]))
        if mid not in mat_seqs:
            mat_seqs[mid] = {'major': [], 'forc': [], 'minor': []}
        mat_seqs[mid][s[3]].append(s)

    mat_ids = sorted(mat_seqs.keys())[:n_mat]
    colors_forc = plt.cm.coolwarm(np.linspace(0, 1, N_HR))

    for col, mid in enumerate(mat_ids):
        seqs = mat_seqs[mid]
        row_meta = meta.iloc[mid]

        for row in range(3):
            ax = axes[row, col]
            ax.set_facecolor('#161b22')
            for sp in ax.spines.values():
                sp.set_edgecolor('#30363d')
            ax.tick_params(colors='#8b949e', labelsize=7)
            ax.grid(True, alpha=0.1)

       
        ax = axes[0, col]
        if seqs['major']:
            s = seqs['major'][0]
            n2 = len(s[1]) // 2
            ax.plot(s[1][:n2], s[2][:n2], color='#00d4ff', lw=1.8)
            ax.plot(s[1][n2:], s[2][n2:], color='#00d4ff', lw=1.8, ls='--')
        ax.set_title(f"hc={row_meta['hc_median']:.2f} "
                     f"σlhc={row_meta['sigma_log_hc']:.2f} "
                     f"σhi={row_meta['sigma_hi']:.2f}",
                     color='#e6edf3', fontsize=8)
        if col == 0:
            ax.set_ylabel('Ciclu Major', color='#e6edf3', fontsize=9)

        
        ax = axes[1, col]
        
        if seqs['major']:
            s = seqs['major'][0]
            n2 = len(s[1]) // 2
            ax.plot(s[1][:n2], s[2][:n2], color='white', lw=1, alpha=0.3)
            ax.plot(s[1][n2:], s[2][n2:], color='white', lw=1, alpha=0.3, ls='--')
        for k, s in enumerate(seqs['forc']):
            c = colors_forc[k % len(colors_forc)]
            ax.plot(s[1], s[2], color=c, lw=0.7, alpha=0.7)
        if col == 0:
            ax.set_ylabel('FORC', color='#e6edf3', fontsize=9)

       
        ax = axes[2, col]
        if seqs['major']:
            s = seqs['major'][0]
            n2 = len(s[1]) // 2
            ax.plot(s[1][:n2], s[2][:n2], color='white', lw=1, alpha=0.3)
            ax.plot(s[1][n2:], s[2][n2:], color='white', lw=1, alpha=0.3, ls='--')
        colors_m = ['#cc77ff', '#ff77cc', '#ffaa00', '#00ffaa']
        for k, s in enumerate(seqs['minor']):
            c = colors_m[k % len(colors_m)]
            
            n_warmup = 40
            n_cycle = len(s[1]) - n_warmup
            n_half = n_cycle // 2

            
            ax.plot(s[1][:n_warmup], s[2][:n_warmup],
                    color=c, lw=0.6, alpha=0.3)
            
            ax.plot(s[1][n_warmup:n_warmup+n_half],
                    s[2][n_warmup:n_warmup+n_half],
                    color=c, lw=1.5)
            
            ax.plot(s[1][n_warmup+n_half:],
                    s[2][n_warmup+n_half:],
                    color=c, lw=1.5, ls='--')
        if col == 0:
            ax.set_ylabel('Minor (sym)', color='#e6edf3', fontsize=9)
        ax.set_xlabel('H', color='#8b949e', fontsize=8)

    fig.suptitle('Dataset — Major + FORC + Minor Simetrice',
                 color='#e6edf3', fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/figures/dataset_examples.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ {path}")


def plot_training(history, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.patch.set_facecolor('#0d1117')
    for ax in axes:
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#8b949e')
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363d')
        ax.grid(True, alpha=0.1)

    axes[0].plot(history['train_mse'], color='#00d4ff', lw=1.5, label='Train')
    axes[0].plot(history['val_mse'], color='#ff6b6b', lw=1.5, ls='--', label='Val')
    axes[0].set_title('MSE', color='#e6edf3')
    axes[0].legend(facecolor='#21262d', labelcolor='#e6edf3')
    axes[0].set_xlabel('Epoch', color='#8b949e')

    axes[1].plot(history['mono'], color='#7fff00', lw=1.5)
    axes[1].set_title('Monotonie penalty', color='#e6edf3')
    axes[1].set_xlabel('Epoch', color='#8b949e')

    axes[2].plot(history['bound'], color='#ffaa00', lw=1.5)
    axes[2].set_title('Bounds penalty', color='#e6edf3')
    axes[2].set_xlabel('Epoch', color='#8b949e')

    fig.suptitle('Training — Universal LSTM',
                 color='#e6edf3', fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/figures/training.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ {path}")



def plot_predictions(data, idx_test, M_pred, results, out_dir, n_show=4):
    """
    Vizualizare per MATERIAL — un panou = un material.
    FORC: TOATE curbele ca fan. Minor: TOATE ciclurile.
    """
    labels  = data['labels'][idx_test]
    lengths = data['lengths'][idx_test]
    H_raw   = data['H_raw'][idx_test]
    M_true  = data['M'][idx_test]
    mat_ids = data['mat_ids'][idx_test]
    major_loops = data['major_loops']

    
    test_materials = {}
    for local_idx in range(len(idx_test)):
        mid = mat_ids[local_idx]
        ctype = labels[local_idx]
        L = int(lengths[local_idx])
        H = H_raw[local_idx, :L]
        mt = M_true[local_idx, :L]
        mp = M_pred[local_idx, :L]
        if mid not in test_materials:
            test_materials[mid] = {'major': [], 'forc': [], 'minor': []}
        test_materials[mid][ctype].append((H, mt, mp))

    
    good_mats = [mid for mid, seqs in test_materials.items()
                 if seqs['major'] and seqs['forc'] and seqs['minor']]
    if not good_mats:
        good_mats = list(test_materials.keys())
    show_mats = good_mats[:n_show]
    n_mats = len(show_mats)
    if n_mats == 0:
        print("  Nu sunt materiale in test set")
        return

    cmap_forc = plt.cm.coolwarm

    fig, axes = plt.subplots(3, n_mats, figsize=(5 * n_mats, 13), squeeze=False)
    fig.patch.set_facecolor('#0d1117')

    for col, mid in enumerate(show_mats):
        seqs = test_materials[mid]

        for row in range(3):
            ax = axes[row, col]
            ax.set_facecolor('#161b22')
            for sp in ax.spines.values():
                sp.set_edgecolor('#30363d')
            ax.tick_params(colors='#8b949e', labelsize=7)
            ax.grid(True, alpha=0.08)
            ax.set_xlabel('H', color='#8b949e', fontsize=7)

        
        ax = axes[0, col]
        if seqs['major']:
            H, mt, mp = seqs['major'][0]
            n2 = len(H) // 2
            r2 = r2_score(mt, mp) if np.var(mt) > 1e-6 else 1.0
            ax.plot(H[:n2], mt[:n2], color='white', lw=1.5, alpha=0.8)
            ax.plot(H[n2:], mt[n2:], color='white', lw=1.5, alpha=0.8, ls='--')
            ax.plot(H[:n2], mp[:n2], color='#00d4ff', lw=1.5, alpha=0.9)
            ax.plot(H[n2:], mp[n2:], color='#00d4ff', lw=1.5, alpha=0.9, ls='--')
            ax.set_title(f'Material {mid} — Major R²={r2:.3f}',
                         color='#e6edf3', fontsize=8)
        if col == 0:
            ax.set_ylabel('Major', color='#e6edf3', fontsize=9)

        
        ax = axes[1, col]
        if mid in major_loops:
            H_maj, M_maj = major_loops[mid]
            n2m = len(H_maj) // 2
            ax.plot(H_maj[:n2m], M_maj[:n2m], color='#333', lw=1, alpha=0.4)
            ax.plot(H_maj[n2m:], M_maj[n2m:], color='#333', lw=1, alpha=0.4, ls='--')

        n_forc = len(seqs['forc'])
        r2_forc_list = []
        for k, (H, mt, mp) in enumerate(seqs['forc']):
            c = cmap_forc(k / max(n_forc - 1, 1))
            ax.plot(H, mt, color='white', lw=0.7, alpha=0.4)
            ax.plot(H, mp, color=c, lw=0.8, alpha=0.8)
            if np.var(mt) > 1e-6:
                r2_forc_list.append(r2_score(mt, mp))
        r2f = float(np.median(r2_forc_list)) if r2_forc_list else 0
        ax.set_title(f'FORC ({n_forc} curbe) R²_med={r2f:.3f}',
                     color='#e6edf3', fontsize=8)
        if col == 0:
            ax.set_ylabel('FORC fan', color='#e6edf3', fontsize=9)

        
        ax = axes[2, col]
        if mid in major_loops:
            H_maj, M_maj = major_loops[mid]
            n2m = len(H_maj) // 2
            ax.plot(H_maj[:n2m], M_maj[:n2m], color='#333', lw=1, alpha=0.4)
            ax.plot(H_maj[n2m:], M_maj[n2m:], color='#333', lw=1, alpha=0.4, ls='--')

        colors_minor = ['#cc77ff', '#ff77cc', '#ffaa00', '#00ffaa']
        r2_minor_list = []
        for k, (H, mt, mp) in enumerate(seqs['minor']):
            c = colors_minor[k % len(colors_minor)]
            L = len(H)
            n_warmup = 40
            n_cycle = L - n_warmup
            n_half = n_cycle // 2

            ax.plot(H[:n_warmup], mt[:n_warmup], color='white', lw=0.5, alpha=0.2)
            ax.plot(H[:n_warmup], mp[:n_warmup], color=c, lw=0.5, alpha=0.2)

            sl_a = slice(n_warmup, n_warmup + n_half)
            sl_d = slice(n_warmup + n_half, L)
            ax.plot(H[sl_a], mt[sl_a], color='white', lw=1.5, alpha=0.8)
            ax.plot(H[sl_d], mt[sl_d], color='white', lw=1.5, alpha=0.8, ls='--')
            ax.plot(H[sl_a], mp[sl_a], color=c, lw=1.5, alpha=0.9)
            ax.plot(H[sl_d], mp[sl_d], color=c, lw=1.5, alpha=0.9, ls='--')
            if np.var(mt) > 1e-6:
                r2_minor_list.append(r2_score(mt, mp))

        r2m = float(np.median(r2_minor_list)) if r2_minor_list else 0
        ax.set_title(f'Minor ({len(seqs["minor"])} cicluri) R²_med={r2m:.3f}',
                     color='#e6edf3', fontsize=8)
        if col == 0:
            ax.set_ylabel('Minor', color='#e6edf3', fontsize=9)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0],[0], color='#333', lw=1, label='Major (ref)'),
        Line2D([0],[0], color='white', lw=1.3, label='Real'),
        Line2D([0],[0], color='#00d4ff', lw=1.3, label='Prezis'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3,
               facecolor='#21262d', labelcolor='#e6edf3', fontsize=8,
               bbox_to_anchor=(0.5, -0.01))

    r2_summary = '  |  '.join(
        f"{t}: R\u00b2_med={results[t]['R2_med']:.3f}"
        for t in ['major', 'forc', 'minor'] if t in results)
    fig.suptitle(f'Un singur model per material\n{r2_summary}',
                 color='#e6edf3', fontsize=12, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    path = f'{out_dir}/figures/predictions.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  \u2713 {path}")


# ═════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════

if __name__ == '__main__':

   
    all_sequences, meta = generate_dataset(N_MATERIALS)
    meta.to_csv(f'{OUT_DIR}/materials.csv', index=False)

    
    plot_dataset_examples(all_sequences, meta, OUT_DIR)

   
    data = prepare_sequences(all_sequences)

    
    indices = np.arange(len(data['params']))
    idx_train, idx_test = train_test_split(
        indices, test_size=TEST_SIZE, random_state=SEED,
        stratify=data['labels'])
    idx_train, idx_val = train_test_split(
        idx_train, test_size=0.15, random_state=SEED,
        stratify=data['labels'][idx_train])

    print(f"\n  Split: train={len(idx_train)} val={len(idx_val)} "
          f"test={len(idx_test)}")

   
    labels_train = data['labels'][idx_train]
    weights_train = np.ones(len(idx_train), dtype=np.float32)
    weights_train[labels_train == 'minor'] = 20.0

    
    minor_mask = labels_train == 'minor'
    minor_idx  = idx_train[minor_mask]
    n_repeats  = 8
    idx_train_oversampled = np.concatenate([
        idx_train,
        np.tile(minor_idx, n_repeats - 1) 
    ])
    weights_oversampled = np.concatenate([
        weights_train,
        np.full(len(minor_idx) * (n_repeats - 1), 10.0)
    ])

    print(f"  Oversampling minor: {minor_mask.sum()} → "
          f"{minor_mask.sum() * n_repeats} samples")
    print(f"  Train total: {len(idx_train_oversampled)} "
          f"(din care {minor_mask.sum() * n_repeats} minor)")

    
    train_ds = SeqDataset(
        data['params'][idx_train_oversampled],
        data['H'][idx_train_oversampled],
        data['M'][idx_train_oversampled],
        data['mask'][idx_train_oversampled],
        weights_oversampled)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_data = (data['params'][idx_val], data['H'][idx_val],
                data['M'][idx_val], data['mask'][idx_val])

   
    model = UniversalLSTM(n_params=3, hidden=HIDDEN, n_layers=N_LAYERS)
    n_params_model = sum(p.numel() for p in model.parameters())
    print(f"  Model: {n_params_model:,} parametri")

   
    print(f"\n{'═'*65}")
    print(f"  ANTRENARE — Universal Seq2Seq LSTM")
    print(f"  Physics: λ_mono={LAMBDA_MONO} λ_bound={LAMBDA_BOUND}")
    print(f"{'═'*65}")

    t0 = time.time()
    model, history = train(model, train_loader, val_data)
    elapsed = time.time() - t0

   
    print(f"\n{'═'*65}")
    print(f"  EVALUARE PE TEST")
    print(f"{'═'*65}")
    results, M_pred = evaluate(model, data, idx_test)

   
    print(f"\n  Generare grafice...")
    plot_training(history, OUT_DIR)
    plot_predictions(data, idx_test, M_pred, results, OUT_DIR)

   
    torch.save({
        'model_state': model.state_dict(),
        'scP_mean': data['scP'].mean_,
        'scP_scale': data['scP'].scale_,
        'H_mean': data['H_mean'],
        'H_std': data['H_std'],
        'history': history,
        'results': results,
    }, f'{OUT_DIR}/model.pt')
    print(f"  ✓ {OUT_DIR}/model.pt")

    rows = [{'type': k, **{kk: vv for kk, vv in v.items() if kk != 'preds'}}
            for k, v in results.items()]
    pd.DataFrame(rows).to_csv(f'{OUT_DIR}/results.csv', index=False)
    print(f"  ✓ {OUT_DIR}/results.csv")

    
    print(f"\n{'═'*65}")
    print(f"  REZUMAT")
    print(f"{'═'*65}")
    for ctype, r in results.items():
        print(f"  {ctype:>8}: R²_med={r['R2_med']:.4f}  RMSE={r['RMSE']:.4f}")
    print(f"\n  Model: {n_params_model:,} params")
    print(f"  Timp antrenare: {elapsed:.0f}s")
    print(f"  Fisiere: {OUT_DIR}/")
    print(f"{'═'*65}\n")
