

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import json
import time
import warnings
warnings.filterwarnings('ignore')

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  PyTorch {torch.__version__} — device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
except ImportError:
    print("  PyTorch nu e instalat! pip install torch")
    exit(1)

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


# ─────────────────────────────────────────────
#  CONFIGURARE
# ─────────────────────────────────────────────

DATASET_DIR = 'forc_dataset'
OUT_DIR     = 'forc_ml_pytorch'
SEED        = 42
TEST_SIZE   = 0.2
BATCH_SIZE  = 64
EPOCHS      = 300
LR          = 1e-3
PATIENCE    = 25
PCA_VAR     = 0.99

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(f'{OUT_DIR}/figures', exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)


# ─────────────────────────────────────────────
#  METRICI
# ─────────────────────────────────────────────

def compute_metrics(y_true, y_pred):
    r2_per = [r2_score(y_true[i], y_pred[i]) for i in range(len(y_true))]
    return {
        'R2':     float(np.mean(r2_per)),
        'R2_med': float(np.median(r2_per)),
        'RMSE':   float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'MAE':    float(mean_absolute_error(y_true, y_pred)),
        'MaxErr': float(np.max(np.abs(y_true - y_pred))),
    }


# ─────────────────────────────────────────────
#  MODELE PYTORCH
# ─────────────────────────────────────────────

class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.LayerNorm(dim),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.block(x) + x)


class ResidualMLP(nn.Module):
    
    def __init__(self, dim_in, dim_out, hidden=256, n_blocks=4, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(dim_in, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden, dropout) for _ in range(n_blocks)])
        self.output = nn.Sequential(
            nn.Linear(hidden, 128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, dim_out))

    def forward(self, x):
        return self.output(self.blocks(self.input_proj(x)))


class Seq2SeqLSTM(nn.Module):
    
    def __init__(self, n_cond, hidden=128, n_layers=2, dropout=0.2):
       
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1 + n_cond,   
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0)
        self.output = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, cond, H_seq):
       
        batch_size, seq_len = H_seq.shape
        cond_exp = cond.unsqueeze(1).expand(-1, seq_len, -1)
        H_input = H_seq.unsqueeze(-1)
        x = torch.cat([H_input, cond_exp], dim=-1)
        lstm_out, _ = self.lstm(x)
        return self.output(lstm_out).squeeze(-1)


# ─────────────────────────────────────────────
#  TRAINING LOOPS
# ─────────────────────────────────────────────

def train_pca_model(model, X_tr, y_tr, X_vl, y_vl,
                     epochs=EPOCHS, lr=LR, patience=PATIENCE):
    """Antreneaza ResidualMLP pe componente PCA."""
    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5)
    criterion = nn.MSELoss()

    X_t = torch.FloatTensor(X_tr).to(DEVICE)
    y_t = torch.FloatTensor(y_tr).to(DEVICE)
    X_v = torch.FloatTensor(X_vl).to(DEVICE)
    y_v = torch.FloatTensor(y_vl).to(DEVICE)

    loader = DataLoader(TensorDataset(X_t, y_t),
                        batch_size=BATCH_SIZE, shuffle=True)

    best_val, best_state, no_improve = float('inf'), None, 0
    history = {'train': [], 'val': []}

    for epoch in range(epochs):
        model.train()
        t_loss = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss += loss.item() * len(xb)
        t_loss /= len(X_tr)

        model.eval()
        with torch.no_grad():
            v_loss = criterion(model(X_v), y_v).item()

        scheduler.step(v_loss)
        history['train'].append(t_loss)
        history['val'].append(v_loss)

        if v_loss < best_val - 1e-6:
            best_val = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    return model, history


def train_seq2seq(model, cond_tr, H_tr, M_tr,
                   cond_vl, H_vl, M_vl,
                   epochs=EPOCHS, lr=LR, patience=PATIENCE,
                   mask_nan=False):
   
    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5)

    c_t = torch.FloatTensor(cond_tr).to(DEVICE)
    h_t = torch.FloatTensor(H_tr).to(DEVICE)
    m_t = torch.FloatTensor(M_tr).to(DEVICE)
    c_v = torch.FloatTensor(cond_vl).to(DEVICE)
    h_v = torch.FloatTensor(H_vl).to(DEVICE)
    m_v = torch.FloatTensor(M_vl).to(DEVICE)

    loader = DataLoader(TensorDataset(c_t, h_t, m_t),
                        batch_size=BATCH_SIZE, shuffle=True)

    best_val, best_state, no_improve = float('inf'), None, 0
    history = {'train': [], 'val': []}

    def masked_mse(pred, target):
        if mask_nan:
            valid = ~torch.isnan(target)
            if valid.sum() == 0:
                return torch.tensor(0.0, device=DEVICE)
            return ((pred[valid] - target[valid]) ** 2).mean()
        return ((pred - target) ** 2).mean()

    for epoch in range(epochs):
        model.train()
        t_loss = 0
        n_samples = 0
        for cb, hb, mb in loader:
            optimizer.zero_grad()
            loss = masked_mse(model(cb, hb), mb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss += loss.item() * len(cb)
            n_samples += len(cb)
        t_loss /= max(n_samples, 1)

        model.eval()
        with torch.no_grad():
            v_loss = masked_mse(model(c_v, h_v), m_v).item()

        scheduler.step(v_loss)
        history['train'].append(t_loss)
        history['val'].append(v_loss)

        if v_loss < best_val - 1e-6:
            best_val = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    return model, history


# ─────────────────────────────────────────────
#  DATA PREPARATION 
# ─────────────────────────────────────────────

def load_forc_dataset(dataset_dir):
    print(f"\n{'═'*70}")
    print(f"  Incarcare FORC dataset: {dataset_dir}/")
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
    n = len(data['meta'])
    print(f"  Materiale: {n}  Major: {data['M_major'].shape}  "
          f"FORC: {data['M_forc'].shape}  Minor: {data['M_minor'].shape}\n")
    return data


def prepare_S1(data):
    X = data['meta'][['hc_median', 'sigma_log_hc', 'sigma_hi']].values
    return X, data['M_major']


def prepare_S3_pca(data):
   
    meta = data['meta']
    M_forc = data['M_forc']
    Hr = data['Hr']
    n_mat, n_Hr, n_pts = M_forc.shape
    X_list, y_list = [], []
    for i in range(n_mat):
        params = meta.iloc[i][['hc_median', 'sigma_log_hc', 'sigma_hi']].values
        for k in range(n_Hr):
            M = M_forc[i, k].copy()
            valid = np.where(~np.isnan(M))[0]
            if len(valid) < n_pts * 0.1:
                continue
            M[:valid[0]] = M[valid[0]]  # fill NaN
            X_list.append(np.append(params, Hr[i, k]))
            y_list.append(M)
    return np.array(X_list), np.array(y_list)


def prepare_S3_seq(data):
    
    meta = data['meta']
    M_forc = data['M_forc']
    Hr = data['Hr']
    H_common = data['H_common']
    n_mat, n_Hr, n_pts = M_forc.shape
    cond_list, M_list = [], []
    for i in range(n_mat):
        params = meta.iloc[i][['hc_median', 'sigma_log_hc', 'sigma_hi']].values
        for k in range(n_Hr):
            M = M_forc[i, k].copy()
            valid = np.where(~np.isnan(M))[0]
            if len(valid) < n_pts * 0.15:
                continue
            
            M[:valid[0]] = M[valid[0]]
            cond_list.append(np.append(params, Hr[i, k]))
            M_list.append(M)
    return np.array(cond_list), H_common, np.array(M_list)


def prepare_S4(data):
    meta = data['meta']
    rho = data['rho'].copy()
    rho[np.isnan(rho)] = 0.0
    X = meta[['hc_median', 'sigma_log_hc', 'sigma_hi']].values
    return X, rho.reshape(len(rho), -1)


def prepare_S5_pca(data):
    
    meta = data['meta']
    mm = data['minor_meta']
    M_minor = data['M_minor']
    n_mat, n_minor, n_total = M_minor.shape
    X_list, y_list = [], []
    for i in range(n_mat):
        params = meta.iloc[i][['hc_median', 'sigma_log_hc', 'sigma_hi']].values
        mat_loops = mm[mm['material_id'] == i]
        for k in range(n_minor):
            li = mat_loops.iloc[k]
            X_list.append(np.append(params, [li['H_rev1'], li['H_rev2']]))
            y_list.append(M_minor[i, k])
    return np.array(X_list), np.array(y_list)


def prepare_S5_seq(data):
   
    meta = data['meta']
    mm = data['minor_meta']
    H_minor = data['H_minor']
    M_minor = data['M_minor']
    n_mat, n_minor, n_total = M_minor.shape
    cond_list, H_list, M_list = [], [], []
    for i in range(n_mat):
        params = meta.iloc[i][['hc_median', 'sigma_log_hc', 'sigma_hi']].values
        mat_loops = mm[mm['material_id'] == i]
        for k in range(n_minor):
            li = mat_loops.iloc[k]
            cond_list.append(np.append(params, [li['H_rev1'], li['H_rev2']]))
            H_list.append(H_minor[i, k])
            M_list.append(M_minor[i, k])
    return np.array(cond_list), np.array(H_list), np.array(M_list)


# ─────────────────────────────────────────────
#  TRAINING SCENARIOS
# ─────────────────────────────────────────────

def fit_dynamic_pca(y_train, var_target=PCA_VAR):
    pca_full = PCA(random_state=SEED)
    pca_full.fit(y_train)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    n = min(int(np.searchsorted(cum, var_target) + 1),
            min(y_train.shape) - 1, 50)
    pca = PCA(n_components=n, random_state=SEED)
    pca.fit(y_train)
    return pca, n, np.sum(pca.explained_variance_ratio_) * 100


def run_pca_scenario(X, y, scenario_name, hidden=256, n_blocks=4):
    
    print(f"\n{'═'*70}")
    print(f"  {scenario_name} — ResidualMLP + PCA")
    print(f"  Input: {X.shape}  Output: {y.shape}")
    print(f"{'═'*70}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED)

    pca, n_comp, var_exp = fit_dynamic_pca(y_train)
    y_train_pca = pca.transform(y_train)
    print(f"  PCA: {n_comp} comp → {var_exp:.1f}%")

    scX = StandardScaler(); scY = StandardScaler()
    X_train_s = scX.fit_transform(X_train)
    X_test_s  = scX.transform(X_test)
    y_train_s = scY.fit_transform(y_train_pca)

    X_tr, X_vl, y_tr, y_vl = train_test_split(
        X_train_s, y_train_s, test_size=0.15, random_state=SEED)

    model = ResidualMLP(X.shape[1], n_comp, hidden=hidden, n_blocks=n_blocks)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_params:,}")

    t0 = time.time()
    trained, history = train_pca_model(model, X_tr, y_tr, X_vl, y_vl)

    trained.eval()
    with torch.no_grad():
        pred_s = trained(torch.FloatTensor(X_test_s).to(DEVICE)).cpu().numpy()
    y_pred = pca.inverse_transform(scY.inverse_transform(pred_s))

    m = compute_metrics(y_test, y_pred)
    m['epochs'] = len(history['train'])
    m['time']   = round(time.time() - t0, 2)

    print(f"\n  R²={m['R2']:.4f}  R²_med={m['R2_med']:.4f}  "
          f"RMSE={m['RMSE']:.4f}  Epochs={m['epochs']}  {m['time']}s")

    return {'ResidualMLP': m}, {'ResidualMLP': (y_test, y_pred)}, \
           {'ResidualMLP': history}


def run_seq2seq_scenario(cond, H_seq, M_seq, scenario_name,
                          is_common_H=True):
    
    print(f"\n{'═'*70}")
    print(f"  {scenario_name} — Seq2Seq LSTM")
    print(f"  Cond: {cond.shape}  H: {H_seq.shape if not is_common_H else H_seq.shape}  "
          f"M: {M_seq.shape}")
    print(f"{'═'*70}")

    
    if is_common_H:
        
        H_full = np.tile(H_seq, (len(cond), 1))
        c_tr, c_te, M_tr, M_te = train_test_split(
            cond, M_seq, test_size=TEST_SIZE, random_state=SEED)
        H_tr = np.tile(H_seq, (len(c_tr), 1))
        H_te = np.tile(H_seq, (len(c_te), 1))
    else:
        c_tr, c_te, H_tr, H_te, M_tr, M_te = train_test_split(
            cond, H_seq, M_seq, test_size=TEST_SIZE, random_state=SEED)

    
    scC = StandardScaler()
    c_tr_s = scC.fit_transform(c_tr)
    c_te_s = scC.transform(c_te)

    
    H_all = H_tr.ravel()
    H_mean, H_std = H_all.mean(), max(H_all.std(), 1e-6)
    H_tr_s = (H_tr - H_mean) / H_std
    H_te_s = (H_te - H_mean) / H_std

    M_mean, M_std = M_tr.mean(), max(M_tr.std(), 1e-6)
    M_tr_s = (M_tr - M_mean) / M_std
    M_te_s = (M_te - M_mean) / M_std

    
    c_t, c_v, H_t, H_v, M_t, M_v = train_test_split(
        c_tr_s, H_tr_s, M_tr_s, test_size=0.15, random_state=SEED)

    n_cond = cond.shape[1]
    model = Seq2SeqLSTM(n_cond=n_cond, hidden=128, n_layers=2)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Seq len: {M_seq.shape[1]}  Cond dim: {n_cond}  "
          f"Params: {n_params:,}")

    t0 = time.time()
    trained, history = train_seq2seq(
        model, c_t, H_t, M_t, c_v, H_v, M_v)

    
    trained.eval()
    with torch.no_grad():
        M_pred_s = trained(
            torch.FloatTensor(c_te_s).to(DEVICE),
            torch.FloatTensor(H_te_s).to(DEVICE)
        ).cpu().numpy()

    M_pred = M_pred_s * M_std + M_mean
    M_true = M_te

    m = compute_metrics(M_true, M_pred)
    m['epochs'] = len(history['train'])
    m['time']   = round(time.time() - t0, 2)

    print(f"\n  R²={m['R2']:.4f}  R²_med={m['R2_med']:.4f}  "
          f"RMSE={m['RMSE']:.4f}  Epochs={m['epochs']}  {m['time']}s")

    return {'Seq2Seq': m}, {'Seq2Seq': (M_true, M_pred)}, \
           {'Seq2Seq': history}


# ─────────────────────────────────────────────
#  VIZUALIZARI
# ─────────────────────────────────────────────

def plot_all_results(all_results, out_dir):
    
    scenarios = list(all_results.keys())
    all_models = []
    for r in all_results.values():
        all_models.extend(r.keys())
    all_models = list(dict.fromkeys(all_models))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor('#0d1117')
    colors = ['#00d4ff', '#ff6b6b', '#7fff00', '#ffaa00', '#cc77ff',
              '#ff77cc', '#77ffcc']
    x = np.arange(len(all_models))
    n_sc = len(scenarios)
    w = min(0.8 / n_sc, 0.15)

    for ax in axes:
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#8b949e')
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363d')

    for ax_idx, metric in enumerate(['R2_med', 'RMSE', 'MAE']):
        for sc_idx, sc in enumerate(scenarios):
            vals = [all_results[sc].get(m, {}).get(metric, 0) for m in all_models]
            
            if metric == 'R2_med':
                vals = [max(v, -1.0) for v in vals]
            offset = (sc_idx - n_sc / 2 + 0.5) * w
            axes[ax_idx].bar(x + offset, vals, w, label=sc,
                             color=colors[sc_idx % len(colors)], alpha=0.85)

        axes[ax_idx].set_xticks(x)
        axes[ax_idx].set_xticklabels(all_models, color='#8b949e',
                                      fontsize=8, rotation=15)
        label = 'R² Median' if metric == 'R2_med' else metric
        axes[ax_idx].set_title(label, color='#e6edf3', fontsize=11)
        axes[ax_idx].legend(facecolor='#21262d', labelcolor='#e6edf3',
                             fontsize=6, loc='best')
        axes[ax_idx].grid(True, alpha=0.12, axis='y')

    fig.suptitle('PyTorch — FORC + Minor Loops',
                 color='#e6edf3', fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/figures/pytorch_comparison.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ {path}")


def plot_training_curves(all_histories, out_dir):
    
    scenarios = list(all_histories.keys())
    all_models = []
    for h in all_histories.values():
        all_models.extend(h.keys())
    all_models = list(dict.fromkeys(all_models))
    n_sc = len(scenarios)
    n_mod = len(all_models)

    fig, axes = plt.subplots(n_sc, n_mod, figsize=(5*n_mod, 3.5*n_sc),
                              squeeze=False)
    fig.patch.set_facecolor('#0d1117')

    for row, sc in enumerate(scenarios):
        for col, mod in enumerate(all_models):
            ax = axes[row, col]
            ax.set_facecolor('#161b22')
            ax.tick_params(colors='#8b949e', labelsize=7)
            for sp in ax.spines.values():
                sp.set_edgecolor('#30363d')

            if mod in all_histories.get(sc, {}):
                h = all_histories[sc][mod]
                ax.plot(h['train'], color='#00d4ff', lw=1.2, label='Train')
                ax.plot(h['val'], color='#ff6b6b', lw=1.2, ls='--', label='Val')
                ax.legend(facecolor='#21262d', labelcolor='#e6edf3', fontsize=6)
            else:
                ax.text(0.5, 0.5, 'N/A', transform=ax.transAxes,
                        ha='center', va='center', color='#8b949e')

            if col == 0:
                ax.set_ylabel(sc, color='#e6edf3', fontsize=7)
            if row == 0:
                ax.set_title(mod, color='#e6edf3', fontsize=8)
            ax.grid(True, alpha=0.1)

    fig.suptitle('Training Loss — PyTorch FORC',
                 color='#e6edf3', fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/figures/training_history.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ {path}")


def plot_best_curves(all_preds, all_results, data, out_dir, n_show=5):
    
    H_common = data['H_common']
    n_pts_major = data['H_major'].shape[1] // 2
    H_major = data['H_major'][0]

    to_plot = []
    for sc in all_results:
        if sc not in all_preds:
            continue
        best = max(all_results[sc], key=lambda k: all_results[sc][k]['R2_med'])
        if best not in all_preds.get(sc, {}):
            continue
        y_true, y_pred = all_preds[sc][best]
        r2_med = all_results[sc][best]['R2_med']
        to_plot.append((sc, best, y_true, y_pred, r2_med))

    if not to_plot:
        return

    n_rows = len(to_plot)
    fig, axes = plt.subplots(n_rows, n_show, figsize=(4*n_show, 3.5*n_rows),
                              squeeze=False)
    fig.patch.set_facecolor('#0d1117')
    colors_sc = {'S1': '#00d4ff', 'S3': '#7fff00', 'S3-seq': '#ff6b6b',
                 'S4': '#ffaa00', 'S5': '#cc77ff', 'S5-seq': '#ff77cc'}

    for row, (sc, model_name, y_true, y_pred, r2_med) in enumerate(to_plot):
        color = colors_sc.get(sc, '#00d4ff')
        n_pts = y_true.shape[1]

        for col in range(min(n_show, len(y_true))):
            ax = axes[row, col]
            ax.set_facecolor('#161b22')
            for sp in ax.spines.values():
                sp.set_edgecolor('#30363d')
            ax.tick_params(colors='#8b949e', labelsize=6)

            r2_s = r2_score(y_true[col], y_pred[col])

           
            if 'S1' in sc:
                H = H_major
                half = n_pts_major
                ax.plot(H[:half], y_true[col][:half], color='white', lw=1.2, alpha=0.8)
                ax.plot(H[half:], y_true[col][half:], color='white', lw=1.2, alpha=0.8, ls='--')
                ax.plot(H[:half], y_pred[col][:half], color=color, lw=1.2, alpha=0.9)
                ax.plot(H[half:], y_pred[col][half:], color=color, lw=1.2, alpha=0.9, ls='--')
            elif 'S3' in sc:
                ax.plot(H_common, y_true[col], color='white', lw=1.2, alpha=0.8)
                ax.plot(H_common, y_pred[col], color=color, lw=1.2, alpha=0.9)
            elif 'S5' in sc:
                half = n_pts // 2
                ax.plot(y_true[col], color='white', lw=1.2, alpha=0.8)
                ax.plot(y_pred[col], color=color, lw=1.2, alpha=0.9)
            else:
                ax.plot(y_true[col], color='white', lw=1.2, alpha=0.8)
                ax.plot(y_pred[col], color=color, lw=1.2, alpha=0.9)

            ax.set_title(f'R²={r2_s:.3f}', color='#e6edf3', fontsize=7)
            ax.grid(True, alpha=0.08)
            if col == 0:
                ax.set_ylabel(f'{sc}: {model_name}\nR²_med={r2_med:.3f}',
                              color='#e6edf3', fontsize=7)

    fig.suptitle('PyTorch: Real (alb) vs Prezis (colorat)',
                 color='#e6edf3', fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/figures/curbe_pytorch.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ {path}")


# ─────────────────────────────────────────────
#  SUMMARY
# ─────────────────────────────────────────────

def print_summary(all_results):
    print(f"\n{'═'*75}")
    print(f"  REZUMAT — PyTorch FORC + Minor Loops")
    print(f"{'═'*75}")
    for sc, results in all_results.items():
        print(f"\n  {sc}:")
        print(f"  {'Model':<14} {'R²':>7} {'R²_med':>8} {'RMSE':>8} "
              f"{'Epochs':>7} {'Time':>6}")
        print(f"  {'─'*52}")
        for name, m in results.items():
            print(f"  {name:<14} {m['R2']:>7.4f} {m['R2_med']:>8.4f} "
                  f"{m['RMSE']:>8.4f} {m.get('epochs',0):>7} "
                  f"{m.get('time',0):>5}s")
        best = max(results, key=lambda k: results[k]['R2_med'])
        print(f"  ★ {best} (R²_med={results[best]['R2_med']:.4f})")
    print(f"\n{'═'*75}\n")


def save_results(all_results, out_dir):
    rows = []
    for sc, results in all_results.items():
        for model_name, m in results.items():
            rows.append({'scenario': sc, 'model': model_name,
                         'framework': 'PyTorch', **m})
    df = pd.DataFrame(rows)
    df.to_csv(f'{out_dir}/rezultate_pytorch_forc.csv', index=False)
    print(f"  ✓ {out_dir}/rezultate_pytorch_forc.csv")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':

    data = load_forc_dataset(DATASET_DIR)

    all_results   = {}
    all_preds     = {}
    all_histories = {}

    
    X1, y1 = prepare_S1(data)
    r, p, h = run_pca_scenario(X1, y1, 'S1: Params → Major')
    all_results['S1'] = r; all_preds['S1'] = p; all_histories['S1'] = h

    
    X3, y3 = prepare_S3_pca(data)
    r, p, h = run_pca_scenario(X3, y3, 'S3: (Params, Hr) → FORC')
    all_results['S3'] = r; all_preds['S3'] = p; all_histories['S3'] = h

   
    cond3, H_seq3, M_seq3 = prepare_S3_seq(data)
    r, p, h = run_seq2seq_scenario(
        cond3, H_seq3, M_seq3, 'S3-seq: Seq2Seq FORC', is_common_H=True)
    all_results['S3-seq'] = r; all_preds['S3-seq'] = p; all_histories['S3-seq'] = h

    
    X4, y4 = prepare_S4(data)
    r, p, h = run_pca_scenario(X4, y4, 'S4: Params → ρ(H, Hr)')
    all_results['S4'] = r; all_preds['S4'] = p; all_histories['S4'] = h

    
    X5, y5 = prepare_S5_pca(data)
    r, p, h = run_pca_scenario(X5, y5, 'S5: (Params, Hrev) → Minor')
    all_results['S5'] = r; all_preds['S5'] = p; all_histories['S5'] = h


    cond5, H_seq5, M_seq5 = prepare_S5_seq(data)
    r, p, h = run_seq2seq_scenario(
        cond5, H_seq5, M_seq5, 'S5-seq: Seq2Seq Minor', is_common_H=False)
    all_results['S5-seq'] = r; all_preds['S5-seq'] = p; all_histories['S5-seq'] = h

  
    print(f"\n{'═'*70}")
    print(f"  Generare grafice...")
    print(f"{'═'*70}")
    plot_all_results(all_results, OUT_DIR)
    plot_training_curves(all_histories, OUT_DIR)
    plot_best_curves(all_preds, all_results, data, OUT_DIR)

   
    print(f"\n  Salvare...")
    save_results(all_results, OUT_DIR)

    print_summary(all_results)
    print(f"  Fisierele sunt in: {OUT_DIR}/")
