
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, time, warnings, joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score, confusion_matrix
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.ndimage import gaussian_filter1d
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBRegressor
    XGBOOST_OK = True
    print("  XGBoost: OK")
except ImportError:
    XGBOOST_OK = False

_trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  Device: {DEVICE}")

DATASET_DIR = 'preisach_6dist'
OUT_DIR = 'preisach_6dist_inverse'
MODELS_DIR = f'{OUT_DIR}/saved_models'
SEED = 42; TEST_SIZE = 0.2; BATCH_SIZE = 64
EPOCHS_CLF = 400; LR = 1e-3; PATIENCE = 30
PCA_VAR = 0.9999
CONFIDENCE_THRESHOLD = 0.65

os.makedirs(f'{OUT_DIR}/figures', exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
torch.manual_seed(SEED); np.random.seed(SEED)

HC_DIST = ['lognormal', 'gaussian', 'lorentzian']
HI_DIST = ['gaussian', 'lorentzian']


# ═══════════════════════════════════════
#  FEATURES 
# ═══════════════════════════════════════

def compute_derivatives(M, H):
    n_pts = M.shape[1] // 2
    dM = np.zeros_like(M); d2M = np.zeros_like(M)
    for i in range(len(M)):
        for s, e in [(0, n_pts), (n_pts, 2*n_pts)]:
            dH = np.diff(H[i, s:e]); dH[dH==0] = 1e-10
            d1 = np.diff(M[i, s:e]) / dH
            dM[i, s:e-1] = d1; dM[i, e-1] = d1[-1]
            d2 = np.diff(d1) / dH[:-1]
            d2M[i, s:e-2] = d2
            d2M[i, e-2] = d2[-1] if len(d2)>0 else 0
            d2M[i, e-1] = d2M[i, e-2]
    dM_max = float(np.abs(dM).max())
    d2M_max = float(np.abs(d2M).max())
    if dM_max > 0: dM /= dM_max
    if d2M_max > 0: d2M /= d2M_max
    return dM.astype(np.float32), d2M.astype(np.float32), dM_max, d2M_max


def extract_physics_features(H, M):
    N = len(M); n_pts = M.shape[1]//2
    feat = np.zeros((N, 12), dtype=np.float32)
    for i in range(N):
        H_up, M_up = H[i,:n_pts], M[i,:n_pts]
        H_dn, M_dn = H[i,n_pts:], M[i,n_pts:]
        sc = np.where(np.diff(np.sign(M_up)))[0]
        if len(sc)>0:
            idx=sc[0]; dy=M_up[idx+1]-M_up[idx]
            Hc = abs(H_up[idx]-M_up[idx]*(H_up[idx+1]-H_up[idx])/dy) if abs(dy)>1e-15 else abs(H_up[idx])
        else: Hc=0
        feat[i,0]=Hc
        sc2 = np.where(np.diff(np.sign(H_dn)))[0]
        if len(sc2)>0:
            idx=sc2[0]; dh=H_dn[idx+1]-H_dn[idx]
            Mr=abs(M_dn[idx]-H_dn[idx]*(M_dn[idx+1]-M_dn[idx])/dh) if abs(dh)>1e-15 else abs(M_dn[idx])
        else: Mr=abs(M_dn[n_pts//2])
        feat[i,1]=Mr; feat[i,2]=abs(M_up[-1])
        dH=np.diff(H_up); dH[dH==0]=1e-10; dMdH=np.diff(M_up)/dH
        feat[i,3]=dMdH[min(sc[0],len(dMdH)-1)] if len(sc)>0 else dMdH[n_pts//2]
        d2=np.diff(dMdH); feat[i,4]=np.max(np.abs(d2)) if len(d2)>0 else 0
        feat[i,5]=abs(_trapz(M_up,H_up)-_trapz(M_dn,H_dn))
        feat[i,6]=Mr/feat[i,2] if feat[i,2]>1e-10 else 0
        h_mid=Hc/2
        feat[i,7]=np.interp(h_mid,H_dn[::-1],M_dn[::-1])-np.interp(h_mid,H_up,M_up)
        dMdH_s=gaussian_filter1d(dMdH,sigma=3)
        thr=dMdH_s.max()*0.5
        above=np.where(dMdH_s>thr)[0]
        feat[i,8]=H_up[above[-1]]-H_up[above[0]] if len(above)>1 else 0
        dMdH_n=dMdH_s/(dMdH_s.sum()+1e-10)
        mean_h=np.sum(H_up[:-1]*dMdH_n)
        var_h=np.sum((H_up[:-1]-mean_h)**2*dMdH_n)
        feat[i,9]=np.sum((H_up[:-1]-mean_h)**4*dMdH_n)/var_h**2 if var_h>1e-10 else 0
        feat[i,10]=np.sum((H_up[:-1]-mean_h)**3*dMdH_n)/var_h**1.5 if var_h>1e-10 else 0
        feat[i,11]=np.interp(0.8,H_up,M_up)/(np.interp(0.5,H_up,M_up)+1e-10)
    return feat


# ═══════════════════════════════════════
#  CNN 2 CANALE 
# ═══════════════════════════════════════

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


def train_cnn(M_tr, dM_tr, lbl_tr, M_vl, dM_vl, lbl_vl, n_classes, name):
    print(f"\n  --- {name} ({n_classes} clase) ---")
    X_tr = np.stack([M_tr, dM_tr], axis=1)
    X_vl = np.stack([M_vl, dM_vl], axis=1)

    loader = DataLoader(TensorDataset(
        torch.FloatTensor(X_tr), torch.LongTensor(lbl_tr)),
        batch_size=BATCH_SIZE, shuffle=True)
    model = ClassifierCNN2Ch(n_classes).to(DEVICE)
    print(f"    Params: {sum(p.numel() for p in model.parameters()):,}")

    opt = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=15, factor=0.5)
    loss_fn = nn.CrossEntropyLoss()
    X_v = torch.FloatTensor(X_vl).to(DEVICE)
    l_v = torch.LongTensor(lbl_vl).to(DEVICE)
    best_val, best_state, no_improve = float('inf'), None, 0

    for epoch in range(EPOCHS_CLF):
        model.train()
        for Xb, lb in loader:
            Xb, lb = Xb.to(DEVICE), lb.to(DEVICE)
            opt.zero_grad(); loss = loss_fn(model(Xb), lb)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(X_v), l_v).item()
            acc = accuracy_score(l_v.cpu().numpy(), model(X_v).argmax(1).cpu().numpy())
        sched.step(vl)
        if vl < best_val-1e-6:
            best_val = vl; no_improve = 0
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"    Stop ep {epoch+1} acc={acc:.4f}"); break
        if (epoch+1)%100==0 or epoch==0:
            print(f"    Ep {epoch+1:>4} acc={acc:.4f}")
    if best_state: model.load_state_dict(best_state)
    return model


def cnn_predict(model, M, dM):
    model.eval()
    X = np.stack([M, dM], axis=1)
    X_t = torch.FloatTensor(X).to(DEVICE)
    with torch.no_grad():
        pl = []
        for s in range(0, len(X_t), 128):
            e = min(s+128, len(X_t))
            pl.append(torch.softmax(model(X_t[s:e]), dim=1).cpu().numpy())
    probs = np.concatenate(pl)
    return probs.argmax(1), probs.max(1), probs


# ═══════════════════════════════════════
#  WEIGHTED STACKING REGRESSOR 
# ═══════════════════════════════════════

class WeightedStackingRegressor:
    def __init__(self, seed=SEED):
        self.base_models = [
            ('ExtraTrees', ExtraTreesRegressor(n_estimators=300, random_state=seed, n_jobs=-1)),
            ('SVR', MultiOutputRegressor(SVR(kernel='rbf', C=10, gamma='scale'), n_jobs=-1)),
            ('MLP', MLPRegressor(hidden_layer_sizes=(512,256,128),
                                  max_iter=500, early_stopping=True, random_state=seed)),
        ]
        if XGBOOST_OK:
            self.base_models.append(
                ('XGBoost', MultiOutputRegressor(
                    XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1,
                                 random_state=seed, n_jobs=-1, verbosity=0), n_jobs=-1)))
        self.weights = None; self.meta = None; self.fitted_models = []

    def fit(self, X_tr, y_tr, X_vl=None, y_vl=None):
        self.fitted_models = []; val_preds = []; val_r2s = []
        for name, model in self.base_models:
            model.fit(X_tr, y_tr)
            self.fitted_models.append((name, model))
            if X_vl is not None:
                pred = model.predict(X_vl)
                val_preds.append(pred)
                val_r2s.append(max(r2_score(y_vl, pred), 0.01))
        if val_r2s:
            total = sum(val_r2s)
            self.weights = [r/total for r in val_r2s]
            meta_X = np.hstack(val_preds)
            self.meta = Ridge(alpha=1.0); self.meta.fit(meta_X, y_vl)
        else:
            n = len(self.fitted_models); self.weights = [1.0/n] * n
        return self

    def predict(self, X):
        preds = [m.predict(X) for _, m in self.fitted_models]
        weighted = sum(w * p for w, p in zip(self.weights, preds))
        if self.meta is not None:
            meta_X = np.hstack(preds)
            return (weighted + self.meta.predict(meta_X)) / 2
        return weighted


# ═══════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════

if __name__ == '__main__':
    print(f"\n{'='*60}")
    print(f"  ULTIMATE v4 — 6 DISTRIBUTII (3 Hc x 2 Hi)")
    print(f"{'='*60}")

    H = np.load(f'{DATASET_DIR}/H_matrix.npy')
    M = np.load(f'{DATASET_DIR}/M_matrix.npy').astype(np.float32)
    df = pd.read_csv(f'{DATASET_DIR}/metadata.csv')
    params = df[['hc_center','sigma_hc','sigma_hi']].values.astype(np.float32)

    hc_map = {n:i for i,n in enumerate(HC_DIST)}
    hi_map = {n:i for i,n in enumerate(HI_DIST)}
    hc_label = df['hc_dist_type'].map(hc_map).values.astype(np.int64)
    hi_label = df['hi_dist_type'].map(hi_map).values.astype(np.int64)

    combo_label = hc_label * len(HI_DIST) + hi_label
    print(f"  Curbe: {M.shape}")
    print(f"  Hc labels: {np.bincount(hc_label)}")
    print(f"  Hi labels: {np.bincount(hi_label)}")
    print(f"  Combo labels: {np.bincount(combo_label)}")

   
    print(f"\n  Derivate...")
    dM, d2M, dM_max, d2M_max = compute_derivatives(M, H)
    print(f"    dM_max={dM_max:.4f}, d2M_max={d2M_max:.4f}")
    print(f"  Physics features...")
    phys = extract_physics_features(H, M)
    scP = StandardScaler()
    phys_scaled = scP.fit_transform(phys).astype(np.float32)

    M_full = np.hstack([M, dM, d2M, phys_scaled])
    print(f"  Input regresie: {M_full.shape}")

    
    (M_tr,M_te, dM_tr,dM_te, Mf_tr,Mf_te, ph_tr,ph_te,
     p_tr,p_te, hc_tr,hc_te, hi_tr,hi_te, c_tr,c_te) = train_test_split(
        M, dM, M_full, phys_scaled, params, hc_label, hi_label, combo_label,
        test_size=TEST_SIZE, random_state=SEED, stratify=combo_label)
    (M_tr,M_vl, dM_tr,dM_vl, Mf_tr,Mf_vl, ph_tr,ph_vl,
     p_tr,p_vl, hc_tr,hc_vl, hi_tr,hi_vl, c_tr,c_vl) = train_test_split(
        M_tr, dM_tr, Mf_tr, ph_tr, p_tr, hc_tr, hi_tr, c_tr,
        test_size=0.15, random_state=SEED, stratify=c_tr)
    print(f"  Train:{len(M_tr)} Val:{len(M_vl)} Test:{len(M_te)}")

    # ════════════════════════════════════
    #  ETAPA 1: CLASIFICARE Hc + Hi
    # ════════════════════════════════════
    print(f"\n{'='*60}\n  ETAPA 1: Clasificare (2 modele independente)\n{'='*60}")

    
    cnn_hc = train_cnn(M_tr, dM_tr, hc_tr, M_vl, dM_vl, hc_vl,
                        n_classes=3, name='CNN-Hc')
    hc_pred_te, hc_conf_te, _ = cnn_predict(cnn_hc, M_te, dM_te)
    acc_hc = accuracy_score(hc_te, hc_pred_te)
    print(f"  CNN-Hc test accuracy: {acc_hc:.4f}")


    cnn_hi = train_cnn(M_tr, dM_tr, hi_tr, M_vl, dM_vl, hi_vl,
                        n_classes=2, name='CNN-Hi')
    hi_pred_te, hi_conf_te, _ = cnn_predict(cnn_hi, M_te, dM_te)
    acc_hi = accuracy_score(hi_te, hi_pred_te)
    print(f"  CNN-Hi test accuracy: {acc_hi:.4f}")

    
    print(f"\n  --- sklearn pe Features Fizice ---")
    sk_hc = ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    sk_hc.fit(ph_tr, hc_tr)
    sk_hi = ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    sk_hi.fit(ph_tr, hi_tr)
    sk_hc_acc = accuracy_score(hc_te, sk_hc.predict(ph_te))
    sk_hi_acc = accuracy_score(hi_te, sk_hi.predict(ph_te))
    print(f"    sklearn Hc acc: {sk_hc_acc:.4f}")
    print(f"    sklearn Hi acc: {sk_hi_acc:.4f}")

    
    combo_correct = (hc_pred_te == hc_te) & (hi_pred_te == hi_te)
    combo_acc = combo_correct.mean()
    print(f"\n  Combo accuracy (ambele corect): {combo_acc:.4f}")

    # ════════════════════════════════════
    #  ETAPA 2: REGRESORI PER COMBINATIE
    # ════════════════════════════════════
    print(f"\n{'='*60}\n  ETAPA 2: Regressori per Combinatie\n{'='*60}")

    pnames = ['hc_center','sigma_hc','sigma_hi']
    regressors = {}

    # Generic
    print(f"\n  --- GENERIC ---")
    pca_gen = PCA(random_state=SEED); pca_gen.fit(Mf_tr)
    cum = np.cumsum(pca_gen.explained_variance_ratio_)
    n_gen = min(int(np.searchsorted(cum,PCA_VAR)+1), min(Mf_tr.shape)-1, 40)
    pca_gen = PCA(n_components=n_gen, random_state=SEED)
    X_gen_tr = pca_gen.fit_transform(Mf_tr); X_gen_vl = pca_gen.transform(Mf_vl)
    scX_gen = StandardScaler(); scY_gen = StandardScaler()
    X_gen_s = scX_gen.fit_transform(X_gen_tr); X_gen_vl_s = scX_gen.transform(X_gen_vl)
    p_gen_s = scY_gen.fit_transform(p_tr); p_gen_vl_s = scY_gen.transform(p_vl)
    stk_gen = WeightedStackingRegressor()
    stk_gen.fit(X_gen_s, p_gen_s, X_gen_vl_s, p_gen_vl_s)
    p_gen_pred = scY_gen.inverse_transform(stk_gen.predict(X_gen_vl_s))
    print(f"    PCA:{n_gen} comp, R2={r2_score(p_vl, p_gen_pred):.4f}")
    regressors['generic'] = {'model':stk_gen,'pca':pca_gen,'scX':scX_gen,'scY':scY_gen}

    # Per combinatie (6 specialisti)
    for hc_idx, hc_name in enumerate(HC_DIST):
        for hi_idx, hi_name in enumerate(HI_DIST):
            combo_idx = hc_idx * len(HI_DIST) + hi_idx
            combo_name = f'{hc_name}_{hi_name}'

            mask_tr = c_tr == combo_idx
            mask_vl = c_vl == combo_idx
            n_tr = mask_tr.sum(); n_vl = mask_vl.sum()
            print(f"\n  --- {combo_name} (train:{n_tr} val:{n_vl}) ---")
            if n_tr < 30: continue

            Mf_dt_tr = Mf_tr[mask_tr]; p_dt_tr = p_tr[mask_tr]
            Mf_dt_vl = Mf_vl[mask_vl]; p_dt_vl = p_vl[mask_vl]

            pca_dt = PCA(random_state=SEED); pca_dt.fit(Mf_dt_tr)
            cum = np.cumsum(pca_dt.explained_variance_ratio_)
            n_c = min(int(np.searchsorted(cum,PCA_VAR)+1), min(Mf_dt_tr.shape)-1, 40)
            pca_dt = PCA(n_components=n_c, random_state=SEED)
            X_dt_tr = pca_dt.fit_transform(Mf_dt_tr); X_dt_vl = pca_dt.transform(Mf_dt_vl)
            scX_dt = StandardScaler(); scY_dt = StandardScaler()
            X_dt_s = scX_dt.fit_transform(X_dt_tr); X_dt_vl_s = scX_dt.transform(X_dt_vl)
            p_dt_s = scY_dt.fit_transform(p_dt_tr); p_dt_vl_s = scY_dt.transform(p_dt_vl)

            stk = WeightedStackingRegressor()
            stk.fit(X_dt_s, p_dt_s, X_dt_vl_s, p_dt_vl_s)

            p_stk = scY_dt.inverse_transform(stk.predict(X_dt_vl_s))
            r2_stk = r2_score(p_dt_vl, p_stk)
            r2p = {p: r2_score(p_dt_vl[:,i], p_stk[:,i]) for i,p in enumerate(pnames)}
            print(f"    W-STACKING R2={r2_stk:.4f} shc={r2p['sigma_hc']:.3f}")

            # Re-train pe train+val
            Mf_all = np.vstack([Mf_dt_tr, Mf_dt_vl])
            p_all = np.vstack([p_dt_tr, p_dt_vl])
            pca_f = PCA(n_components=n_c, random_state=SEED)
            X_all = pca_f.fit_transform(Mf_all)
            scX_f = StandardScaler(); scY_f = StandardScaler()
            X_all_s = scX_f.fit_transform(X_all); p_all_s = scY_f.fit_transform(p_all)
            stk_f = WeightedStackingRegressor()
            stk_f.fit(X_all_s, p_all_s)

            regressors[combo_idx] = {
                'model': stk_f, 'pca': pca_f,
                'scX': scX_f, 'scY': scY_f,
                'combo_name': combo_name,
            }

    # ════════════════════════════════════
    #  EVALUARE
    # ════════════════════════════════════
    print(f"\n{'='*60}\n  EVALUARE (threshold={CONFIDENCE_THRESHOLD})\n{'='*60}")

    p_pred = np.zeros_like(p_te)
    routing = {'specialist':0, 'generic':0}
    for i in range(len(M_te)):
        hc_p = hc_pred_te[i]; hi_p = hi_pred_te[i]
        combo_p = hc_p * len(HI_DIST) + hi_p
        
        avg_conf = (hc_conf_te[i] + hi_conf_te[i]) / 2
        if avg_conf >= CONFIDENCE_THRESHOLD and combo_p in regressors:
            reg = regressors[combo_p]; routing['specialist'] += 1
        else:
            reg = regressors['generic']; routing['generic'] += 1
        X_i = reg['pca'].transform(Mf_te[i:i+1])
        X_i_s = reg['scX'].transform(X_i)
        p_pred[i] = reg['scY'].inverse_transform(reg['model'].predict(X_i_s))[0]

    r2 = r2_score(p_te, p_pred)
    r2_per = {p: r2_score(p_te[:,i], p_pred[:,i]) for i,p in enumerate(pnames)}

    print(f"  Routing: specialist={routing['specialist']} generic={routing['generic']}")
    print(f"\n  GLOBAL:")
    print(f"    R2 total = {r2:.4f}")
    for p,v in r2_per.items(): print(f"    {p:<12} R2={v:.4f}")
    print(f"    Accuracy Hc = {acc_hc:.4f}")
    print(f"    Accuracy Hi = {acc_hi:.4f}")
    print(f"    Combo acc   = {combo_acc:.4f}")

    print(f"\n  Per combinatie:")
    for hc_idx, hc_name in enumerate(HC_DIST):
        for hi_idx, hi_name in enumerate(HI_DIST):
            combo_idx = hc_idx * len(HI_DIST) + hi_idx
            mask = c_te == combo_idx
            if mask.sum() > 5:
                r2_c = r2_score(p_te[mask], p_pred[mask])
                shc_c = r2_score(p_te[mask, 1], p_pred[mask, 1])
                print(f"    {hc_name}-{hi_name:<10} R2={r2_c:.4f} shc={shc_c:.3f}")

    # ════════════════════════════════════
    #  GRAFICE
    # ════════════════════════════════════
    print(f"\n  Grafice...")
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.patch.set_facecolor('#0d1117')
    cp = ['#00d4ff','#7fff00','#ff6b6b']

    for col, (p, c) in enumerate(zip(pnames, cp)):
        ax = axes[0,col]; ax.set_facecolor('#161b22')
        for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
        ax.tick_params(colors='#8b949e')
        ax.scatter(p_te[:,col], p_pred[:,col], alpha=0.4, s=15, color=c)
        lims = [min(p_te[:,col].min(), p_pred[:,col].min()),
                max(p_te[:,col].max(), p_pred[:,col].max())]
        ax.plot(lims, lims, 'w--', lw=1, alpha=0.5)
        ax.set_title(f'{p}\nR2={r2_per[p]:.4f}', color='#e6edf3')
        ax.grid(True, alpha=0.1)

    
    ax = axes[0,3]; ax.set_facecolor('#161b22')
    cm_hc = confusion_matrix(hc_te, hc_pred_te)
    cm_pct = cm_hc.astype(float)/cm_hc.sum(1,keepdims=True)*100
    ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            c = 'white' if cm_pct[i,j]>50 else 'black'
            ax.text(j,i,f'{cm_hc[i,j]}\n{cm_pct[i,j]:.0f}%',
                    ha='center',va='center',color=c,fontsize=9)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels([n[:3] for n in HC_DIST], color='#e6edf3')
    ax.set_yticklabels([n[:3] for n in HC_DIST], color='#e6edf3')
    ax.set_title(f'Hc acc={acc_hc:.1%}', color='#e6edf3')

    
    dist_colors = {0:'#00d4ff', 1:'#7fff00', 2:'#ff6b6b', 3:'#ffaa00', 4:'#ff66ff', 5:'#66ffaa'}
    for col, (p,_) in enumerate(zip(pnames, cp)):
        ax = axes[1,col]; ax.set_facecolor('#161b22')
        for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
        ax.tick_params(colors='#8b949e')
        for combo_idx in range(6):
            mask = c_te == combo_idx
            if mask.any():
                hc_n = HC_DIST[combo_idx // 2][:3]
                hi_n = HI_DIST[combo_idx % 2][:3]
                ax.scatter(p_te[mask,col], p_pred[mask,col],
                          alpha=0.4, s=12, color=dist_colors[combo_idx],
                          label=f'{hc_n}-{hi_n}')
        lims = [min(p_te[:,col].min(),p_pred[:,col].min()),
                max(p_te[:,col].max(),p_pred[:,col].max())]
        ax.plot(lims,lims,'w--',lw=1,alpha=0.5)
        ax.set_title(f'{p} per combo', color='#e6edf3', fontsize=9)
        ax.legend(facecolor='#21262d', labelcolor='#e6edf3', fontsize=6, ncol=2)
        ax.grid(True, alpha=0.1)

    
    ax = axes[1,3]; ax.set_facecolor('#161b22')
    cm_hi = confusion_matrix(hi_te, hi_pred_te)
    cm_pct = cm_hi.astype(float)/cm_hi.sum(1,keepdims=True)*100
    ax.imshow(cm_pct, cmap='Greens', vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            c = 'white' if cm_pct[i,j]>50 else 'black'
            ax.text(j,i,f'{cm_hi[i,j]}\n{cm_pct[i,j]:.0f}%',
                    ha='center',va='center',color=c,fontsize=10)
    ax.set_xticks(range(2)); ax.set_yticks(range(2))
    ax.set_xticklabels(HI_DIST, color='#e6edf3')
    ax.set_yticklabels(HI_DIST, color='#e6edf3')
    ax.set_title(f'Hi acc={acc_hi:.1%}', color='#e6edf3')

    fig.suptitle(f'Ultimate v4 — 6 distributii\n'
                 f'R2={r2:.4f} | Combo acc={combo_acc:.1%}',
                 color='#e6edf3', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/figures/results.png',
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close(); print(f"  ✓ results.png")

    # ════════════════════════════════════
    #  SALVARE MODELE
    # ════════════════════════════════════
    print(f"\n  Salvare modele in {MODELS_DIR}/...")

    
    torch.save({
        'state_dict': cnn_hc.state_dict(),
        'arch': 'ClassifierCNN2Ch',
        'n_classes': 3,
        'class_map': {n:i for i,n in enumerate(HC_DIST)},
    }, f'{MODELS_DIR}/cnn_hc.pt')
    torch.save({
        'state_dict': cnn_hi.state_dict(),
        'arch': 'ClassifierCNN2Ch',
        'n_classes': 2,
        'class_map': {n:i for i,n in enumerate(HI_DIST)},
    }, f'{MODELS_DIR}/cnn_hi.pt')
    print(f"    ok cnn_hc.pt, cnn_hi.pt")

    
    joblib.dump({
        'hc_classifier': sk_hc, 'hi_classifier': sk_hi,
        'scaler': scP,
    }, f'{MODELS_DIR}/sklearn_classifiers.joblib')
    print(f"    ok sklearn_classifiers.joblib")

   
    for key, reg in regressors.items():
        if key == 'generic':
            fname = 'regressor_generic.joblib'
        else:
            fname = f'regressor_{reg["combo_name"]}.joblib'
        joblib.dump({
            'model': reg['model'], 'pca': reg['pca'],
            'scaler_X': reg['scX'], 'scaler_y': reg['scY'],
            'param_names': pnames,
        }, f'{MODELS_DIR}/{fname}')
        print(f"    ok {fname}")

    
    joblib.dump({
        'pca_var': PCA_VAR,
        'confidence_threshold': CONFIDENCE_THRESHOLD,
        'hc_dist_names': HC_DIST,
        'hi_dist_names': HI_DIST,
        'param_names': pnames,
        'param_ranges': {
            'hc_center': [float(df['hc_center'].min()), float(df['hc_center'].max())],
            'sigma_hc':  [float(df['sigma_hc'].min()),  float(df['sigma_hc'].max())],
            'sigma_hi':  [float(df['sigma_hi'].min()),  float(df['sigma_hi'].max())],
        },
        'n_points': M.shape[1],
        'H_range': [-1.0, 1.0],
        'test_R2': r2,
        'test_acc_hc': acc_hc,
        'test_acc_hi': acc_hi,
        'test_combo_acc': combo_acc,
        'test_r2_per_param': r2_per,
        'dM_max': dM_max,
        'd2M_max': d2M_max,
    }, f'{MODELS_DIR}/config.joblib')
    print(f"    ok config.joblib")

    print(f"\n{'='*60}\n  REZUMAT v4\n{'='*60}")
    print(f"  Clasificare: Hc={acc_hc:.1%} | Hi={acc_hi:.1%} | Combo={combo_acc:.1%}")
    print(f"  R2 total = {r2:.4f}")
    for p,v in r2_per.items(): print(f"    {p:<12} R2={v:.4f}")
    print(f"{'='*60}\n")
