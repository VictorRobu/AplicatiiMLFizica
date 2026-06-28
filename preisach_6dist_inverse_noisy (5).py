
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, time, warnings, joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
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
OUT_DIR = 'preisach_6dist_inverse_noisy'      
MODELS_DIR = f'{OUT_DIR}/saved_models'
SEED = 42; TEST_SIZE = 0.2; BATCH_SIZE = 64
EPOCHS_CLF = 400; LR = 1e-3; PATIENCE = 40
PCA_VAR = 0.9999
CONFIDENCE_THRESHOLD = 0.65


NOISE_SIGMA_MAX_CNN = 0.03      
NOISE_SIGMA_MAX = 0.05          
TEST_NOISE_LEVEL = 0.05        
LABEL_SMOOTHING = 0.05

os.makedirs(f'{OUT_DIR}/figures', exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
torch.manual_seed(SEED); np.random.seed(SEED)

HC_DIST = ['lognormal', 'gaussian', 'lorentzian']
HI_DIST = ['gaussian', 'lorentzian']


# ═══════════════════════════════════════
#  AUGMENTARE ZGOMOT
# ═══════════════════════════════════════

def add_noise_to_batch(M, sigma_max=NOISE_SIGMA_MAX, rng=None):
   
    if rng is None: rng = np.random
    n_curves = len(M)
    sigmas = rng.uniform(0, sigma_max, n_curves)
    clean_mask = rng.random(n_curves) < 0.33
    sigmas[clean_mask] = 0.0

    M_noisy = M.copy()
    for i in range(n_curves):
        if sigmas[i] > 0:
            M_noisy[i] += rng.normal(0, sigmas[i], M.shape[1])
    return M_noisy.astype(np.float32)


# ═══════════════════════════════════════
#  FEATURES
# ═══════════════════════════════════════

def compute_derivative_only(M, H):
    
    n_pts = M.shape[1] // 2
    dM = np.zeros_like(M)
    for i in range(len(M)):
        for s, e in [(0, n_pts), (n_pts, 2*n_pts)]:
            dH = np.diff(H[i, s:e]); dH[dH==0] = 1e-10
            d1 = np.diff(M[i, s:e]) / dH
            dM[i, s:e-1] = d1; dM[i, e-1] = d1[-1]
        
        mx = np.abs(dM[i]).max()
        if mx > 0: dM[i] = dM[i] / mx
    
    dM_max = 1.0  
    return dM.astype(np.float32), dM_max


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


# ════ DATASET CU AUGMENTARE ONLINE ════
class NoisyCNNDataset(Dataset):
    
    def __init__(self, M, H, labels, sigma_max=NOISE_SIGMA_MAX):
        self.M = M.copy().astype(np.float32)
        self.H = H.copy().astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.sigma_max = sigma_max
        self.dM_max_ref = None 

    def __len__(self): return len(self.M)

    def __getitem__(self, idx):
        M_i = self.M[idx].copy()
        H_i = self.H[idx]

       
        if np.random.random() > 0.30:
            sigma = np.random.uniform(0, self.sigma_max)
            M_i = M_i + np.random.normal(0, sigma, M_i.shape).astype(np.float32)

        
        n_pts = len(M_i) // 2
        dM = np.zeros_like(M_i)
        for s, e in [(0, n_pts), (n_pts, 2*n_pts)]:
            dH = np.diff(H_i[s:e]); dH[dH==0] = 1e-10
            d1 = np.diff(M_i[s:e]) / dH
            dM[s:e-1] = d1; dM[e-1] = d1[-1]

        mx = np.abs(dM).max()
        if mx > 0: dM = dM / mx

        x = np.stack([M_i, dM], axis=0) 
        return torch.from_numpy(x), torch.tensor(self.labels[idx])


def train_cnn_noisy(M_tr, H_tr, lbl_tr, M_vl, H_vl, lbl_vl,
                     dM_max_ref, n_classes, name):
    
    print(f"\n  --- {name} ({n_classes} clase) cu noise aug ---")

    train_ds = NoisyCNNDataset(M_tr, H_tr, lbl_tr, sigma_max=NOISE_SIGMA_MAX_CNN)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

   
    dM_vl, _ = compute_derivative_only(M_vl, H_vl)
    X_vl = np.stack([M_vl, dM_vl], axis=1)

    model = ClassifierCNN2Ch(n_classes).to(DEVICE)
    print(f"    Params: {sum(p.numel() for p in model.parameters()):,}")

    
    class_counts = np.bincount(lbl_tr, minlength=n_classes).astype(np.float64)
    class_counts[class_counts == 0] = 1
    class_weights = class_counts.sum() / (n_classes * class_counts)
    class_weights = class_weights / class_weights.mean()  
    cw_tensor = torch.FloatTensor(class_weights).to(DEVICE)
    print(f"    Class weights: {[f'{w:.2f}' for w in class_weights]}")

    opt = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=15, factor=0.5)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING, weight=cw_tensor)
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
        if (epoch+1)%50==0 or epoch==0:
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
            ('ExtraTrees', ExtraTreesRegressor(n_estimators=300, random_state=seed, n_jobs=2)),
            ('SVR', MultiOutputRegressor(SVR(kernel='rbf', C=10, gamma='scale'), n_jobs=1)),
            ('MLP', MLPRegressor(hidden_layer_sizes=(512,256,128),
                                  max_iter=500, early_stopping=True, random_state=seed)),
        ]
        if XGBOOST_OK:
            self.base_models.append(
                ('XGBoost', MultiOutputRegressor(
                    XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1,
                                 random_state=seed, n_jobs=2, verbosity=0), n_jobs=1)))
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
#  EVALUARE PE NIVEL DE ZGOMOT
# ═══════════════════════════════════════

def build_features_for_eval(M, H, dM_max_ref, scaler_P):
   
    dM, _ = compute_derivative_only(M, H)
    phys = extract_physics_features(H, M)
    phys_s = scaler_P.transform(phys).astype(np.float32)
    return np.hstack([M, dM, phys_s])


def evaluate_pipeline(M_te, H_te, p_te, c_te, hc_te, hi_te,
                      cnn_hc, cnn_hi, regressors, dM_max_ref, scaler_P,
                      label="CLEAN"):
    
    dM_te, _ = compute_derivative_only(M_te, H_te)
    Mf_te = build_features_for_eval(M_te, H_te, dM_max_ref, scaler_P)

    hc_p, hc_c, _ = cnn_predict(cnn_hc, M_te, dM_te)
    hi_p, hi_c, _ = cnn_predict(cnn_hi, M_te, dM_te)

    acc_hc = accuracy_score(hc_te, hc_p)
    acc_hi = accuracy_score(hi_te, hi_p)
    combo_acc = ((hc_p == hc_te) & (hi_p == hi_te)).mean()

    p_pred = np.zeros_like(p_te)
    for i in range(len(M_te)):
        combo_p = hc_p[i] * len(HI_DIST) + hi_p[i]
        avg_conf = (hc_c[i] + hi_c[i]) / 2
        if avg_conf >= CONFIDENCE_THRESHOLD and combo_p in regressors:
            reg = regressors[combo_p]
        else:
            reg = regressors['generic']
        X_i = reg['pca'].transform(Mf_te[i:i+1])
        X_i_s = reg['scX'].transform(X_i)
        p_pred[i] = reg['scY'].inverse_transform(reg['model'].predict(X_i_s))[0]

    r2 = r2_score(p_te, p_pred)
    pnames = ['hc_center','sigma_hc','sigma_hi']
    r2_per = {p: r2_score(p_te[:,i], p_pred[:,i]) for i,p in enumerate(pnames)}

    print(f"\n  [{label}] R²={r2:.4f} acc_Hc={acc_hc:.1%} acc_Hi={acc_hi:.1%} combo={combo_acc:.1%}")
    for p,v in r2_per.items(): print(f"      {p:<12} R²={v:.4f}")

    return r2, r2_per, acc_hc, acc_hi, combo_acc, p_pred


# ═══════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════

if __name__ == '__main__':
    print(f"\n{'='*60}")
    print(f"  NOISE AUGMENTATION — 6 DISTRIBUTII")
    print(f"  Antrenare cu zgomot σ ∈ [0, {NOISE_SIGMA_MAX}]")
    print(f"  Fara d²M/dH² (prea zgomotos)")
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

    (M_tr,M_te, H_tr,H_te, p_tr,p_te,
     hc_tr,hc_te, hi_tr,hi_te, c_tr,c_te) = train_test_split(
        M, H, params, hc_label, hi_label, combo_label,
        test_size=TEST_SIZE, random_state=SEED, stratify=combo_label)
    (M_tr,M_vl, H_tr,H_vl, p_tr,p_vl,
     hc_tr,hc_vl, hi_tr,hi_vl, c_tr,c_vl) = train_test_split(
        M_tr, H_tr, p_tr, hc_tr, hi_tr, c_tr,
        test_size=0.15, random_state=SEED, stratify=c_tr)
    print(f"  Train:{len(M_tr)} Val:{len(M_vl)} Test:{len(M_te)}")

    
    print(f"\n  Calculez dM_max_ref pe train curat (referinta normalizare)...")
    _, dM_max_ref = compute_derivative_only(M_tr, H_tr)
    print(f"    dM_max_ref = {dM_max_ref:.4f}")

    
    phys_tr = extract_physics_features(H_tr, M_tr)
    scP = StandardScaler()
    scP.fit(phys_tr)

    print(f"\n{'='*60}\n  ETAPA 1: CNN cu noise aug (online)\n{'='*60}")

    cnn_hc = train_cnn_noisy(M_tr, H_tr, hc_tr, M_vl, H_vl, hc_vl,
                              dM_max_ref, n_classes=3, name='CNN-Hc')
    cnn_hi = train_cnn_noisy(M_tr, H_tr, hi_tr, M_vl, H_vl, hi_vl,
                              dM_max_ref, n_classes=2, name='CNN-Hi')


    print(f"\n{'='*60}\n  ETAPA 2: Regressori cu noise aug offline\n{'='*60}")

    print(f"\n  Generare set augmentat (3x train)...")
    rng = np.random.default_rng(SEED)
    M_aug = [M_tr]
    p_aug = [p_tr]
    c_aug = [c_tr]
    H_aug = [H_tr]

    for sigma in [0.025, 0.05]:
        M_noisy = M_tr + rng.normal(0, sigma, M_tr.shape).astype(np.float32)
        M_aug.append(M_noisy)
        p_aug.append(p_tr)
        c_aug.append(c_tr)
        H_aug.append(H_tr)

    M_aug = np.vstack(M_aug)
    p_aug = np.vstack(p_aug)
    c_aug = np.concatenate(c_aug)
    H_aug = np.vstack(H_aug)
    print(f"    Train augmentat: {len(M_aug)} curbe (3x {len(M_tr)})")

    
    print(f"\n  Calculez features pe set augmentat...")
    dM_aug, _ = compute_derivative_only(M_aug, H_aug)
    

    phys_aug = extract_physics_features(H_aug, M_aug)
    phys_aug_s = scP.transform(phys_aug).astype(np.float32)
    Mf_aug = np.hstack([M_aug, dM_aug, phys_aug_s])
    print(f"    Mf_aug shape: {Mf_aug.shape}")

    
    dM_vl, _ = compute_derivative_only(M_vl, H_vl)
    phys_vl = extract_physics_features(H_vl, M_vl)
    phys_vl_s = scP.transform(phys_vl).astype(np.float32)
    Mf_vl = np.hstack([M_vl, dM_vl, phys_vl_s])

    pnames = ['hc_center','sigma_hc','sigma_hi']
    regressors = {}

    
    print(f"\n  Calculez features pe train CURAT (pt PCA fit)...")
    dM_tr_clean, _ = compute_derivative_only(M_tr, H_tr)
    phys_tr_clean = extract_physics_features(H_tr, M_tr)
    phys_tr_clean_s = scP.transform(phys_tr_clean).astype(np.float32)
    Mf_tr_clean = np.hstack([M_tr, dM_tr_clean, phys_tr_clean_s])
    print(f"    Mf_tr_clean shape: {Mf_tr_clean.shape}")

   
    print(f"\n  --- GENERIC ---")
    
    pca_gen = PCA(random_state=SEED); pca_gen.fit(Mf_tr_clean)
    cum = np.cumsum(pca_gen.explained_variance_ratio_)
    n_gen = max(min(int(np.searchsorted(cum,PCA_VAR)+1), min(Mf_tr_clean.shape)-1, 40), 10)
    pca_gen = PCA(n_components=n_gen, random_state=SEED)
    pca_gen.fit(Mf_tr_clean)
    X_gen_tr = pca_gen.transform(Mf_aug)
    X_gen_vl = pca_gen.transform(Mf_vl)
    scX_gen = StandardScaler(); scY_gen = StandardScaler()
    X_gen_s = scX_gen.fit_transform(X_gen_tr); X_gen_vl_s = scX_gen.transform(X_gen_vl)
    p_gen_s = scY_gen.fit_transform(p_aug); p_gen_vl_s = scY_gen.transform(p_vl)
    stk_gen = WeightedStackingRegressor()
    stk_gen.fit(X_gen_s, p_gen_s, X_gen_vl_s, p_gen_vl_s)
    p_gen_pred = scY_gen.inverse_transform(stk_gen.predict(X_gen_vl_s))
    print(f"    PCA:{n_gen} comp (fit pe curat), val R²={r2_score(p_vl, p_gen_pred):.4f}")
    regressors['generic'] = {'model':stk_gen,'pca':pca_gen,'scX':scX_gen,'scY':scY_gen}

    
    for hc_idx, hc_name in enumerate(HC_DIST):
        for hi_idx, hi_name in enumerate(HI_DIST):
            combo_idx = hc_idx * len(HI_DIST) + hi_idx
            combo_name = f'{hc_name}_{hi_name}'

            mask_tr_clean = c_tr == combo_idx
            mask_tr_aug = c_aug == combo_idx
            mask_vl = c_vl == combo_idx
            n_tr_clean = mask_tr_clean.sum()
            n_tr_aug = mask_tr_aug.sum()
            n_vl = mask_vl.sum()
            print(f"\n  --- {combo_name} (clean:{n_tr_clean} aug:{n_tr_aug} val:{n_vl}) ---")
            if n_tr_clean < 30: continue

            Mf_dt_tr_clean = Mf_tr_clean[mask_tr_clean]
            Mf_dt_tr_aug = Mf_aug[mask_tr_aug]
            p_dt_tr_aug = p_aug[mask_tr_aug]
            Mf_dt_vl = Mf_vl[mask_vl]; p_dt_vl = p_vl[mask_vl]

           
            pca_dt = PCA(random_state=SEED); pca_dt.fit(Mf_dt_tr_clean)
            cum = np.cumsum(pca_dt.explained_variance_ratio_)
            n_c = max(min(int(np.searchsorted(cum,PCA_VAR)+1), min(Mf_dt_tr_clean.shape)-1, 40), 10)
            pca_dt = PCA(n_components=n_c, random_state=SEED)
            pca_dt.fit(Mf_dt_tr_clean)
            X_dt_tr = pca_dt.transform(Mf_dt_tr_aug)
            X_dt_vl = pca_dt.transform(Mf_dt_vl)
            scX_dt = StandardScaler(); scY_dt = StandardScaler()
            X_dt_s = scX_dt.fit_transform(X_dt_tr); X_dt_vl_s = scX_dt.transform(X_dt_vl)
            p_dt_s = scY_dt.fit_transform(p_dt_tr_aug); p_dt_vl_s = scY_dt.transform(p_dt_vl)

            stk = WeightedStackingRegressor()
            stk.fit(X_dt_s, p_dt_s, X_dt_vl_s, p_dt_vl_s)

            p_stk = scY_dt.inverse_transform(stk.predict(X_dt_vl_s))
            r2_stk = r2_score(p_dt_vl, p_stk)
            r2p = {p: r2_score(p_dt_vl[:,i], p_stk[:,i]) for i,p in enumerate(pnames)}
            print(f"    PCA:{n_c} comp, val R²={r2_stk:.4f} shc={r2p['sigma_hc']:.3f}")

            regressors[combo_idx] = {
                'model': stk, 'pca': pca_dt,
                'scX': scX_dt, 'scY': scY_dt,
                'combo_name': combo_name,
            }

    print(f"\n{'='*60}\n  EVALUARE COMPARATIVA\n{'='*60}")

    print(f"\n  Test set CURAT:")
    r2_clean, r2_per_clean, acc_hc_clean, acc_hi_clean, combo_clean, p_pred_clean = \
        evaluate_pipeline(M_te, H_te, p_te, c_te, hc_te, hi_te,
                          cnn_hc, cnn_hi, regressors, dM_max_ref, scP,
                          label="CLEAN")

   
    M_te_noisy = M_te + np.random.RandomState(SEED).normal(
        0, TEST_NOISE_LEVEL, M_te.shape).astype(np.float32)

    print(f"\n  Test set ZGOMOTOS (σ={TEST_NOISE_LEVEL}):")
    r2_noisy, r2_per_noisy, acc_hc_noisy, acc_hi_noisy, combo_noisy, p_pred_noisy = \
        evaluate_pipeline(M_te_noisy, H_te, p_te, c_te, hc_te, hi_te,
                          cnn_hc, cnn_hi, regressors, dM_max_ref, scP,
                          label=f"NOISY σ={TEST_NOISE_LEVEL}")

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
        ax.scatter(p_te[:,col], p_pred_clean[:,col], alpha=0.4, s=15, color=c)
        lims = [min(p_te[:,col].min(), p_pred_clean[:,col].min()),
                max(p_te[:,col].max(), p_pred_clean[:,col].max())]
        ax.plot(lims, lims, 'w--', lw=1, alpha=0.5)
        ax.set_title(f'CURAT — {p}\nR²={r2_per_clean[p]:.4f}', color='#e6edf3')
        ax.grid(True, alpha=0.1)

    
    ax = axes[0,3]; ax.set_facecolor('#161b22')
    dM_te_clean, _ = compute_derivative_only(M_te, H_te)
    hc_p_clean, _, _ = cnn_predict(cnn_hc, M_te, dM_te_clean)
    cm_hc = confusion_matrix(hc_te, hc_p_clean)
    cm_pct = cm_hc.astype(float)/cm_hc.sum(1,keepdims=True)*100
    ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            cc = 'white' if cm_pct[i,j]>50 else 'black'
            ax.text(j,i,f'{cm_hc[i,j]}\n{cm_pct[i,j]:.0f}%',
                    ha='center',va='center',color=cc,fontsize=9)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels([n[:3] for n in HC_DIST], color='#e6edf3')
    ax.set_yticklabels([n[:3] for n in HC_DIST], color='#e6edf3')
    ax.set_title(f'Hc CURAT acc={acc_hc_clean:.1%}', color='#e6edf3')

    
    for col, (p, c) in enumerate(zip(pnames, cp)):
        ax = axes[1,col]; ax.set_facecolor('#161b22')
        for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
        ax.tick_params(colors='#8b949e')
        ax.scatter(p_te[:,col], p_pred_noisy[:,col], alpha=0.4, s=15, color=c)
        lims = [min(p_te[:,col].min(), p_pred_noisy[:,col].min()),
                max(p_te[:,col].max(), p_pred_noisy[:,col].max())]
        ax.plot(lims, lims, 'w--', lw=1, alpha=0.5)
        ax.set_title(f'ZGOMOT σ={TEST_NOISE_LEVEL} — {p}\nR²={r2_per_noisy[p]:.4f}',
                     color='#e6edf3', fontsize=9)
        ax.grid(True, alpha=0.1)

    
    ax = axes[1,3]; ax.set_facecolor('#161b22')
    dM_te_noisy, _ = compute_derivative_only(M_te_noisy, H_te)
    hc_p_noisy, _, _ = cnn_predict(cnn_hc, M_te_noisy, dM_te_noisy)
    cm_hc = confusion_matrix(hc_te, hc_p_noisy)
    cm_pct = cm_hc.astype(float)/cm_hc.sum(1,keepdims=True)*100
    ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            cc = 'white' if cm_pct[i,j]>50 else 'black'
            ax.text(j,i,f'{cm_hc[i,j]}\n{cm_pct[i,j]:.0f}%',
                    ha='center',va='center',color=cc,fontsize=9)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels([n[:3] for n in HC_DIST], color='#e6edf3')
    ax.set_yticklabels([n[:3] for n in HC_DIST], color='#e6edf3')
    ax.set_title(f'Hc ZGOMOTOS acc={acc_hc_noisy:.1%}', color='#e6edf3')

    fig.suptitle(f'NOISE AUGMENTATION — 6 dist (σ_train ∈ [0, {NOISE_SIGMA_MAX}])\n'
                 f'CURAT: R²={r2_clean:.4f} | ZGOMOT σ={TEST_NOISE_LEVEL}: R²={r2_noisy:.4f}',
                 color='#e6edf3', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/figures/results.png',
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ results.png")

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

   
    n_aug_copies = len(phys_aug) // len(hc_tr)
    sk_hc = ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=2)
    sk_hc.fit(scP.transform(phys_aug), np.concatenate([hc_tr]*n_aug_copies))
    sk_hi = ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=2)
    sk_hi.fit(scP.transform(phys_aug), np.concatenate([hi_tr]*n_aug_copies))
    joblib.dump({
        'hc_classifier': sk_hc, 'hi_classifier': sk_hi,
        'scaler': scP,
    }, f'{MODELS_DIR}/sklearn_classifiers.joblib')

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

    joblib.dump({
        'pca_var': PCA_VAR,
        'confidence_threshold': CONFIDENCE_THRESHOLD,
        'hc_dist_names': HC_DIST,
        'hi_dist_names': HI_DIST,
        'param_names': pnames,
        'n_points': M.shape[1],
        'H_range': [-1.0, 1.0],
        'test_R2': r2_clean,
        'test_acc_hc': acc_hc_clean,
        'test_acc_hi': acc_hi_clean,
        'test_combo_acc': combo_clean,
        'test_R2_noisy': r2_noisy,
        'test_acc_hc_noisy': acc_hc_noisy,
        'noise_training_sigma_max': NOISE_SIGMA_MAX,
        'test_noise_level': TEST_NOISE_LEVEL,
        'dM_max': dM_max_ref,
        'd2M_max': 0,  
        'uses_d2M': False,  
    }, f'{MODELS_DIR}/config.joblib')

    # ════════════════════════════════════
    #  REZUMAT FINAL
    # ════════════════════════════════════
    print(f"\n{'='*60}\n  REZUMAT — NOISE AUG\n{'='*60}")
    print(f"  Train σ ∈ [0, {NOISE_SIGMA_MAX}]\n")
    print(f"  CURAT:  R²={r2_clean:.4f} acc_Hc={acc_hc_clean:.1%} combo={combo_clean:.1%}")
    print(f"          shc R²={r2_per_clean['sigma_hc']:.4f}")
    print(f"  ZGOMOT σ={TEST_NOISE_LEVEL}:")
    print(f"          R²={r2_noisy:.4f} acc_Hc={acc_hc_noisy:.1%} combo={combo_noisy:.1%}")
    print(f"          shc R²={r2_per_noisy['sigma_hc']:.4f}")
    print(f"\n  Modele in: {MODELS_DIR}")
    print(f"{'='*60}\n")
