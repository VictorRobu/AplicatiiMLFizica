
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                               GradientBoostingRegressor)
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.decomposition import PCA
import warnings, os, json, time, joblib
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBRegressor
    XGBOOST_OK = True
except ImportError:
    XGBOOST_OK = False
    print("  [info] XGBoost nu e instalat.")


DATASET_DIR = 'preisach_6dist'
OUT_DIR = 'preisach_6dist_ml'
MODELS_DIR = f'{OUT_DIR}/saved_models'
SEED = 42; TEST_SIZE = 0.2; PCA_VAR = 0.99

os.makedirs(f'{OUT_DIR}/figures', exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def load_data():
    print(f"\n{'='*60}\n  Incarcare: {DATASET_DIR}/\n{'='*60}")
    H = np.load(f'{DATASET_DIR}/H_matrix.npy')
    M = np.load(f'{DATASET_DIR}/M_matrix.npy')
    df = pd.read_csv(f'{DATASET_DIR}/metadata.csv')
    print(f"  H: {H.shape} range=[{H.min():.2f}, {H.max():.2f}]")
    print(f"  M: {M.shape} range=[{M.min():.3f}, {M.max():.3f}]")
    print(f"  Materiale: {len(df)}")

    print(f"\n  Distributii Hc:")
    for dt, n in df['hc_dist_type'].value_counts().items():
        print(f"    {dt:<12} {n}")
    print(f"  Distributii Hi:")
    for dt, n in df['hi_dist_type'].value_counts().items():
        print(f"    {dt:<12} {n}")
    print(f"  Combinatii Hc x Hi:")
    cross = df.groupby(['hc_dist_type','hi_dist_type']).size().unstack(fill_value=0)
    print(cross.to_string())
    return H, M, df


def compute_metrics(y_true, y_pred):
    r2_per = [r2_score(y_true[i], y_pred[i]) for i in range(len(y_true))]
    return {
        'R2': float(np.mean(r2_per)),
        'R2_med': float(np.median(r2_per)),
        'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'MaxErr': float(np.max(np.abs(y_true - y_pred))),
    }


def get_models():
    models = {
        'Ridge': Ridge(alpha=1.0),
        'SVR': SVR(kernel='rbf', C=10, gamma='scale', epsilon=0.01),
        'ExtraTrees': ExtraTreesRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
        'RandomForest': RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
        'MLP': MLPRegressor(hidden_layer_sizes=(256,128,64), max_iter=500,
                             early_stopping=True, random_state=SEED),
        'KNN': KNeighborsRegressor(n_neighbors=5, weights='distance', n_jobs=-1),
        'GradBoost': GradientBoostingRegressor(n_estimators=200, max_depth=5,
                                                learning_rate=0.1, random_state=SEED),
    }
    if XGBOOST_OK:
        models['XGBoost'] = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1,
                                          random_state=SEED, n_jobs=-1, verbosity=0)
    return models


def wrap_multi(models):
    need_wrap = ['SVR','GradBoost']
    if XGBOOST_OK: need_wrap.append('XGBoost')
    return {name: MultiOutputRegressor(m, n_jobs=-1) if name in need_wrap else m
            for name, m in models.items()}


def build_best_model(name):
   
    if name == 'Ridge':
        return Ridge(alpha=1.0)
    elif name == 'SVR':
        return MultiOutputRegressor(SVR(kernel='rbf', C=10, gamma='scale', epsilon=0.01), n_jobs=-1)
    elif name == 'ExtraTrees':
        return ExtraTreesRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)
    elif name == 'RandomForest':
        return RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)
    elif name == 'MLP':
        return MLPRegressor(hidden_layer_sizes=(256,128,64), max_iter=500,
                             early_stopping=True, random_state=SEED)
    elif name == 'KNN':
        return KNeighborsRegressor(n_neighbors=5, weights='distance', n_jobs=-1)
    elif name == 'GradBoost':
        return MultiOutputRegressor(GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=SEED), n_jobs=-1)
    elif name == 'XGBoost':
        return MultiOutputRegressor(XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=SEED, n_jobs=-1, verbosity=0), n_jobs=-1)
    return None


def train_scenario(X, y, name, save_name=None, feature_names=None, X_ranges=None):
    print(f"\n{'='*60}\n  {name}\n  Input: {X.shape} Output: {y.shape}\n{'='*60}")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)

    pca_full = PCA(random_state=SEED); pca_full.fit(y_tr)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = min(int(np.searchsorted(cum, PCA_VAR)+1), min(y_tr.shape)-1, 50)
    pca = PCA(n_components=n_comp, random_state=SEED)
    y_tr_pca = pca.fit_transform(y_tr)
    print(f"  PCA: {n_comp} comp → {np.sum(pca.explained_variance_ratio_)*100:.1f}%\n")

    scX = StandardScaler(); scY = StandardScaler()
    X_tr_s = scX.fit_transform(X_tr); X_te_s = scX.transform(X_te)
    y_tr_s = scY.fit_transform(y_tr_pca)

    models = wrap_multi(get_models())
    results = {}

    print(f"  {'Model':<14} {'R²':>7} {'R²_med':>8} {'RMSE':>8} {'MAE':>8} {'Time':>6}")
    print(f"  {'-'*52}")

    for mname, model in models.items():
        t0 = time.time()
        model.fit(X_tr_s, y_tr_s)
        y_pred = pca.inverse_transform(scY.inverse_transform(model.predict(X_te_s)))
        m = compute_metrics(y_te, y_pred)
        m['time'] = round(time.time()-t0, 2)
        results[mname] = m
        print(f"  {mname:<14} {m['R2']:>7.4f} {m['R2_med']:>8.4f} {m['RMSE']:>8.4f} "
              f"{m['MAE']:>8.4f} {m['time']:>5}s")

    best = max(results, key=lambda k: results[k]['R2_med'])
    print(f"\n  Best: {best} (R2_med={results[best]['R2_med']:.4f})")

    if save_name:
        print(f"\n  Re-antrenare pe tot pentru salvare...")
        scX_full = StandardScaler(); scY_full = StandardScaler()
        pca_full2 = PCA(n_components=n_comp, random_state=SEED)
        y_pca = pca_full2.fit_transform(y)
        X_s = scX_full.fit_transform(X)
        y_s = scY_full.fit_transform(y_pca)

        final = build_best_model(best)
        final.fit(X_s, y_s)

        save_path = f'{MODELS_DIR}/{save_name}.joblib'
        joblib.dump({
            'model': final, 'model_name': best,
            'pca': pca_full2,
            'scaler_X': scX_full, 'scaler_y': scY_full,
            'feature_names': feature_names,
            'X_ranges': X_ranges,
            'n_points_total': y.shape[1],
            'R2_validation': results[best]['R2_med'],
        }, save_path)
        print(f"  ✓ Salvat: {save_path}")

    return results


if __name__ == '__main__':
    H_mat, M_mat, df = load_data()
    H = H_mat[0]

    X1_cols = ['hc_center','sigma_hc','sigma_hi',
                'hc_is_lognormal','hc_is_gaussian','hc_is_lorentzian',
                'hi_is_gaussian','hi_is_lorentzian']
    X1 = df[X1_cols].values
    X1_ranges = {
        'hc_center': [float(df['hc_center'].min()), float(df['hc_center'].max())],
        'sigma_hc':  [float(df['sigma_hc'].min()),  float(df['sigma_hc'].max())],
        'sigma_hi':  [float(df['sigma_hi'].min()),  float(df['sigma_hi'].max())],
    }

    
    X2_cols = ['Hc','Mr','Ms','area','squareness']
    X2 = df[X2_cols].values
    X2_ranges = {c: [float(df[c].min()), float(df[c].max())] for c in X2_cols}

    y = M_mat

    res1 = train_scenario(X1, y, 'S1: Params + Dist (8) → M(H)',
                          save_name='model_S1', feature_names=X1_cols, X_ranges=X1_ranges)
    res2 = train_scenario(X2, y, 'S2: Proprietati (5) → M(H)',
                          save_name='model_S2', feature_names=X2_cols, X_ranges=X2_ranges)

    
    np.save(f'{MODELS_DIR}/H_grid.npy', H)
    print(f"\n  ✓ {MODELS_DIR}/H_grid.npy")

    print(f"\n{'='*60}\n  REZUMAT\n{'='*60}")
    b1 = max(res1, key=lambda k: res1[k]['R2_med'])
    b2 = max(res2, key=lambda k: res2[k]['R2_med'])
    print(f"  S1 best: {b1} R2_med={res1[b1]['R2_med']:.4f}")
    print(f"  S2 best: {b2} R2_med={res2[b2]['R2_med']:.4f}")
    print(f"\n  Modele salvate in: {MODELS_DIR}/")
