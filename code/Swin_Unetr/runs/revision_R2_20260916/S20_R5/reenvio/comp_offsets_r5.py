import argparse, json, os, sys, time
import numpy as np
ap = argparse.ArgumentParser()
A = ap.parse_args()
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
R2 = os.path.join(SW, 'runs', 'revision_R2_20260916')
S20 = os.path.join(R2, 'S20_R5')
src = open(os.path.join(S20, 'metricas_umbral_20260929', 'metricas_umbral_r5.py'), encoding='utf-8').read()
exec(compile(src.split('# ───────────────────────────── métodos (orden de presentación)')[0], 'metricas_umbral_defs', 'exec'))
sys.argv = [sys.argv[0], '--metodo', 'nodulex', '--rf-jobs', '16', '--seeds', '0']
src2 = open(os.path.join(R2, 'code', 'sota_pliegue_r3.py'), encoding='utf-8').read()
exec(compile(src2.split('# ─────────────────────────────────────────────────────────────────────────────────────────────── NoduleX')[0], 'sota_pliegue_defs', 'exec'))
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
yd, folds = (K.yd, K.folds)
t0 = time.time()
OUT = os.path.join(S20, 'attn', 'comp')
os.makedirs(OUT, exist_ok=True)
logit = lambda p: np.log(np.clip(p, 1e-06, 1 - 1e-06) / (1 - np.clip(p, 1e-06, 1 - 1e-06)))
CA = os.path.join(S20, 'reenvio', 'ctfm_aug')
E1 = np.load(os.path.join(CA, 'emb_dev_aug.npy')).astype(np.float32)
E2 = np.load(os.path.join(CA, 'emb_dev_aug2.npy')).astype(np.float32)
nT = len(E1)
Rd, Rt, Rc = radiomicas()
hpA = json.load(open(os.path.join(BASE, 'eval_A_radiomics_RF.json')))['best_params']
assert (y_dev == yd).all() and len(Rd) == len(yd)

def ct(trn, vl):
    Xtr = np.vstack([E1[:, trn].reshape(-1, E1.shape[2]), E2[:, trn].reshape(-1, E2.shape[2])])
    ytr = np.tile(yd[trn], 2 * nT)
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(C=0.001, max_iter=5000, class_weight='balanced').fit(sc.transform(Xtr), ytr)
    return np.mean([lr.predict_proba(sc.transform(E1[j, vl]))[:, 1] for j in range(nT)], 0)

def rf(trn, vl, sem):
    imp = imputador(Rd[trn])
    m = RandomForestClassifier(**cast_rf(hpA), n_jobs=16, random_state=sem).fit(imp(Rd[trn]), yd[trn])
    return m.predict_proba(imp(Rd[vl]))[:, 1]
o = np.zeros(len(yd))
for trn, vl in folds:
    o[vl] = ct(trn, vl)
d = float(np.abs(o - np.load(os.path.join(CA, 'sonda_aug32_oof.npz'))['oof']).max())
print(f'control: sonda aug32 con los pliegues externos |Δp| máx {d:.1e} ({time.time() - t0:.0f} s)', flush=True)
assert d < 0.0001
OFF = np.full((5, len(yd)), np.nan)
CTI = np.full((5, len(yd)), np.nan)
RAI = np.full((5, len(yd)), np.nan)
for k in range(5):
    Tk = folds[k][0]
    internos = [j for j in range(5) if j != k]
    for j in internos:
        vl = folds[j][1]
        trn = np.setdiff1d(Tk, vl)
        assert not np.isin(folds[k][1], trn).any()
        CTI[k, vl] = ct(trn, vl)
        RAI[k, vl] = rf(trn, vl, 100 * k + j)
    X = np.column_stack([logit(CTI[k, Tk]), logit(RAI[k, Tk])])
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(X, yd[Tk])
    OFF[k, Tk] = lr.decision_function(X)
    print(f'  pliegue {k}: coeficientes CT-FM {lr.coef_[0, 0]:.2f}, radiómica {lr.coef_[0, 1]:.2f}; AUC interno del punto de partida {roc_auc_score(yd[Tk], OFF[k, Tk]):.3f} ({time.time() - t0:.0f} s)', flush=True)
assert all((np.isnan(OFF[k, folds[k][1]]).all() and np.isfinite(OFF[k, folds[k][0]]).all() for k in range(5)))
np.savez(os.path.join(OUT, 'offsets.npz'), off=OFF, ct_inner=CTI, ra_inner=RAI)
print(f'COMP_OFFSETS_LISTO ({(time.time() - t0) / 60:.1f} min)', flush=True)
