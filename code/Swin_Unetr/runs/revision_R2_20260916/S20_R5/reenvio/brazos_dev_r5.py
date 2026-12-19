import os, sys
import numpy as np, pandas as pd
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, os.path.join(SW, 'runs', 'revision_R2_20260916', 'code'))
import comun_r5 as K
from stats_paired import find_opt_thr
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
yd, folds = (K.yd, K.folds)
OUT = os.path.join(K.S20, 'reenvio', 'brazos')
os.makedirs(OUT, exist_ok=True)
umbral = lambda o: float(np.mean([find_opt_thr(yd[vl], o[vl]) for _, vl in folds]))
logit = lambda p: np.log(np.clip(p, 1e-06, 1 - 1e-06) / (1 - np.clip(p, 1e-06, 1 - 1e-06)))

def s0(d):
    o = np.full(len(yd), np.nan)
    for k in range(5):
        z = np.load(os.path.join(K.S20, d, f'fin_s0_f{k}.npz'))
        assert (z['idx_k'] == folds[k][1]).all()
        o[z['idx_k']] = z['pred_k']
    assert np.isfinite(o).all()
    return o
XC = np.load(os.path.join(SW, 'runs', 'pretrained_R3', 'emb_region_ctfm.npz'))['X_dev']

def sonda():

    def oof_de(c):
        o = np.zeros(len(yd))
        for trn, vl in folds:
            sc = StandardScaler().fit(XC[trn])
            o[vl] = LogisticRegression(C=c, max_iter=5000, class_weight='balanced').fit(sc.transform(XC[trn]), yd[trn]).predict_proba(sc.transform(XC[vl]))[:, 1]
        return o
    sel = {c: matthews_corrcoef(yd, (oof_de(c) >= 0.5).astype(int)) for c in (0.0001, 0.001, 0.01, 0.1, 1.0)}
    return oof_de(max(sel, key=sel.get))
CT, RA = (logit(sonda()), logit(K.referencia('A_radiomics_RF')['oof'].mean(0)))

def fusion(p):
    X = np.column_stack([logit(p), CT, RA])
    o = np.zeros(len(yd))
    for trn, vl in folds:
        o[vl] = make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2, extrapolation='linear'), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced')).fit(X[trn], yd[trn]).predict_proba(X[vl])[:, 1]
    return o

def met(o, th, b=slice(None)):
    return np.array([matthews_corrcoef(yd[b], (o[b] >= th).astype(int)), roc_auc_score(yd[b], o[b])])
P = {'referencia_s0_solo': s0(os.path.join('ft', 'C2_rc', 's0_solo'))}
for n, d in (('dosisbaja', 'C2_rc_dosisbaja'), ('escala', 'C2_rc_escala')):
    if os.path.exists(os.path.join(K.S20, 'ft', d, 'fin_s0_f4.npz')):
        P[n] = s0(os.path.join('ft', d))
    else:
        print(f'{n}: aún sin fin_s0_f4, se omite', flush=True)
rng = np.random.default_rng(0)
B = [rng.integers(0, len(yd), len(yd)) for _ in range(2000)]
filas = []
for nivel in ('perikan', 'fusion'):
    S = P if nivel == 'perikan' else {k: fusion(v) for k, v in P.items()}
    r = S['referencia_s0_solo']
    tr = umbral(r)
    mr = met(r, tr)
    for n, o in S.items():
        th = umbral(o)
        m = met(o, th)
        d = np.array([met(o, th, b) - met(r, tr, b) for b in B]) if n != 'referencia_s0_solo' else np.zeros((1, 2))
        filas.append(dict(nivel=nivel, brazo=n, mcc_oof=m[0], auc_oof=m[1], auc144_oof=roc_auc_score(yd[K.IO], o[K.IO]), d_mcc=m[0] - mr[0], d_mcc_lo=np.percentile(d[:, 0], 2.5), d_mcc_hi=np.percentile(d[:, 0], 97.5), d_auc=m[1] - mr[1], d_auc_lo=np.percentile(d[:, 1], 2.5), d_auc_hi=np.percentile(d[:, 1], 97.5), d_auc144=roc_auc_score(yd[K.IO], o[K.IO]) - roc_auc_score(yd[K.IO], r[K.IO])))
R = pd.DataFrame(filas)
R.to_csv(os.path.join(OUT, 'cribado.csv'), index=False)
pd.set_option('display.width', 250)
print(R.round(3).to_string(index=False))
print('BRAZOS_DEV_LISTO', flush=True)
