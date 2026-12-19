import json, os, sys
import numpy as np
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, os.path.join(SW, 'runs', 'revision_R2_20260916', 'code'))
import comun_r5 as K
from stats_paired import find_opt_thr
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
yd, folds = (K.yd, K.folds)
logit = lambda p: np.log(np.clip(p, 1e-06, 1 - 1e-06) / (1 - np.clip(p, 1e-06, 1 - 1e-06)))
umbral = lambda o: float(np.mean([find_opt_thr(yd[vl], o[vl]) for _, vl in folds]))

def s0(d):
    o = np.full(len(yd), np.nan)
    for k in range(5):
        z = np.load(os.path.join(K.S20, d, f'fin_s0_f{k}.npz'))
        assert (z['idx_k'] == folds[k][1]).all()
        o[z['idx_k']] = z['pred_k']
    assert np.isfinite(o).all()
    return o

def sonda():
    z = np.load(os.path.join(SW, 'runs', 'pretrained_R3', 'emb_region_ctfm.npz'))
    X = z['X_dev']

    def oof_de(c):
        o = np.zeros(len(yd))
        for trn, vl in folds:
            sc = StandardScaler().fit(X[trn])
            o[vl] = LogisticRegression(C=c, max_iter=5000, class_weight='balanced').fit(sc.transform(X[trn]), yd[trn]).predict_proba(sc.transform(X[vl]))[:, 1]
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
RC = os.path.join('ft', 'C2_rc') if os.path.exists(os.path.join(K.S20, 'ft', 'C2_rc', 'fin_s0_f4.npz')) else os.path.join('ft', 'C2_rc', 's0_solo')
P = {'actual': s0(os.path.join('ft', 'C2')), 'corregida': s0(RC)}
F = {k: fusion(v) for k, v in P.items()}
rng = np.random.default_rng(0)
B = [rng.integers(0, len(yd), len(yd)) for _ in range(2000)]
out = {}
for nombre, D in (('perikan', P), ('fusion', F)):
    ta, tc = (umbral(D['actual']), umbral(D['corregida']))
    ma, mc = (met(D['actual'], ta), met(D['corregida'], tc))
    d = np.array([met(D['corregida'], tc, b) - met(D['actual'], ta, b) for b in B])
    out[nombre] = dict(mcc_actual=ma[0], mcc_corregida=mc[0], d_mcc=mc[0] - ma[0], d_mcc_ic=list(np.percentile(d[:, 0], [2.5, 97.5])), auc_actual=ma[1], auc_corregida=mc[1], d_auc=mc[1] - ma[1], d_auc_ic=list(np.percentile(d[:, 1], [2.5, 97.5])), auc144_actual=roc_auc_score(yd[K.IO], D['actual'][K.IO]), auc144_corregida=roc_auc_score(yd[K.IO], D['corregida'][K.IO]))
out['regla'] = 'adoptar la rejilla corregida si la fusión no baja más de 0.01 de MCC OOF (semilla 0, solo desarrollo)'
out['adoptar'] = bool(out['fusion']['d_mcc'] >= -0.01)
out['fuente_corregida'] = RC
json.dump(out, open(os.path.join(K.S20, 'reenvio', 'rejilla_decision.json'), 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=lambda x: round(float(x), 4)), flush=True)
print('DECISION_REJILLA_LISTA', flush=True)
