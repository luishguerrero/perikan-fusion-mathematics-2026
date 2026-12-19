import os, sys, time
import numpy as np, pandas as pd
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, os.path.join(SW, 'runs', 'revision_R2_20260916', 'code'))
import comun_r5 as K
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
t0 = time.time()
yd, folds = (K.yd, K.folds)
FD = os.path.join(K.S20, 'reenvio', 'fusion_definitiva')
OUT = os.path.join(FD, 'lndb')
os.makedirs(OUT, exist_ok=True)
LDB = os.path.join(K.S20, 'reenvio', 'lndb')
CA = os.path.join(K.S20, 'reenvio', 'ctfm_aug')
FIL = pd.read_csv(os.path.join(K.S20, 'lndb', 'prep', 'filas.csv'))
ids = FIL['NoduleID'].values.astype(str)
NL = len(ids)
logit = lambda p: np.log(np.clip(p, 1e-06, 1 - 1e-06) / (1 - np.clip(p, 1e-06, 1 - 1e-06)))

def perikan():
    d = os.path.join(K.S20, 'ft', 'C2_rc')
    oof, tst = ([], [])
    for s in K.SEMILLAS:
        o = np.full(len(yd), np.nan)
        t = []
        for k in range(5):
            z = np.load(os.path.join(d, f'fin_s{s}_f{k}.npz'))
            assert (z['idx_k'] == folds[k][1]).all()
            o[z['idx_k']] = z['pred_k']
            t.append(z['pred_te'])
        oof.append(o)
        tst.append(np.mean(t, 0))
    z = np.load(os.path.join(LDB, 'pred_perikan5_rc.npz'))
    assert (z['NoduleID'].astype(str) == ids).all() and np.isfinite(z['P']).all()
    return (np.mean(oof, 0), np.mean(tst, 0).astype(float), z['P'].mean((0, 1)))

def sonda_aug32(C=0.001):
    E1 = np.load(os.path.join(CA, 'emb_dev_aug.npy')).astype(np.float32)
    E2 = np.load(os.path.join(CA, 'emb_dev_aug2.npy')).astype(np.float32)
    ET = np.load(os.path.join(CA, 'emb_test_aug.npy')).astype(np.float32)
    EL = np.load(os.path.join(CA, 'emb_lndb_aug.npy'), mmap_mode='r')
    nT = len(E1)
    assert EL.shape[:2] == (16, NL)
    o = np.zeros(len(yd))
    pt, pl = ([], [])
    for trn, vl in folds:
        Xtr = np.vstack([E1[:, trn].reshape(-1, E1.shape[2]), E2[:, trn].reshape(-1, E2.shape[2])])
        ytr = np.tile(yd[trn], 2 * nT)
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(C=C, max_iter=5000, class_weight='balanced').fit(sc.transform(Xtr), ytr)
        del Xtr
        o[vl] = np.mean([lr.predict_proba(sc.transform(E1[j, vl]))[:, 1] for j in range(nT)], 0)
        pt.append(np.mean([lr.predict_proba(sc.transform(ET[j]))[:, 1] for j in range(nT)], 0))
        pl.append(np.mean([lr.predict_proba(sc.transform(np.asarray(EL[j], np.float32)))[:, 1] for j in range(nT)], 0))
    d = float(np.abs(o - np.load(os.path.join(CA, 'sonda_aug32_oof.npz'))['oof']).max())
    print(f'control 1: sonda aug32 |Δp| máx {d:.1e}', flush=True)
    assert d < 0.0001
    return (o, np.mean(pt, 0), np.mean(pl, 0))
zf = np.load(os.path.join(LDB, 'fuentes_pred.npz'))
assert (zf['NoduleID'].astype(str) == ids).all()
ra = K.referencia('A_radiomics_RF')
F = {'PeriKAN': perikan(), 'CT-FM': sonda_aug32(), 'CT-FM sin aumentar': (zf['ctfm_oof'], zf['ctfm_test'], zf['ctfm']), 'Radiomica': (ra['oof'].mean(0), ra['test'].mean(0).astype(float), zf['radiomica'].mean(0))}
for n, v in F.items():
    assert all((np.isfinite(x).all() for x in v)), n
ZT = np.load(os.path.join(FD, 'pred_test.npz'))
NT = list(ZT['nombres'])
for n in F:
    i = NT.index(n)
    d = max(np.abs(F[n][0] - ZT['oof'][i]).max(), np.abs(F[n][1] - ZT['test'][i]).max())
    print(f'control 2a: fuente {n:22s} reajustada frente a la evaluada, |Δp| máx {d:.1e}', flush=True)
    assert d < 0.0001, (n, d)
    F[n] = (ZT['oof'][i].astype(float), ZT['test'][i].astype(float), F[n][2])
META = {'RL': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced')), 'KAN': lambda: make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2, extrapolation='linear'), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced'))}

def meta(fu, mk):
    Xo, Xt, XL = (np.column_stack([logit(F[f][i]) for f in fu]) for i in range(3))
    o = np.zeros(len(yd))
    for trn, vl in folds:
        o[vl] = mk().fit(Xo[trn], yd[trn]).predict_proba(Xo[vl])[:, 1]
    m = mk().fit(Xo, yd)
    return (o, m.predict_proba(Xt)[:, 1], m.predict_proba(XL)[:, 1])
DEF = ['PeriKAN', 'CT-FM', 'Radiomica']
R = {n: F[n] for n in F}
R['KAN[' + '+'.join(DEF) + ']'] = meta(DEF, META['KAN'])
R['RL[' + '+'.join(DEF) + ']'] = meta(DEF, META['RL'])
R['media[' + '+'.join(DEF) + ']'] = tuple((np.mean([F[f][i] for f in DEF], 0) for i in range(3)))
SA = ['PeriKAN', 'CT-FM sin aumentar', 'Radiomica']
R['KAN[' + '+'.join(SA) + ']'] = meta(SA, META['KAN'])
for n, (o, t, _) in R.items():
    i = NT.index(n)
    d = max(np.abs(o - ZT['oof'][i]).max(), np.abs(t - ZT['test'][i]).max())
    print(f'control 2: {n:50s} reproduce OOF y test de LIDC, |Δp| máx {d:.1e}', flush=True)
    assert d < 1e-09, (n, d)
nom = list(R)
np.savez(os.path.join(OUT, 'pred_lndb.npz'), NoduleID=ids, nombres=np.array(nom), oof=np.array([R[k][0] for k in nom]), lndb=np.array([R[k][2] for k in nom]))
print(f'FUSION_LNDB_LISTA ({(time.time() - t0) / 60:.1f} min; {NL} nódulos; SIN evaluar)', flush=True)
