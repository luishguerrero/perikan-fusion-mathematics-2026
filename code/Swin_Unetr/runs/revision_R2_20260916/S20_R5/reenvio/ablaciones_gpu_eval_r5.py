import json, os, sys
import numpy as np, pandas as pd
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
R2 = os.path.join(SW, 'runs', 'revision_R2_20260916')
S20 = os.path.join(R2, 'S20_R5')
src = open(os.path.join(S20, 'metricas_umbral_20260929', 'metricas_umbral_r5.py'), encoding='utf-8').read()
exec(compile(src.split('# ───────────────────────────── métodos (orden de presentación)')[0], 'metricas_umbral_defs', 'exec'))
sys.argv = [sys.argv[0], '--metodo', 'nodulex', '--rf-jobs', '16', '--seeds', '0,1,2,3,4']
src2 = open(os.path.join(R2, 'code', 'sota_pliegue_r3.py'), encoding='utf-8').read()
exec(compile(src2.split('# ─────────────────────────────────────────────────────────────────────────────────────────────── NoduleX')[0], 'sota_pliegue_defs', 'exec'))
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline
yd, yt, folds = (K.yd, K.yt, K.folds)
logit = lambda p: np.log(np.clip(p, 1e-06, 1 - 1e-06) / (1 - np.clip(p, 1e-06, 1 - 1e-06)))

def s0(d):
    o = np.full(len(yd), np.nan)
    t = []
    for k in range(5):
        z = np.load(os.path.join(S20, d, f'fin_s0_f{k}.npz'))
        assert (z['idx_k'] == folds[k][1]).all()
        o[z['idx_k']] = z['pred_k']
        t.append(z['pred_te'])
    assert np.isfinite(o).all()
    return (o, np.mean(t, 0))
D = fm('ctfm')
CT = (D['oof'][0], D['test'][0])
D = ref('A_radiomics_RF')
RA = (D['oof'].mean(0), D['test'].mean(0).astype(float))

def rad_sin_copias():
    Rd, Rt, Rc = radiomicas()
    hpA = json.load(open(os.path.join(BASE, 'eval_A_radiomics_RF.json')))['best_params']
    OO, TT = ([], [])
    for s in (0, 1, 2, 3, 4):
        oof = np.zeros(len(yd))
        tp = []
        for fi, (tr, vl) in enumerate(folds):
            imp = imputador(Rd[tr])
            m = RandomForestClassifier(**cast_rf(hpA), n_jobs=16, random_state=s * 100 + fi).fit(imp(Rd[tr]), y_dev[tr])
            oof[vl] = m.predict_proba(imp(Rd[vl]))[:, 1]
            tp.append(m.predict_proba(imp(Rt))[:, 1])
        OO.append(oof)
        TT.append(np.mean(tp, 0))
    return (np.mean(OO, 0), np.mean(TT, 0))

def fusion(P, R):
    Xo = np.column_stack([logit(P[0]), logit(CT[0]), logit(R[0])])
    Xt = np.column_stack([logit(P[1]), logit(CT[1]), logit(R[1])])
    mk = lambda: make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2, extrapolation='linear'), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced'))
    o = np.zeros(len(yd))
    for trn, vl in folds:
        o[vl] = mk().fit(Xo[trn], yd[trn]).predict_proba(Xo[vl])[:, 1]
    return (o, mk().fit(Xo, yd).predict_proba(Xt)[:, 1])
REF = s0(os.path.join('ft', 'C2_rc', 's0_solo'))
FREF = fusion(REF, RA)
RSC = None
I42 = np.array(K.I42)
BD = np.random.default_rng(0).integers(0, len(yd), (2000, len(yd)))
filas = []

def bloque(nombre, nivel, o, t, o0, t0):
    th, th0 = (umbral(o), umbral(o0))
    f = dict(ablacion=nombre, nivel=nivel)
    e, e0 = (met(yd, o, th), met(yd, o0, th0))
    f.update(dev_mcc=e['mcc'], dev_acc=e['acc'], dev_auc=roc_auc_score(yd, o), dev_auc144=roc_auc_score(yd[K.IO], o[K.IO]))
    B, B0 = (rapido(yd, (o >= th).astype(int), BD), rapido(yd, (o0 >= th0).astype(int), BD))
    f['dev_d_mcc'] = e['mcc'] - e0['mcc']
    f['dev_d_mcc_lo'], f['dev_d_mcc_hi'] = pct(B['mcc'] - B0['mcc'])
    da = [roc_auc_score(yd[b], o[b]) - roc_auc_score(yd[b], o0[b]) for b in BD[:1000]]
    f['dev_d_auc'] = f['dev_auc'] - roc_auc_score(yd, o0)
    f['dev_d_auc_lo'], f['dev_d_auc_hi'] = pct(da)
    e, e0 = (met(yt, t, th), met(yt, t0, th0))
    f.update(test_auc=roc_auc_score(yt, t), test_acc=e['acc'], test_sens=e['sens'], test_spec=e['spec'], test_mcc=e['mcc'], test_auc478=K.auc_pares(t))
    B, B0 = (rapido(yt, (t >= th).astype(int), I42), rapido(yt, (t0 >= th0).astype(int), I42))
    for c in ('acc', 'mcc'):
        f[f'test_d_{c}'] = e[c] - e0[c]
        f[f'test_d_{c}_lo'], f[f'test_d_{c}_hi'] = pct(B[c] - B0[c])
    dt = [roc_auc_score(yt[i], t[i]) - roc_auc_score(yt[i], t0[i]) for i in I42]
    f['test_d_auc'] = f['test_auc'] - roc_auc_score(yt, t0)
    f['test_d_auc_lo'], f['test_d_auc_hi'] = pct(dt)
    filas.append(f)
bloque('referencia (PeriKAN definitiva s0)', 'fusión', *FREF, *FREF)
bloque('referencia (PeriKAN definitiva s0)', 'PeriKAN sola', *REF, *REF)
for ab in ('sin_aumento', 'sin_intensidad', 'sin_geo'):
    d = os.path.join('ft', f'C2_rc_{ab}')
    if not os.path.exists(os.path.join(S20, d, 'fin_s0_f4.npz')):
        print(f'{ab}: aún no termina', flush=True)
        continue
    P = s0(d)
    if ab == 'sin_aumento' and RSC is None:
        RSC = rad_sin_copias()
    bloque(ab, 'fusión', *fusion(P, RSC if ab == 'sin_aumento' else RA), *FREF)
    bloque(ab, 'PeriKAN sola', *P, *REF)
T = pd.DataFrame(filas)
os.makedirs(os.path.join(S20, 'reenvio', 'ablaciones', 'C2_rc'), exist_ok=True)
T.to_csv(os.path.join(S20, 'reenvio', 'ablaciones', 'C2_rc', 'ablaciones_gpu.csv'), index=False)
pd.set_option('display.width', 260)
pd.set_option('display.max_columns', 30)
print(T[['ablacion', 'nivel', 'dev_mcc', 'dev_auc', 'dev_auc144', 'test_auc', 'test_acc', 'test_mcc', 'test_auc478']].round(3).to_string(index=False), flush=True)
fmt = lambda r, p: f"{r[p]:+.3f} [{r[p + '_lo']:+.3f},{r[p + '_hi']:+.3f}]"
print(pd.DataFrame([dict(ablacion=r.ablacion, nivel=r.nivel, dev_mcc=fmt(r, 'dev_d_mcc'), dev_auc=fmt(r, 'dev_d_auc'), test_auc=fmt(r, 'test_d_auc'), test_acc=fmt(r, 'test_d_acc'), test_mcc=fmt(r, 'test_d_mcc')) for _, r in T.iterrows() if not r.ablacion.startswith('referencia')]).to_string(index=False), flush=True)
print('ABLACIONES_GPU_EVAL_LISTA', flush=True)
