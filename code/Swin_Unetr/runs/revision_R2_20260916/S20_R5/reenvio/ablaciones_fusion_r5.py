import argparse, json, os, sys, time
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument('--perikan', default='C2')
ap.add_argument('--perikan-sin-aum', default=None)
A = ap.parse_args()
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
R2 = os.path.join(SW, 'runs', 'revision_R2_20260916')
S20 = os.path.join(R2, 'S20_R5')
src = open(os.path.join(S20, 'metricas_umbral_20260929', 'metricas_umbral_r5.py'), encoding='utf-8').read()
exec(compile(src.split('# ───────────────────────────── métodos (orden de presentación)')[0], 'metricas_umbral_defs', 'exec'))
sys.argv = [sys.argv[0], '--metodo', 'nodulex', '--rf-jobs', '16', '--seeds', '0,1,2,3,4']
src2 = open(os.path.join(R2, 'code', 'sota_pliegue_r3.py'), encoding='utf-8').read()
exec(compile(src2.split('# ─────────────────────────────────────────────────────────────────────────────────────────────── NoduleX')[0], 'sota_pliegue_defs', 'exec'))
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline
yd, yt, folds = (K.yd, K.yt, K.folds)
OUTA = os.path.join(S20, 'reenvio', 'ablaciones', A.perikan)
os.makedirs(OUTA, exist_ok=True)
logit = lambda p: np.log(np.clip(p, 1e-06, 1 - 1e-06) / (1 - np.clip(p, 1e-06, 1 - 1e-06)))
t00 = time.time()
L25 = os.path.join(S20, 'luna25')
FIL = pd.read_csv(os.path.join(L25, 'prep', 'filas.csv'))
ids = FIL['NoduleID'].values.astype(str)
zfu = np.load(os.path.join(S20, 'reenvio', 'luna25', 'fuentes_pred.npz'))
assert (zfu['NoduleID'] == ids).all()

def perikan(dirrel, luna):
    D = fin(dirrel)
    s0 = list(D['seeds']).index(0)
    PL = None
    if luna is not None:
        z = np.load(luna)
        assert (z['NoduleID'] == ids).all()
        PL = z['P'].mean(0)
    return (D['oof'].mean(0), D['test'].mean(0).astype(float), D['oof'][s0], PL)

def mean_src(D):
    return (D['oof'].mean(0), D['test'].mean(0).astype(float), D['oof'].mean(0), None)
LUNA_P = {'C2': os.path.join(S20, 'reenvio', 'luna25', 'pred_c2_s0.npz'), 'C2_rc': os.path.join(S20, 'reenvio', 'luna25', 'pred_c2_rc_s0.npz')}
SRC = {'PeriKAN': perikan(f'ft/{A.perikan}', LUNA_P.get(A.perikan) if os.path.exists(LUNA_P.get(A.perikan, '')) else None)}
D = fm('ctfm')
assert np.allclose(zfu['ctfm_oof'], D['oof'][0])
SRC['CT-FM'] = (D['oof'][0], D['test'][0], D['oof'][0], zfu['ctfm'])
D = ref('A_radiomics_RF')
SRC['Radiómica'] = (D['oof'].mean(0), D['test'].mean(0).astype(float), D['oof'].mean(0), zfu['radiomica'].mean(0))
SRC['PeriKAN sin fine-tuning (C1)'] = mean_src(fin('cabeza/C1'))
for op in ('GAP', 'GeM-p3', 'SoftPool', 'MHA-4h', 'Flatten'):
    SRC[f'{op} + KAN (congelado)'] = mean_src(celda(op, 'KAN'))
if A.perikan_sin_aum:
    SRC['PeriKAN sin aumentación'] = perikan(A.perikan_sin_aum, None)

def rad_sin_copias():
    Rd, Rt, Rc = radiomicas()
    hpA = json.load(open(os.path.join(BASE, 'eval_A_radiomics_RF.json')))['best_params']
    RL = pd.read_csv(os.path.join(S20, 'reenvio', 'luna25', 'radiomica.csv'))
    assert (RL['NoduleID'].values == ids).all()
    XR = RL[[c for c in RL.columns if c != 'NoduleID']].values.astype(np.float64)
    OO, TT, LL = ([], [], [])
    for s in (0, 1, 2, 3, 4):
        oof = np.zeros(len(yd))
        tp, lp = ([], [])
        for fi, (tr, vl) in enumerate(folds):
            imp = imputador(Rd[tr])
            rf = RandomForestClassifier(**cast_rf(hpA), n_jobs=16, random_state=s * 100 + fi).fit(imp(Rd[tr]), y_dev[tr])
            oof[vl] = rf.predict_proba(imp(Rd[vl]))[:, 1]
            tp.append(rf.predict_proba(imp(Rt))[:, 1])
            lp.append(rf.predict_proba(imp(XR))[:, 1])
        OO.append(oof)
        TT.append(np.mean(tp, 0))
        LL.append(np.mean(lp, 0))
    return (np.mean(OO, 0), np.mean(TT, 0), np.mean(OO, 0), np.mean(LL, 0))
SRC['Radiómica sin copias'] = rad_sin_copias()
print(f'fuentes listas ({time.time() - t00:.0f} s): {list(SRC)}', flush=True)
HEADS = {'KAN': lambda r=0: make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2, extrapolation='linear'), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced')), 'RL': lambda r=0: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced')), 'MLP': lambda r=0: make_pipeline(StandardScaler(), MLPClassifier(max_iter=2000, random_state=r))}
REPS = {'KAN': 1, 'RL': 1, 'MLP': 5}

def ajusta(head, X, y, Xs):
    return np.mean([HEADS[head](r).fit(X, y).predict_proba(Xs)[:, 1] for r in range(REPS[head])], 0)

def fusion(fuentes, head='KAN'):
    S = [SRC[f] for f in fuentes]
    Xo = np.column_stack([logit(s[0]) for s in S])
    Xt = np.column_stack([logit(s[1]) for s in S])
    o = np.zeros(len(yd))
    for trn, vl in folds:
        o[vl] = ajusta(head, Xo[trn], yd[trn], Xo[vl])
    t = ajusta(head, Xo, yd, Xt)
    L = oL = None
    if all((s[3] is not None for s in S)):
        X0 = np.column_stack([logit(s[2]) for s in S])
        XL = np.column_stack([logit(s[3]) for s in S])
        oL = np.zeros(len(yd))
        for trn, vl in folds:
            oL[vl] = ajusta(head, X0[trn], yd[trn], X0[vl])
        L = ajusta(head, X0, yd, XL)
    return dict(oof=o, test=t, oof_s0=oL, luna=L)
BASEF = ['PeriKAN', 'CT-FM', 'Radiómica']
CFG = [('Fusión completa (KAN)', 'referencia', BASEF, 'KAN', None), ('Sin PeriKAN', 'fuentes', ['CT-FM', 'Radiómica'], 'KAN', 'Fusión completa (KAN)'), ('Sin CT-FM', 'fuentes', ['PeriKAN', 'Radiómica'], 'KAN', 'Fusión completa (KAN)'), ('Sin radiómica', 'fuentes', ['PeriKAN', 'CT-FM'], 'KAN', 'Fusión completa (KAN)'), ('Cabeza MLP', 'cabeza', BASEF, 'MLP', 'Fusión completa (KAN)'), ('Cabeza regresión logística', 'cabeza', BASEF, 'RL', 'Fusión completa (KAN)'), ('PeriKAN sin fine-tuning', 'fine-tuning', ['PeriKAN sin fine-tuning (C1)', 'CT-FM', 'Radiómica'], 'KAN', 'Fusión completa (KAN)')]
CFG += [(f'Agregación {op} (congelado)', 'agregación', [f'{op} + KAN (congelado)', 'CT-FM', 'Radiómica'], 'KAN', 'PeriKAN sin fine-tuning') for op in ('GAP', 'GeM-p3', 'SoftPool', 'MHA-4h', 'Flatten')]
CFG += [('Radiómica sin copias verificadas', 'aumentación (parcial)', ['PeriKAN', 'CT-FM', 'Radiómica sin copias'], 'KAN', 'Fusión completa (KAN)')]
if A.perikan_sin_aum:
    CFG += [('Sin aumentación', 'aumentación', ['PeriKAN sin aumentación', 'CT-FM', 'Radiómica sin copias'], 'KAN', 'Fusión completa (KAN)')]
R = {n: fusion(f, h) for n, _, f, h, _ in CFG}
print(f'fusiones listas ({time.time() - t00:.0f} s)', flush=True)
if A.perikan == 'C2':
    ZF = np.load(os.path.join(S20, 'reenvio', 'fusion', 'pred_test.npz'))
    NF = list(ZF['nombres'])
    i = NF.index('KAN[PeriKAN+CT-FM+Radiomica]')
    ZL = np.load(os.path.join(S20, 'reenvio', 'fusion', 'pred_luna25.npz'))
    f0 = R['Fusión completa (KAN)']
    assert np.abs(f0['oof'] - ZF['oof'][i]).max() < 1e-09 and np.abs(f0['test'] - ZF['test'][i]).max() < 1e-09, 'no reproduce pred_test.npz'
    assert np.abs(f0['luna'] - ZL['luna25']).max() < 1e-09 and np.abs(f0['oof_s0'] - ZL['oof_s0']).max() < 1e-09, 'no reproduce pred_luna25.npz'
    print('control: la fusión completa reproduce pred_test.npz (OOF y test) y pred_luna25.npz', flush=True)
lab = pd.read_csv(os.path.join(SW, 'datos_externos', 'LUNA25', 'LUNA25_Public_Training_Development_Data.csv')).groupby('NoduleID')['label'].first()
yl = lab.loc[ids].values.astype(int)
dl = FIL['diam_etapa1'].values.astype(float)
okd = np.isfinite(dl)
up, inv = np.unique(FIL['PatientID'].values.astype(str), return_inverse=True)
rng = np.random.default_rng(11)
WB = np.array([np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up))[inv] for _ in range(5000)], float)

def auc_boot(y, s, W):
    o = np.argsort(s, kind='mergesort')
    s_, y_, W_ = (s[o], y[o], W[:, o])
    _, ini = np.unique(s_, return_index=True)
    gn = np.add.reduceat(W_ * (y_ == 0), ini, axis=1)
    gp = np.add.reduceat(W_ * (y_ == 1), ini, axis=1)
    return (gp * (np.cumsum(gn, axis=1) - gn + 0.5 * gn)).sum(1) / np.maximum(gp.sum(1) * gn.sum(1), 1e-12)
I42 = np.array(K.I42)
rng0 = np.random.default_rng(0)
BD = rng0.integers(0, len(yd), (2000, len(yd)))
CL = ['acc', 'sens', 'spec', 'f1_macro', 'mcc']
filas, difs, CACHE = ([], [], {})
for n, grupo, fu, h, frente in CFG:
    r = R[n]
    th = umbral(r['oof'])
    f = dict(ablacion=n, grupo=grupo, fuentes=' + '.join(fu), cabeza=h, umbral=th)
    e = met(yd, r['oof'], th)
    f.update({f'dev_{c}': e[c] for c in CL})
    f['dev_auc'] = roc_auc_score(yd, r['oof'])
    f['dev_auc144'] = roc_auc_score(yd[K.IO], r['oof'][K.IO])
    e = met(yt, r['test'], th)
    f.update({f'test_{c}': e[c] for c in CL})
    f['test_auc'] = roc_auc_score(yt, r['test'])
    f['test_auc478'] = K.auc_pares(r['test'])
    CACHE[n] = dict(th=th, dev=(r['oof'] >= th).astype(int), test=(r['test'] >= th).astype(int))
    if r['luna'] is not None:
        tl = umbral(r['oof_s0'])
        CACHE[n]['tl'] = tl
        for sub, m in (('luna_cd', okd), ('luna_todos', np.ones(len(yl), bool))):
            e = met(yl[m], r['luna'][m], tl)
            f.update({f'{sub}_{c}': e[c] for c in CL})
            f[f'{sub}_auc'] = roc_auc_score(yl[m], r['luna'][m])
            CACHE[n][sub] = (r['luna'][m] >= tl).astype(int)
    filas.append(f)
    if frente is None:
        continue
    r0, c0 = (R[frente], CACHE[frente])
    d = dict(ablacion=n, frente_a=frente)
    Bd = {k: v for k, v in rapido(yd, CACHE[n]['dev'], BD).items()}
    B0 = rapido(yd, c0['dev'], BD)
    da = np.array([roc_auc_score(yd[b], r['oof'][b]) - roc_auc_score(yd[b], r0['oof'][b]) for b in BD[:1000]])
    for c in ('mcc', 'acc'):
        d[f'dev_d_{c}'] = f[f'dev_{c}'] - [x for x in filas if x['ablacion'] == frente][0][f'dev_{c}']
        d[f'dev_d_{c}_lo'], d[f'dev_d_{c}_hi'] = pct(Bd[c] - B0[c])
    d['dev_d_auc'] = f['dev_auc'] - roc_auc_score(yd, r0['oof'])
    d['dev_d_auc_lo'], d['dev_d_auc_hi'] = pct(da)
    Bt = rapido(yt, CACHE[n]['test'], I42)
    B0 = rapido(yt, c0['test'], I42)
    dt = np.array([roc_auc_score(yt[i], r['test'][i]) - roc_auc_score(yt[i], r0['test'][i]) for i in I42])
    ref0 = [x for x in filas if x['ablacion'] == frente][0]
    for c in ('mcc', 'acc', 'sens', 'spec'):
        d[f'test_d_{c}'] = f[f'test_{c}'] - ref0[f'test_{c}']
        d[f'test_d_{c}_lo'], d[f'test_d_{c}_hi'] = pct(Bt[c] - B0[c])
    d['test_d_auc'] = f['test_auc'] - ref0['test_auc']
    d['test_d_auc_lo'], d['test_d_auc_hi'] = pct(dt)
    d['test_p_auc'] = pval(dt)
    if r['luna'] is not None and r0['luna'] is not None:
        m = okd
        Bl = rapido_w(yl[m], CACHE[n]['luna_cd'], WB[:, m])
        B0 = rapido_w(yl[m], c0['luna_cd'], WB[:, m])
        dl_ = auc_boot(yl[m], r['luna'][m], WB[:, m]) - auc_boot(yl[m], r0['luna'][m], WB[:, m])
        for c in ('mcc', 'acc', 'sens', 'spec'):
            d[f'luna_d_{c}'] = f[f'luna_cd_{c}'] - ref0[f'luna_cd_{c}']
            d[f'luna_d_{c}_lo'], d[f'luna_d_{c}_hi'] = pct(Bl[c] - B0[c])
        d['luna_d_auc'] = f['luna_cd_auc'] - ref0['luna_cd_auc']
        d['luna_d_auc_lo'], d['luna_d_auc_hi'] = pct(dl_)
        d['luna_p_auc'] = pval(dl_)
    difs.append(d)
T = pd.DataFrame(filas)
DF = pd.DataFrame(difs)
T.to_csv(os.path.join(OUTA, 'ablaciones.csv'), index=False)
DF.to_csv(os.path.join(OUTA, 'diferencias.csv'), index=False)
pd.set_option('display.width', 300)
pd.set_option('display.max_columns', 40)
pd.set_option('display.max_colwidth', 40)
cols = ['ablacion', 'dev_mcc', 'dev_auc', 'dev_auc144', 'test_auc', 'test_acc', 'test_sens', 'test_spec', 'test_mcc', 'test_auc478', 'luna_cd_auc', 'luna_cd_acc', 'luna_cd_mcc']
print(T[[c for c in cols if c in T]].round(3).to_string(index=False), flush=True)
fmt = lambda r, p: f"{r[p]:+.3f} [{r[p + '_lo']:+.3f},{r[p + '_hi']:+.3f}]" if p in r and pd.notna(r[p]) else ''
print(pd.DataFrame([dict(ablacion=r['ablacion'], frente=r['frente_a'][:22], dev_mcc=fmt(r, 'dev_d_mcc'), dev_auc=fmt(r, 'dev_d_auc'), test_auc=fmt(r, 'test_d_auc'), test_acc=fmt(r, 'test_d_acc'), luna_auc=fmt(r, 'luna_d_auc'), luna_acc=fmt(r, 'luna_d_acc')) for _, r in DF.iterrows()]).to_string(index=False), flush=True)
print(f'ABLACIONES_LISTAS ({time.time() - t00:.0f} s)', flush=True)
