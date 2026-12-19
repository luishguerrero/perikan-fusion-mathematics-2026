import argparse, json, os, sys, time
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument('--dir', default='fusion_definitiva')
ap.add_argument('--seco', action='store_true')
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
FD = os.path.join(S20, 'reenvio', A.dir)
FIN = os.path.join(FD, 'final')
OUTA = os.path.join(FIN, 'ablaciones')
if not A.seco and (not all((os.path.exists(os.path.join(FIN, m)) for m in ('TEST_EVALUADO', 'LUNA25_EVALUADO')))):
    sys.exit('ABORTO: primero la evaluación única (tabla_definitiva_r5.py y luna25_definitivo_r5.py)')
os.makedirs(OUTA, exist_ok=True)
logit = lambda p: np.log(np.clip(p, 1e-06, 1 - 1e-06) / (1 - np.clip(p, 1e-06, 1 - 1e-06)))
t00 = time.time()
L25 = os.path.join(S20, 'luna25')
FIL = pd.read_csv(os.path.join(L25, 'prep', 'filas.csv'))
ids = FIL['NoduleID'].values.astype(str)
EL = json.load(open(os.path.join(FD, 'eleccion.json')))
ZF = np.load(os.path.join(FD, 'pred_test.npz'))
NF = list(ZF['nombres'])
ZL = np.load(os.path.join(FD, 'pred_luna25.npz'))
assert list(ZL['nombres']) == NF and (ZL['NoduleID'].astype(str) == ids).all()
de_def = lambda n: (ZF['oof'][NF.index(n)], ZF['test'][NF.index(n)], ZL['luna'][NF.index(n)])
OPB = EL.get('opcion') == 'B'
CTRL = 'PeriKAN con dosis baja' if OPB else 'PeriKAN sin dosis baja'
SRC = {'PeriKAN': de_def('PeriKAN'), 'CT-FM': de_def('CT-FM'), 'Radiómica': de_def('Radiomica'), CTRL: de_def(CTRL), 'CT-FM sin aumentar': de_def('CT-FM sin aumentar')}

def media(D):
    return (D['oof'].mean(0), D['test'].mean(0).astype(float), None)
SRC['PeriKAN sin fine-tuning (C1)'] = media(fin('cabeza/C1'))
for op in ('GAP', 'GeM-p3', 'SoftPool', 'MHA-4h', 'Flatten'):
    SRC[f'{op} + KAN (congelado)'] = media(celda(op, 'KAN'))
S0 = {'PeriKAN s0 (referencia)': 'ft/C2_rc/s0_solo', 'PeriKAN s0 sin intensidad': 'ft/C2_rc_sin_intensidad', 'PeriKAN s0 sin geométricos': 'ft/C2_rc_sin_geo', 'PeriKAN s0 sin aumentación': 'ft/C2_rc_sin_aumento', 'PeriKAN s0 con dosis baja': 'ft/C2_rc_dosisbaja/s0_solo'} if OPB else {'PeriKAN s0 (referencia)': 'ft/C2_rc_dosisbaja/s0_solo', 'PeriKAN s0 sin intensidad': 'ft/C2_rc_sin_intensidad_dosisbaja', 'PeriKAN s0 sin geométricos': 'ft/C2_rc_sin_geo_dosisbaja', 'PeriKAN s0 sin aumentación': 'ft/C2_rc_sin_aumento', 'PeriKAN s0 máscara blanda': 'ft/C2_rc_blanda'}
for n, d in S0.items():
    if os.path.exists(os.path.join(S20, d, 'fin_s0_f4.npz')):
        SRC[n] = media(fin(d, (0,)))
    else:
        print(f'({n}: {d} sin fin_s0_f4, se omite)', flush=True)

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
    return (np.mean(OO, 0), np.mean(TT, 0), np.mean(LL, 0))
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
    L = None
    if all((s[2] is not None for s in S)):
        L = ajusta(head, Xo, yd, np.column_stack([logit(s[2]) for s in S]))
    return dict(oof=o, test=t, luna=L)
BASEF = ['PeriKAN', 'CT-FM', 'Radiómica']
REF = 'Fusión definitiva (KAN)'
REF0 = 'Fusión con PeriKAN s0 (referencia de semilla 0)'
CFG = [(REF, 'referencia', BASEF, 'KAN', None), ('Sin PeriKAN', 'fuentes', ['CT-FM', 'Radiómica'], 'KAN', REF), ('Sin CT-FM', 'fuentes', ['PeriKAN', 'Radiómica'], 'KAN', REF), ('Sin radiómica', 'fuentes', ['PeriKAN', 'CT-FM'], 'KAN', REF), ('Cabeza MLP', 'cabeza', BASEF, 'MLP', REF), ('Cabeza regresión logística', 'cabeza', BASEF, 'RL', REF), ('PeriKAN sin fine-tuning', 'fine-tuning', ['PeriKAN sin fine-tuning (C1)', 'CT-FM', 'Radiómica'], 'KAN', REF)]
CFG += [(f'Agregación {op} (congelado)', 'agregación', [f'{op} + KAN (congelado)', 'CT-FM', 'Radiómica'], 'KAN', 'PeriKAN sin fine-tuning') for op in ('GAP', 'GeM-p3', 'SoftPool', 'MHA-4h', 'Flatten')]
if OPB:
    CFG += [('Con dosis baja en PeriKAN (control)', 'aumentación', [CTRL, 'CT-FM', 'Radiómica'], 'KAN', REF), ('Sin aumentación de CT-FM', 'aumentación', ['PeriKAN', 'CT-FM sin aumentar', 'Radiómica'], 'KAN', REF), ('Radiómica sin copias verificadas', 'aumentación', ['PeriKAN', 'CT-FM', 'Radiómica sin copias'], 'KAN', REF), ('Sin CT-FM aumentada ni copias verificadas', 'aumentación', ['PeriKAN', 'CT-FM sin aumentar', 'Radiómica sin copias'], 'KAN', REF)]
else:
    CFG += [('Sin dosis baja en PeriKAN', 'aumentación', [CTRL, 'CT-FM', 'Radiómica'], 'KAN', REF), ('Sin aumentación de CT-FM', 'aumentación', ['PeriKAN', 'CT-FM sin aumentar', 'Radiómica'], 'KAN', REF), ('Sin aumentaciones nuevas (dosis baja y CT-FM)', 'aumentación', [CTRL, 'CT-FM sin aumentar', 'Radiómica'], 'KAN', REF), ('Radiómica sin copias verificadas', 'aumentación', ['PeriKAN', 'CT-FM', 'Radiómica sin copias'], 'KAN', REF), ('Sin dosis baja, sin CT-FM aumentada, sin copias', 'aumentación', [CTRL, 'CT-FM sin aumentar', 'Radiómica sin copias'], 'KAN', REF)]
if 'PeriKAN s0 (referencia)' in SRC:
    CFG += [(REF0, 'semilla 0', ['PeriKAN s0 (referencia)', 'CT-FM', 'Radiómica'], 'KAN', None)]
    for n, et, fu in (('PeriKAN s0 sin intensidad', 'Sin los 8 descriptores de intensidad (s0)', ['PeriKAN s0 sin intensidad', 'CT-FM', 'Radiómica']), ('PeriKAN s0 sin geométricos', 'Sin los 4 descriptores geométricos (s0)', ['PeriKAN s0 sin geométricos', 'CT-FM', 'Radiómica']), ('PeriKAN s0 sin aumentación', 'Sin ninguna aumentación (s0)', ['PeriKAN s0 sin aumentación', 'CT-FM sin aumentar', 'Radiómica sin copias']), ('PeriKAN s0 máscara blanda', 'Máscara blanda en el pooling (s0)', ['PeriKAN s0 máscara blanda', 'CT-FM', 'Radiómica']), ('PeriKAN s0 con dosis baja', 'Con dosis baja (s0)', ['PeriKAN s0 con dosis baja', 'CT-FM', 'Radiómica'])):
        if n in SRC:
            CFG += [(et, 'semilla 0', fu, 'KAN', REF0)]
R = {n: fusion(f, h) for n, _, f, h, _ in CFG}
print(f'fusiones listas ({time.time() - t00:.0f} s)', flush=True)
f0 = R[REF]
i = NF.index(EL['fusion'])
assert np.abs(f0['oof'] - ZF['oof'][i]).max() < 1e-09 and np.abs(f0['test'] - ZF['test'][i]).max() < 1e-09, 'no reproduce pred_test.npz'
assert np.abs(f0['luna'] - ZL['luna25']).max() < 1e-09, 'no reproduce pred_luna25.npz'
print('control: la referencia reproduce pred_test.npz (OOF y test) y pred_luna25.npz de la fusión definitiva', flush=True)
if A.seco:
    sys.exit(f'SECO_OK: {len(CFG)} filas, sin etiquetas de test ni de LUNA25')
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
        for sub, m in (('luna_cd', okd), ('luna_todos', np.ones(len(yl), bool))):
            e = met(yl[m], r['luna'][m], th)
            f.update({f'{sub}_{c}': e[c] for c in CL})
            f[f'{sub}_auc'] = roc_auc_score(yl[m], r['luna'][m])
            CACHE[n][sub] = (r['luna'][m] >= th).astype(int)
    filas.append(f)
    if frente is None:
        continue
    r0, c0 = (R[frente], CACHE[frente])
    d = dict(ablacion=n, frente_a=frente)
    ref0 = [x for x in filas if x['ablacion'] == frente][0]
    Bd = rapido(yd, CACHE[n]['dev'], BD)
    B0 = rapido(yd, c0['dev'], BD)
    da = np.array([roc_auc_score(yd[b], r['oof'][b]) - roc_auc_score(yd[b], r0['oof'][b]) for b in BD[:1000]])
    for c in ('mcc', 'acc'):
        d[f'dev_d_{c}'] = f[f'dev_{c}'] - ref0[f'dev_{c}']
        d[f'dev_d_{c}_lo'], d[f'dev_d_{c}_hi'] = pct(Bd[c] - B0[c])
    d['dev_d_auc'] = f['dev_auc'] - ref0['dev_auc']
    d['dev_d_auc_lo'], d['dev_d_auc_hi'] = pct(da)
    dp = [roc_auc_score(yd[bo], r['oof'][bo]) - roc_auc_score(yd[bo], r0['oof'][bo]) for bo in K.BO[:2000]]
    d['dev_d_auc144'] = f['dev_auc144'] - ref0['dev_auc144']
    d['dev_d_auc144_lo'], d['dev_d_auc144_hi'] = pct(dp)
    Bt = rapido(yt, CACHE[n]['test'], I42)
    B0 = rapido(yt, c0['test'], I42)
    dt = np.array([roc_auc_score(yt[i], r['test'][i]) - roc_auc_score(yt[i], r0['test'][i]) for i in I42])
    for c in ('mcc', 'acc', 'sens', 'spec'):
        d[f'test_d_{c}'] = f[f'test_{c}'] - ref0[f'test_{c}']
        d[f'test_d_{c}_lo'], d[f'test_d_{c}_hi'] = pct(Bt[c] - B0[c])
    d['test_d_auc'] = f['test_auc'] - ref0['test_auc']
    d['test_d_auc_lo'], d['test_d_auc_hi'] = pct(dt)
    d['test_p_auc'] = pval(dt)
    dw = np.array([K.auc_pares(r['test'], w) - K.auc_pares(r0['test'], w) for w in K.WC])
    d['test_d_auc478'] = f['test_auc478'] - ref0['test_auc478']
    d['test_d_auc478_lo'], d['test_d_auc478_hi'] = pct(dw)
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
pd.set_option('display.width', 320)
pd.set_option('display.max_columns', 40)
pd.set_option('display.max_colwidth', 48)
cols = ['ablacion', 'dev_mcc', 'dev_auc', 'dev_auc144', 'test_auc', 'test_acc', 'test_sens', 'test_spec', 'test_mcc', 'test_auc478', 'luna_cd_auc', 'luna_cd_acc', 'luna_cd_mcc']
print(T[[c for c in cols if c in T]].round(3).to_string(index=False), flush=True)
fmt = lambda r, p: f"{r[p]:+.3f} [{r[p + '_lo']:+.3f},{r[p + '_hi']:+.3f}]" if p in r and pd.notna(r[p]) else ''
print(pd.DataFrame([dict(ablacion=r['ablacion'][:40], dev_mcc=fmt(r, 'dev_d_mcc'), dev_auc=fmt(r, 'dev_d_auc'), dev_144p=fmt(r, 'dev_d_auc144'), test_auc=fmt(r, 'test_d_auc'), test_mcc=fmt(r, 'test_d_mcc'), test_478p=fmt(r, 'test_d_auc478'), luna_auc=fmt(r, 'luna_d_auc'), luna_acc=fmt(r, 'luna_d_acc')) for _, r in DF.iterrows()]).to_string(index=False), flush=True)
print(f'ABLACIONES_DEFINITIVAS_LISTAS ({time.time() - t00:.0f} s)', flush=True)
