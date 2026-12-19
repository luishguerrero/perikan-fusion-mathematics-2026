import argparse, itertools, json, os, sys
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument('--perikan', default='C2', choices=['C2', 'zoom', 'attr'])
ap.add_argument('--ctfm', default='sonda', choices=['sonda', 'ft'])
ap.add_argument('--luna25', action='store_true')
a = ap.parse_args()
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
CODE = os.path.join(SW, 'runs', 'revision_R2_20260916', 'code')
sys.path.insert(0, CODE)
import comun_r5 as K
from stats_paired import find_opt_thr
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
OUT = os.path.join(K.S20, 'reenvio', 'fusion')
os.makedirs(OUT, exist_ok=True)
yd, folds = (K.yd, K.folds)
umbral = lambda o: float(np.mean([find_opt_thr(yd[vl], o[vl]) for _, vl in folds]))
logit = lambda p: np.log(np.clip(p, 1e-06, 1 - 1e-06) / (1 - np.clip(p, 1e-06, 1 - 1e-06)))
DIRP = {'C2': ('ft/C2', 'fin', K.SEMILLAS), 'zoom': ('ft_zoom/C2', 'fin', (0,)), 'attr': ('ft_attrjoint/C2/lam0.5', 'fin', (0,))}

def carga(dirrel, fase, sem):
    d = os.path.join(K.S20, dirrel)
    oof, tst = ([], [])
    for s in sem:
        o = np.full(len(yd), np.nan)
        t = []
        for k in range(5):
            z = np.load(os.path.join(d, f'{fase}_s{s}_f{k}.npz'))
            assert (z['idx_k'] == folds[k][1]).all()
            o[z['idx_k']] = z['pred_k']
            t.append(z['pred_te'])
        assert np.isfinite(o).all()
        oof.append(o)
        tst.append(np.mean(t, 0))
    return (np.mean(oof, 0), np.mean(tst, 0))

def sonda(k):
    z = np.load(os.path.join(SW, 'runs', 'pretrained_R3', f'emb_region_{k}.npz'))
    X, y, Xt = (z['X_dev'], z['y_dev'].astype(int), z['X_te'])

    def oof_de(c):
        o = np.zeros(len(y))
        mods = []
        for trn, vl in folds:
            sc = StandardScaler().fit(X[trn])
            lr = LogisticRegression(C=c, max_iter=5000, class_weight='balanced').fit(sc.transform(X[trn]), y[trn])
            o[vl] = lr.predict_proba(sc.transform(X[vl]))[:, 1]
            mods.append((sc, lr))
        return (o, mods)
    sel = {c: matthews_corrcoef(y, (oof_de(c)[0] >= 0.5).astype(int)) for c in (0.0001, 0.001, 0.01, 0.1, 1.0)}
    o, mods = oof_de(max(sel, key=sel.get))
    return (o, np.mean([lr.predict_proba(sc.transform(Xt))[:, 1] for sc, lr in mods], 0))

def radiomica():
    d = K.referencia('A_radiomics_RF')
    return (d['oof'].mean(0), d['test'].mean(0).astype(float))
F = {'PeriKAN': carga(*DIRP[a.perikan]), 'CT-FM': sonda('ctfm') if a.ctfm == 'sonda' else carga('fm_ft/ctfm', 'es', (0,)), 'Radiomica': radiomica()}
if os.path.exists(os.path.join(K.S20, 'clip_nodule', 'es_s0_f4.npz')):
    F['CLIP'] = carga('clip_nodule', 'es', (0,))
META = {'RL': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced')), 'KAN': lambda: make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2, extrapolation='linear'), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced'))}

def meta_oof(Xo, Xt, mk):
    o = np.zeros(len(yd))
    for trn, vl in folds:
        o[vl] = mk().fit(Xo[trn], yd[trn]).predict_proba(Xo[vl])[:, 1]
    m = mk().fit(Xo, yd)
    return (o, m.predict_proba(Xt)[:, 1], m)
filas, PRED = ([], {})

def registra(nombre, fuentes, metodo, o, t):
    th = umbral(o)
    p = (o >= th).astype(int)
    PRED[nombre] = (o, t, th)
    filas.append(dict(fusion=nombre, fuentes=' + '.join(fuentes), metodo=metodo, n=len(fuentes), mcc_oof=matthews_corrcoef(yd, p), auc_oof=roc_auc_score(yd, o), auc144_oof=roc_auc_score(yd[K.IO], o[K.IO]), sens_oof=float(p[yd == 1].mean()), spec_oof=float(1 - p[yd == 0].mean()), umbral=th))
for n, (o, t) in F.items():
    registra(n, [n], 'sola', o, t)
conjuntos = [['PeriKAN', 'CT-FM', 'Radiomica']] + ([['PeriKAN', 'CT-FM', 'Radiomica', 'CLIP']] if 'CLIP' in F else [])
for fu in conjuntos:
    Xo = np.column_stack([logit(F[f][0]) for f in fu])
    Xt = np.column_stack([logit(F[f][1]) for f in fu])
    registra(f"media[{'+'.join(fu)}]", fu, 'media', np.mean([F[f][0] for f in fu], 0), np.mean([F[f][1] for f in fu], 0))
    for mn, mk in META.items():
        o, t, m = meta_oof(Xo, Xt, mk)
        registra(f"{mn}[{'+'.join(fu)}]", fu, mn, o, t)
R = pd.DataFrame(filas).sort_values('mcc_oof', ascending=False).reset_index(drop=True)
kan = R[R.metodo == 'KAN']
sin = kan[~kan.fuentes.str.contains('CLIP')].iloc[0]
g = sin
if kan.fuentes.str.contains('CLIP').any():
    con = kan[kan.fuentes.str.contains('CLIP')].iloc[0]
    if con.mcc_oof > sin.mcc_oof:
        g = con
eleccion = dict(perikan=a.perikan, ctfm=a.ctfm, fusion=g.fusion, metodo=g.metodo, fuentes=g.fuentes, mcc_oof=float(g.mcc_oof), auc_oof=float(g.auc_oof), auc144_oof=float(g.auc144_oof), umbral=float(g.umbral), clip_incluido=bool('CLIP' in g.fuentes), regla='KAN por diseño (usuario, 30-sep); CLIP solo si sube el MCC OOF de la KAN')
json.dump(eleccion, open(os.path.join(OUT, 'eleccion.json'), 'w'), indent=1)
R.to_csv(os.path.join(OUT, 'fusion_oof.csv'), index=False)
np.savez(os.path.join(OUT, 'pred_test.npz'), nombres=np.array(list(PRED)), oof=np.array([PRED[k][0] for k in PRED]), test=np.array([PRED[k][1] for k in PRED]), umbrales=np.array([PRED[k][2] for k in PRED]), y_dev=yd)
fu = g.fuentes.split(' + ')
Xo = np.column_stack([logit(F[f][0]) for f in fu])
m = META['KAN']().fit(Xo, yd)
sc, spl, lr = (m.named_steps['standardscaler'], m.named_steps['splinetransformer'], m.named_steps['logisticregression'])
rej = np.linspace(np.percentile(Xo, 1, 0), np.percentile(Xo, 99, 0), 200)
B = spl.transform(sc.transform(rej))
nb = B.shape[1] // len(fu)
bordes = np.column_stack([B[:, i * nb:(i + 1) * nb] @ lr.coef_[0, i * nb:(i + 1) * nb] for i in range(len(fu))])
np.savez(os.path.join(OUT, 'bordes_kan.npz'), fuentes=np.array(fu), rejilla_logit=rej, bordes=bordes, intercepto=lr.intercept_, oof_logit=Xo, y_dev=yd)
pd.set_option('display.width', 250)
pd.set_option('display.max_colwidth', 60)
print(R.round(3).to_string(index=False))
print('ELECCIÓN:', json.dumps(eleccion, ensure_ascii=False))
print('rango del borde por fuente:', dict(zip(fu, np.round(bordes.max(0) - bordes.min(0), 3))), flush=True)
if a.luna25:
    assert a.perikan == 'C2' and a.ctfm == 'sonda' and ('CLIP' not in fu), 'LUNA25 solo tiene C2 s0, sonda de CT-FM y radiómica'
    import pandas as pd
    L = os.path.join(K.S20, 'reenvio', 'luna25')
    FIL = pd.read_csv(os.path.join(K.S20, 'luna25', 'prep', 'filas.csv'))
    zc = np.load(os.path.join(L, 'pred_c2_s0.npz'))
    zf = np.load(os.path.join(L, 'fuentes_pred.npz'))
    assert (zc['NoduleID'] == FIL['NoduleID'].values.astype(str)).all() and (zf['NoduleID'] == FIL['NoduleID'].values.astype(str)).all()
    o_c2s0, t_c2s0 = carga('ft/C2', 'fin', (0,))
    o_ct, _ = F['CT-FM']
    o_ra, _ = F['Radiomica']
    assert np.allclose(zf['ctfm_oof'], o_ct), 'la sonda de CT-FM de LUNA25 no es la de desarrollo'
    FL = {'PeriKAN': (o_c2s0, zc['P'].mean(0)), 'CT-FM': (o_ct, zf['ctfm']), 'Radiomica': (o_ra, zf['radiomica'].mean(0))}
    Xo = np.column_stack([logit(FL[f][0]) for f in fu])
    XL = np.column_stack([logit(FL[f][1]) for f in fu])
    if g.metodo == 'media':
        oL, pL = (np.mean([FL[f][0] for f in fu], 0), np.mean([FL[f][1] for f in fu], 0))
    else:
        oL, pL, _ = meta_oof(Xo, XL, META[g.metodo])
    otras = {'media': (np.mean([FL[f][0] for f in fu], 0), np.mean([FL[f][1] for f in fu], 0))}
    for mn, mk in META.items():
        o_, p_, _ = meta_oof(Xo, XL, mk)
        otras[mn] = (o_, p_)
    np.savez(os.path.join(OUT, 'pred_luna25.npz'), NoduleID=FIL['NoduleID'].values.astype(str), fusion=g.fusion, oof_s0=oL, luna25=pL, umbral_s0=umbral(oL), **{f'{k}_oof': v[0] for k, v in otras.items()}, **{f'{k}_luna25': v[1] for k, v in otras.items()}, **{f'fuente_{k}_luna25': v[1] for k, v in FL.items()}, **{f'fuente_{k}_oof': v[0] for k, v in FL.items()})
    print(f'LUNA25: fusión {g.fusion} con PeriKAN s0 aplicada (MCC OOF s0 {matthews_corrcoef(yd, (oL >= umbral(oL)).astype(int)):.3f})', flush=True)
print('FUSION_FINAL_LISTA', flush=True)
