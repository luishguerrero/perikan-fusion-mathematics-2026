import argparse, json, os, sys, time
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument('--perikan-dir', default='ft/C2_rc')
ap.add_argument('--perikan-luna', default='pred_perikan5_rc.npz')
ap.add_argument('--control-dir', default='ft/C2_rc_dosisbaja')
ap.add_argument('--control-luna', default='pred_perikan5_ld.npz')
ap.add_argument('--out', default='fusion_definitiva')
a = ap.parse_args()
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, os.path.join(SW, 'runs', 'revision_R2_20260916', 'code'))
import comun_r5 as K
from stats_paired import find_opt_thr
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
t0 = time.time()
OUT = os.path.join(K.S20, 'reenvio', a.out)
os.makedirs(OUT, exist_ok=True)
LU = os.path.join(K.S20, 'reenvio', 'luna25')
CA = os.path.join(K.S20, 'reenvio', 'ctfm_aug')
yd, folds = (K.yd, K.folds)
umbral = lambda o: float(np.mean([find_opt_thr(yd[vl], o[vl]) for _, vl in folds]))
logit = lambda p: np.log(np.clip(p, 1e-06, 1 - 1e-06) / (1 - np.clip(p, 1e-06, 1 - 1e-06)))
FIL = pd.read_csv(os.path.join(K.S20, 'luna25', 'prep', 'filas.csv'))
ids = FIL['NoduleID'].values.astype(str)

def perikan(dirrel, luna):
    d = os.path.join(K.S20, dirrel)
    oof, tst = ([], [])
    for s in K.SEMILLAS:
        o = np.full(len(yd), np.nan)
        t = []
        for k in range(5):
            z = np.load(os.path.join(d, f'fin_s{s}_f{k}.npz'))
            assert (z['idx_k'] == folds[k][1]).all()
            o[z['idx_k']] = z['pred_k']
            t.append(z['pred_te'])
        assert np.isfinite(o).all()
        oof.append(o)
        tst.append(np.mean(t, 0))
    z = np.load(os.path.join(LU, luna))
    assert (z['NoduleID'].astype(str) == ids).all() and z['P'].shape[:2] == (5, 5) and np.isfinite(z['P']).all()
    return (np.mean(oof, 0), np.mean(tst, 0).astype(float), z['P'].mean((0, 1)))

def sonda_aug32(C=0.001):
    E1 = np.load(os.path.join(CA, 'emb_dev_aug.npy')).astype(np.float32)
    E2 = np.load(os.path.join(CA, 'emb_dev_aug2.npy')).astype(np.float32)
    ET = np.load(os.path.join(CA, 'emb_test_aug.npy')).astype(np.float32)
    EL = np.load(os.path.join(CA, 'emb_luna25_aug.npy'), mmap_mode='r')
    nT = len(E1)
    assert E1.shape[:2] == E2.shape[:2] == (16, len(yd)) and ET.shape[:2] == (16, len(K.yt)) and (EL.shape[:2] == (16, len(ids)))
    o = np.zeros(len(yd))
    pt, pl = ([], [])
    for k, (trn, vl) in enumerate(folds):
        Xtr = np.vstack([E1[:, trn].reshape(-1, E1.shape[2]), E2[:, trn].reshape(-1, E2.shape[2])])
        ytr = np.tile(yd[trn], 2 * nT)
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(C=C, max_iter=5000, class_weight='balanced').fit(sc.transform(Xtr), ytr)
        del Xtr
        o[vl] = np.mean([lr.predict_proba(sc.transform(E1[j, vl]))[:, 1] for j in range(nT)], 0)
        pt.append(np.mean([lr.predict_proba(sc.transform(ET[j]))[:, 1] for j in range(nT)], 0))
        pl.append(np.mean([lr.predict_proba(sc.transform(np.asarray(EL[j], np.float32)))[:, 1] for j in range(nT)], 0))
        print(f'  sonda aug32 pliegue {k} ({time.time() - t0:.0f} s)', flush=True)
    ref = np.load(os.path.join(CA, 'sonda_aug32_oof.npz'))['oof']
    dmax = float(np.abs(o - ref).max())
    print(f'control: sonda aug32 frente a sonda_aug32_oof.npz, |Δp| máx {dmax:.1e}', flush=True)
    assert dmax < 0.0001, dmax
    return (o, np.mean(pt, 0), np.mean(pl, 0))
OPB = 'dosisbaja' not in a.perikan_dir
CTRL = 'PeriKAN con dosis baja' if OPB else 'PeriKAN sin dosis baja'
zfu = np.load(os.path.join(LU, 'fuentes_pred.npz'))
assert (zfu['NoduleID'].astype(str) == ids).all()
ra = K.referencia('A_radiomics_RF')
F = {'PeriKAN': perikan(a.perikan_dir, a.perikan_luna), CTRL: perikan(a.control_dir, a.control_luna), 'CT-FM': sonda_aug32(), 'CT-FM sin aumentar': (zfu['ctfm_oof'], zfu['ctfm_test'], zfu['ctfm']), 'Radiomica': (ra['oof'].mean(0), ra['test'].mean(0).astype(float), zfu['radiomica'].mean(0))}
for n, v in F.items():
    assert all((np.isfinite(x).all() for x in v)) and len(v[0]) == len(yd) and (len(v[1]) == len(K.yt)) and (len(v[2]) == len(ids)), n
print(f'fuentes listas ({time.time() - t0:.0f} s)', flush=True)
META = {'RL': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced')), 'KAN': lambda: make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2, extrapolation='linear'), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced'))}

def meta(fu, mk):
    Xo, Xt, XL = (np.column_stack([logit(F[f][i]) for f in fu]) for i in range(3))
    o = np.zeros(len(yd))
    for trn, vl in folds:
        o[vl] = mk().fit(Xo[trn], yd[trn]).predict_proba(Xo[vl])[:, 1]
    m = mk().fit(Xo, yd)
    return (o, m.predict_proba(Xt)[:, 1], m.predict_proba(XL)[:, 1])
filas, PRED = ([], {})

def registra(nombre, fuentes, metodo, papel, o, t, l):
    th = umbral(o)
    p = (o >= th).astype(int)
    PRED[nombre] = (o, t, l, th)
    filas.append(dict(fusion=nombre, papel=papel, fuentes=' + '.join(fuentes), metodo=metodo, mcc_oof=matthews_corrcoef(yd, p), auc_oof=roc_auc_score(yd, o), auc144_oof=roc_auc_score(yd[K.IO], o[K.IO]), sens_oof=float(p[yd == 1].mean()), spec_oof=float(1 - p[yd == 0].mean()), umbral=th))
DEF = ['PeriKAN', 'CT-FM', 'Radiomica']
NDEF = 'KAN[' + '+'.join(DEF) + ']'
for n in F:
    registra(n, [n], 'sola', 'fuente' if n in DEF else 'fuente de control', *F[n])
registra(NDEF, DEF, 'KAN', 'DEFINITIVA', *meta(DEF, META['KAN']))
registra('RL[' + '+'.join(DEF) + ']', DEF, 'RL', 'cabeza de control', *meta(DEF, META['RL']))
registra('media[' + '+'.join(DEF) + ']', DEF, 'media', 'cabeza de control', *(np.mean([F[f][i] for f in DEF], 0) for i in range(3)))
FILAS_CTRL = (((CTRL, 'CT-FM', 'Radiomica'), 'con dosis baja (control)'), (('PeriKAN', 'CT-FM sin aumentar', 'Radiomica'), 'sin aumentaciones nuevas'), ((CTRL, 'CT-FM sin aumentar', 'Radiomica'), 'solo dosis baja (control)')) if OPB else (((CTRL, 'CT-FM', 'Radiomica'), 'sin dosis baja'), (('PeriKAN', 'CT-FM sin aumentar', 'Radiomica'), 'sin aumentación de CT-FM'), ((CTRL, 'CT-FM sin aumentar', 'Radiomica'), 'sin aumentaciones nuevas'))
for fu, papel in FILAS_CTRL:
    fu = list(fu)
    registra('KAN[' + '+'.join(fu) + ']', fu, 'KAN', papel, *meta(fu, META['KAN']))
R = pd.DataFrame(filas)
g = R[R.fusion == NDEF].iloc[0]
eleccion = dict(fusion=NDEF, metodo='KAN', fuentes=g.fuentes, perikan_dir=a.perikan_dir, perikan_luna=a.perikan_luna, ctfm='sonda aug32+tta (C = 0.001)', radiomica='A_radiomics_RF', mcc_oof=float(g.mcc_oof), auc_oof=float(g.auc_oof), auc144_oof=float(g.auc144_oof), umbral=float(g.umbral), opcion='B' if OPB else 'A', regla='opción B (5-oct, antes de abrir el test): regla MCC OOF (empate < 0.01 -> AUC OOF) con el OOF de 5 semillas; la PeriKAN sin dosis baja supera a la de dosis baja (Δ MCC +0.012 [+0.002, +0.024]); KAN por diseño (30-sep)' if OPB else 'configuración congelada el 3-oct con el OOF de desarrollo (MCC OOF; empate < 0.01 -> AUC OOF); KAN por diseño (30-sep)')
json.dump(eleccion, open(os.path.join(OUT, 'eleccion.json'), 'w'), indent=1, ensure_ascii=False)
R.to_csv(os.path.join(OUT, 'fusion_oof.csv'), index=False)
nom = list(PRED)
np.savez(os.path.join(OUT, 'pred_test.npz'), nombres=np.array(nom), oof=np.array([PRED[k][0] for k in nom]), test=np.array([PRED[k][1] for k in nom]), umbrales=np.array([PRED[k][3] for k in nom]), y_dev=yd)
o, _, l, th = PRED[NDEF]
np.savez(os.path.join(OUT, 'pred_luna25.npz'), NoduleID=ids, fusion=NDEF, oof_s0=o, luna25=l, umbral_s0=th, nombres=np.array(nom), oof=np.array([PRED[k][0] for k in nom]), luna=np.array([PRED[k][2] for k in nom]), nota='oof_s0 = OOF de la fusión de 5 semillas (mismo meta-modelo que el test); el nombre se conserva por compatibilidad')
Xo = np.column_stack([logit(F[f][0]) for f in DEF])
m = META['KAN']().fit(Xo, yd)
sc, spl, lr = (m.named_steps['standardscaler'], m.named_steps['splinetransformer'], m.named_steps['logisticregression'])
rej = np.linspace(np.percentile(Xo, 1, 0), np.percentile(Xo, 99, 0), 200)
B = spl.transform(sc.transform(rej))
nb = B.shape[1] // len(DEF)
bordes = np.column_stack([B[:, i * nb:(i + 1) * nb] @ lr.coef_[0, i * nb:(i + 1) * nb] for i in range(len(DEF))])
np.savez(os.path.join(OUT, 'bordes_kan.npz'), fuentes=np.array(DEF), rejilla_logit=rej, bordes=bordes, intercepto=lr.intercept_, oof_logit=Xo, y_dev=yd)
pd.set_option('display.width', 250)
pd.set_option('display.max_colwidth', 70)
print(R.drop(columns=['fuentes']).round(3).to_string(index=False))
print('ELECCIÓN:', json.dumps(eleccion, ensure_ascii=False))
print('rango del borde por fuente:', dict(zip(DEF, np.round(bordes.max(0) - bordes.min(0), 3))))
print(f'FUSION_DEFINITIVA_LISTA ({(time.time() - t0) / 60:.1f} min)', flush=True)
