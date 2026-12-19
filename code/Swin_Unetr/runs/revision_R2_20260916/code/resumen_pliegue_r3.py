import glob, json, os, sys
import numpy as np, pandas as pd
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
from sklearn.metrics import roc_auc_score as A, matthews_corrcoef
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from split_utils import manifest_rows
from stats_paired import find_opt_thr, eval_metrics
import datos_pliegue_r3 as DP
S19 = DP.S19
OUT = os.path.join(S19, 'resumen')
os.makedirs(OUT, exist_ok=True)
dev, te, cop, folds, bl, is_a = DP.cargar(('geo',))
yd, yt = (dev['y'].astype(int), te['y'].astype(int))
n_tr = dev['n_tr']
tr = manifest_rows('train', dev['pids'][:n_tr], manifest=os.path.join(DP.LIDC, 'train', 'manifests', 'patch_manifest_originals_only.csv'))
va = manifest_rows('val', dev['pids'][n_tr:])
tt = manifest_rows('test', te['pids'])
dd = np.concatenate([tr['diameter_mm'].values, va['diameter_mm'].values]).astype(float)
dt = tt['diameter_mm'].values.astype(float)

def emparejar(sel):
    mal = list(np.where((yd == 1) & sel)[0])
    ben = list(np.where((yd == 0) & sel)[0])
    pares = []
    for i in sorted(mal, key=lambda i: dd[i]):
        j = min(ben, key=lambda b: abs(dd[b] - dd[i]))
        if abs(dd[j] - dd[i]) <= 0.5:
            pares.append((i, j))
            ben.remove(j)
    return np.array(pares)
po = emparejar(np.ones(len(yd), bool))
io_ = po.ravel()
assert len(po) == 144, len(po)
r11 = np.random.default_rng(11)
Bo = [po[r11.integers(0, len(po), len(po))].ravel() for _ in range(5000)]
r7 = np.random.default_rng(7)
I7 = [r7.integers(0, len(yt), len(yt)) for _ in range(5000)]
I7 = [i for i in I7 if 0 < yt[i].sum() < len(i)]
r42 = np.random.default_rng(42)
I42 = [r42.integers(0, len(yt), len(yt)) for _ in range(5000)]
I42 = [i for i in I42 if 0 < yt[i].sum() < len(i)]
pct = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
pval = lambda d: min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
NPZ = os.path.join(S19, 'npz')

def ms(tag, head='KAN'):
    fs = sorted(glob.glob(os.path.join(NPZ, f'MS__{tag}__{head}__s*.npz')))
    z = [np.load(f) for f in fs]
    assert all(((x['y_dev'] == yd).all() for x in z))
    rows = list({r['seed']: r for r in (json.loads(l) for l in open(os.path.join(S19, 'ms.jsonl'))) if r['op'] == tag}.values())
    return dict(oof=np.mean([x['oof_p'] for x in z], 0), test=np.mean([x['test_p'] for x in z], 0), n=len(fs), thr=float(np.mean([x['thr'] for x in z])), filas=rows, z=z)

def celda(op, head):
    fs = sorted(glob.glob(os.path.join(NPZ, f'PLIEGUE__{op}__{head}__sel__*__prot__full__s*.npz')))
    z = [np.load(f) for f in fs]
    rows = list({r['seed']: r for r in (json.loads(l) for l in open(os.path.join(S19, 'celdas.jsonl'))) if r['op'] == op and r['head'] == head and (r['cand_id'] == 'sel')}.values())
    return dict(oof=np.mean([x['oof_p'] for x in z], 0), test=np.mean([x['test_p'] for x in z], 0), n=len(fs), thr=float(np.mean([x['thr'] for x in z])), filas=rows)

def sota(nombre):
    z = np.load(os.path.join(S19, 'sota', f'{nombre}.npz'))
    assert (z['y_dev'] == yd).all() and (z['y_te'] == yt).all()
    filas = [dict(oof_mcc=float(m), test=eval_metrics(yt, p, t)) for p, t, m in zip(z['test_probs'], z['thrs'], z['oof_mcc'])]
    return dict(oof=z['oof_probs'].mean(0), test=z['test_probs'].mean(0), n=len(z['seeds']), thr=float(z['thrs'].mean()), filas=filas)

def fm(k):
    z = np.load(os.path.join(SW, 'runs', 'pretrained_R3', f'emb_region_{k}.npz'))
    X, y, Xt = (z['X_dev'], z['y_dev'].astype(int), z['X_te'])
    assert (y == yd).all() and (z['y_te'].astype(int) == yt).all()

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
    c = max(sel, key=sel.get)
    o, mods = oof_de(c)
    thr = float(np.mean([find_opt_thr(y[vl], o[vl]) for _, vl in folds]))
    pt = np.mean([lr.predict_proba(sc.transform(Xt))[:, 1] for sc, lr in mods], 0)
    return dict(oof=o, test=pt, n=1, thr=thr, filas=[dict(oof_mcc=sel[c], test=eval_metrics(yt, pt, thr))])
P = ms('p_completo')

def fila(nombre, M, grupo, ref=P):
    o, t = (M['oof'], M['test'])
    f = dict(grupo=grupo, metodo=nombre, semillas=M['n'])
    if t is not None:
        b7 = [A(yt[i], t[i]) for i in I7]
        lo, hi = pct(b7)
        f.update(auc_test=A(yt, t), test_lo=lo, test_hi=hi, auc_A=A(yt[is_a], t[is_a]))
        if M is not ref:
            d = np.array([A(yt[i], ref['test'][i]) - A(yt[i], t[i]) for i in I42])
            lo, hi = pct(d)
            f.update(d_test=A(yt, ref['test']) - A(yt, t), d_test_lo=lo, d_test_hi=hi, p_test=pval(d))
        if M.get('filas'):
            fl = M['filas']
            g = lambda k: [r['test'][k] for r in fl]
            f.update(f1=np.mean(g('f1')), f1_sd=np.std(g('f1'), ddof=1) if len(fl) > 1 else 0.0, mcc=np.mean(g('mcc')), mcc_sd=np.std(g('mcc'), ddof=1) if len(fl) > 1 else 0.0, oof_mcc=np.mean([r['oof_mcc'] for r in fl]), oof_mcc_sd=np.std([r['oof_mcc'] for r in fl], ddof=1) if len(fl) > 1 else 0.0)
    if o is not None:
        b = [A(yd[s], o[s]) for s in Bo]
        lo, hi = pct(b)
        f.update(auc_emp=A(yd[io_], o[io_]), emp_lo=lo, emp_hi=hi, auc_oof_todas=A(yd, o))
        if M is not ref:
            d = np.array([A(yd[s], ref['oof'][s]) - A(yd[s], o[s]) for s in Bo])
            lo, hi = pct(d)
            f.update(d_emp=A(yd[io_], ref['oof'][io_]) - A(yd[io_], o[io_]), d_emp_lo=lo, d_emp_hi=hi, p_emp=pval(d))
    return f
T1 = [fila('Perinodular + KAN (proposed)', P, 'propuesto')]
for nm, k, g in [('NoduleX, original settings', 'SOTA_NoduleX_CNN47_RF_fiel', 'sota'), ('NoduleX, CNN + radiomics + RF', 'SOTA_NoduleX_CNN47_RF', 'sota'), ('NoduleX, CNN alone', 'SOTA_NoduleX_CNN47', 'sota'), ('MT-Net, classification branch', 'SOTA_MTNet_Classnet', 'sota'), ('Mehta, image + biomarkers + volumetrics', 'SOTA_Mehta_CNN3D_bio_vol_RF', 'sota'), ('Mehta, image + biomarkers', 'SOTA_Mehta_CNN3D_bio_RF', 'sota'), ('Mehta, image + volumetrics', 'SOTA_Mehta_CNN3D_vol_RF', 'sota'), ('Mehta, 3D CNN', 'SOTA_Mehta_CNN3D', 'sota'), ('Mehta, 3D CNN + random forest', 'SOTA_Mehta_CNN3D_RF', 'sota'), ('Radiomic features + random forest', 'A_radiomics_RF', 'otras'), ('3D ResNet-18, from scratch', 'B_cnn3d_resnet18', 'otras'), ('Linear probe, pooled latent (772-d)', 'C_linear_probe_GAP772', 'otras'), ('Random forest, f_geo', 'T0-c_RF_geo4', 'tamano'), ('Logistic regression, f_geo', 'T0-b_LR_geo4', 'tamano'), ('Logistic regression, log volume', 'T0-a2_LR_volumen_fisico', 'tamano'), ('Logistic regression, relative size', 'T0-a_LR_solo_tamano', 'tamano')]:
    if os.path.exists(os.path.join(S19, 'sota', f'{k}.npz')):
        T1.append(fila(nm, sota(k), g))
    else:
        print(f'  AVISO: falta {k}', flush=True)
for nm, k in [('FMCIB (2024)', 'fmcib'), ('CT-FM (2025)', 'ctfm'), ('VoCo-B (2026)', 'voco')]:
    T1.append(fila(nm, fm(k), 'fundacional'))
if os.path.exists(os.path.join(S19, 'celdas.jsonl')):
    for op in ('MHA-4h', 'GeM-p3', 'GAP', 'SoftPool', 'Flatten'):
        for h in ('KAN', 'MLP'):
            c = celda(op, h)
            if c['n']:
                T1.append(fila(f'{op} + {h}', c, 'agregado'))
T1.append(fila('Annotated diameter', dict(oof=dd, test=dt, n=0), 'tamano'))
T1.append(fila('Predicted volume (Stage 1)', dict(oof=dev['geo'][:, 0].astype(float), test=te['geo'][:, 0].astype(float), n=0), 'tamano'))
t1 = pd.DataFrame(T1)
t1.to_csv(os.path.join(OUT, 'tabla1.csv'), index=False)
FAM = ['p_sin_forma', 'p_sin_anillo', 'p_solo_anillo', 'p_parche_completo', 'p_sin_imagen', 'p_sin_sd', 'p_nivel0', 'p_nivel1', 'p_nivel2', 'p_nivel3', 'p_cabeza_mlp', 'p_sin_aumento']
SENS = ['p_pesos_tamano', 'p_anillo_mm', 'p_coronas', 'p_sin_copias_vacias', 'p_completo_pi', 'p_sin_aumento_pi']
T2 = [dict(fila('p_completo', P, 'referencia'), variante='p_completo')]
for t in FAM + SENS:
    head = 'MLP' if t == 'p_cabeza_mlp' else 'KAN'
    if not glob.glob(os.path.join(NPZ, f'MS__{t}__{head}__s*.npz')):
        print(f'  AVISO: falta {t}')
        continue
    T2.append(dict(fila(t, ms(t, head), 'control' if t in FAM else 'sensibilidad'), variante=t))
if all((glob.glob(os.path.join(NPZ, f'MS__{t}__KAN__s*.npz')) for t in ('p_completo_pi', 'p_sin_aumento_pi'))):
    T2.append(dict(fila('p_sin_aumento_pi', ms('p_sin_aumento_pi'), 'sensibilidad_pi', ref=ms('p_completo_pi')), variante='p_sin_aumento_pi_vs_pi'))
t2 = pd.DataFrame(T2)
m = t2['variante'].isin(FAM)
p = t2.loc[m, 'p_emp'].values
o_ = np.argsort(p)
adj = np.empty(len(p))
run = 0
for r_, j in enumerate(o_):
    run = max(run, min(1.0, (len(p) - r_) * p[j]))
    adj[j] = run
t2.loc[m, 'p_emp_holm'] = adj
t2.to_csv(os.path.join(OUT, 'tabla2.csv'), index=False)
z = P['z']
pa = P['test']
thr = P['thr']
mt = eval_metrics(yt, pa, thr)
fl = P['filas']
g = lambda k, s='test': [r[s][k] for r in fl]
res = dict(semillas=P['n'], oof_mcc=[np.mean([r['oof_mcc'] for r in fl]), np.std([r['oof_mcc'] for r in fl], ddof=1)], f1=[np.mean(g('f1')), np.std(g('f1'), ddof=1)], mcc=[np.mean(g('mcc')), np.std(g('mcc'), ddof=1)], sens_media_semillas=np.mean(g('sens')), spec_media_semillas=np.mean(g('spec')), umbral_medio=thr, sens_umbral_medio=mt['sens'], spec_umbral_medio=mt['spec'], f1_ensemble=mt['f1'], mcc_ensemble=mt['mcc'], auc_test=A(yt, pa), auc_grupoA=A(yt[is_a], pa[is_a]), auc_emp=A(yd[io_], P['oof'][io_]), copias_por_pliegue=[int(len(c['y'])) for c in cop], copias_malignas=[int(c['y'].sum()) for c in cop])
json.dump(res, open(os.path.join(OUT, 'propuesto.json'), 'w'), indent=1, default=float)

def grupo(rows, split):
    nod = pd.read_csv(os.path.join(DP.LIDC, split, 'manifests', 'nodule_manifest.csv'))
    k = nod[['patient_id', 'instance_id', 'consensus_method']].rename(columns={'instance_id': 'nodule_id'})
    k['nodule_id'] = k['nodule_id'].astype(int)
    r = rows[['patient_id', 'nodule_id']].copy()
    r['nodule_id'] = pd.to_numeric(r['nodule_id']).astype(int)
    mm = r.merge(k, on=['patient_id', 'nodule_id'], how='left')
    assert len(mm) == len(rows)
    return mm['consensus_method'].values == 'majority'
isA = np.concatenate([grupo(tr, 'train'), grupo(va, 'val')])
pA = emparejar(isA)
ioA = pA.ravel()
rA = np.random.default_rng(11)
BA = [pA[rA.integers(0, len(pA), len(pA))].ravel() for _ in range(5000)]
GA = []
for nm, o in [('proposed', P['oof']), ('diameter', dd)]:
    b = [A(yd[s], o[s]) for s in BA]
    lo, hi = pct(b)
    GA.append(dict(metodo=nm, pares=len(pA), auc=A(yd[ioA], o[ioA]), lo=lo, hi=hi))
pd.DataFrame(GA).to_csv(os.path.join(OUT, 'grupoA.csv'), index=False)
ci, cj = np.where((yt[:, None] == 1) & (yt[None, :] == 0) & (np.abs(dt[:, None] - dt[None, :]) <= 1.0))
up, inv = np.unique(te['pids'].astype(str), return_inverse=True)
rr = np.random.default_rng(11)
Wc = []
for _ in range(5000):
    k = np.bincount(rr.integers(0, len(up), len(up)), minlength=len(up))[inv]
    w = k[ci] * k[cj]
    if w.sum() > 0:
        Wc.append(w)

def auc_pares(s, w=None):
    d = s[ci] - s[cj]
    return np.average((d > 0) + 0.5 * (d == 0), weights=w)
TP = []
for nm, s in [('proposed', P['test']), ('diameter', dt)]:
    b = [auc_pares(s, w) for w in Wc]
    lo, hi = pct(b)
    TP.append(dict(metodo=nm, pares=len(ci), auc=auc_pares(s), lo=lo, hi=hi))
pd.DataFrame(TP).to_csv(os.path.join(OUT, 'test_pares.csv'), index=False)
pd.set_option('display.width', 300)
pd.set_option('display.max_columns', 40)
print(t1[['metodo', 'semillas', 'auc_test', 'test_lo', 'test_hi', 'd_test', 'd_test_lo', 'd_test_hi', 'auc_emp', 'emp_lo', 'emp_hi', 'd_emp', 'd_emp_lo', 'd_emp_hi', 'p_emp']].round(4).to_string(index=False))
print(t2[['variante', 'semillas', 'oof_mcc', 'f1', 'auc_test', 'auc_emp', 'emp_lo', 'emp_hi', 'd_emp', 'd_emp_lo', 'd_emp_hi', 'p_emp', 'p_emp_holm', 'd_test', 'd_test_lo', 'd_test_hi']].round(4).to_string(index=False))
print(json.dumps(res, indent=1, default=float))
print(pd.DataFrame(GA).round(4).to_string(index=False))
print(pd.DataFrame(TP).round(4).to_string(index=False))
print('RESUMEN_LISTO')
