import argparse, json, os, sys
import numpy as np, pandas as pd, torch
ap = argparse.ArgumentParser()
ap.add_argument('--perikan', default='C2')
ap.add_argument('--rep', type=int, default=30)
A = ap.parse_args()
torch.set_num_threads(8)
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
R2 = os.path.join(SW, 'runs', 'revision_R2_20260916')
S20 = os.path.join(R2, 'S20_R5')
sys.path.insert(0, SW)
sys.path.insert(0, os.path.join(R2, 'code'))
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
import comun_r5 as K
from celdas_r2 import head_de
from benchmark_pooling_methods import make_classifier
from stats_paired import find_opt_thr
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
yd, folds = (K.yd, K.folds)
NOM = ['img_mmean (nódulo)', 'img_msd (nódulo)', 'img_mp10 (nódulo)', 'img_mp90 (nódulo)', 'img_rmean (anillo)', 'img_rsd (anillo)', 'img_rp10 (anillo)', 'img_rp90 (anillo)', 'geo0 fracción de volumen', 'geo1 elongación', 'geo2 aplanamiento', 'geo3 asimetría']
COL = list(range(2880, 2892))
cand = A.perikan.split('_')[0]
RS = np.load(os.path.join(S20, 'ft_cabeza', cand, 'rasgos.npz'))
Z, fold_of = (RS['Z_dev'].astype(np.float64), RS['fold_of'])
PAR = os.path.join(S20, 'parches')
X0 = np.hstack([np.load(os.path.join(PAR, 'dev_msgfull.npy')), np.load(os.path.join(PAR, 'dev_extra.npy'))])
assert np.allclose(Z[:, 2880:], X0[:, 2880:]), 'los 12 descriptores de los rasgos no son los de la caché'
p = json.load(open(os.path.join(R2, 'S16', 'ganador.json')))
p = p.get('best_params', p)
hc = head_de(p, 'KAN')
DIRP = os.path.join(S20, 'ft', A.perikan) if os.path.exists(os.path.join(S20, 'ft', A.perikan, 'estado_s0_f0.pt')) else os.path.join(S20, 'ft', A.perikan, 's0_solo')
CAB, MS = ([], [])
for k in range(5):
    est = torch.load(os.path.join(DIRP, f'estado_s0_f{k}.pt'), map_location='cpu')
    st = {kk[len('head.'):]: v.float() if v.is_floating_point() else v for kk, v in est.items() if kk.startswith('head.')}
    m = make_classifier(hc, 2892, torch.device('cpu'), seed=0)
    m.load_state_dict(st, strict=True)
    m.eval()
    CAB.append(m)
    tr = np.sort(folds[k][0])
    mu = X0[tr].mean(0)
    sd = X0[tr].std(0)
    sd[sd < 10 * np.finfo(np.float64).eps] = 1.0
    MS.append((mu, sd))

def perikan(Zp):
    o = np.zeros(len(yd))
    for k, (_, vl) in enumerate(folds):
        mu, sd = MS[k]
        xs = torch.from_numpy(np.clip((Zp[vl] - mu) / sd, -10, 10)).float()
        with torch.no_grad():
            o[vl] = torch.softmax(CAB[k](xs).float(), 1)[:, 1].numpy()
    return o
o0 = perikan(Z)
ref = np.full(len(yd), np.nan)
for k in range(5):
    zf = np.load(os.path.join(DIRP, f'fin_s0_f{k}.npz'))
    assert (zf['idx_k'] == folds[k][1]).all()
    ref[zf['idx_k']] = zf['pred_k']
print(f'control: cabeza sobre rasgos frente a fin_s0: max |Δp| {np.abs(o0 - ref).max():.2e}, mediana {np.median(np.abs(o0 - ref)):.2e}', flush=True)
logit = lambda q: np.log(np.clip(q, 1e-06, 1 - 1e-06) / (1 - np.clip(q, 1e-06, 1 - 1e-06)))
umbral = lambda o: float(np.mean([find_opt_thr(yd[vl], o[vl]) for _, vl in folds]))
zc = np.load(os.path.join(SW, 'runs', 'pretrained_R3', 'emb_region_ctfm.npz'))
Xc = zc['X_dev']

def sonda():

    def oof_de(c):
        o = np.zeros(len(yd))
        for trn, vl in folds:
            sc = StandardScaler().fit(Xc[trn])
            o[vl] = LogisticRegression(C=c, max_iter=5000, class_weight='balanced').fit(sc.transform(Xc[trn]), yd[trn]).predict_proba(sc.transform(Xc[vl]))[:, 1]
        return o
    sel = {c: matthews_corrcoef(yd, (oof_de(c) >= 0.5).astype(int)) for c in (0.0001, 0.001, 0.01, 0.1, 1.0)}
    return oof_de(max(sel, key=sel.get))
CT, RA = (logit(sonda()), logit(K.referencia('A_radiomics_RF')['oof'].mean(0)))
X = np.column_stack([logit(ref), CT, RA])
META = []
for trn, vl in folds:
    META.append(make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2, extrapolation='linear'), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced')).fit(X[trn], yd[trn]))

def fusion(pk):
    o = np.zeros(len(yd))
    Xp = np.column_stack([logit(pk), CT, RA])
    for k, (_, vl) in enumerate(folds):
        o[vl] = META[k].predict_proba(Xp[vl])[:, 1]
    return o
f0 = fusion(o0)
tp, tf = (umbral(o0), umbral(f0))
base = dict(p_auc=roc_auc_score(yd, o0), p_mcc=matthews_corrcoef(yd, (o0 >= tp).astype(int)), f_auc=roc_auc_score(yd, f0), f_mcc=matthews_corrcoef(yd, (f0 >= tf).astype(int)))
print('sin desordenar:', {k: round(v, 4) for k, v in base.items()}, flush=True)
rng = np.random.default_rng(0)
filas = []
GRUPOS = [(n, [c]) for n, c in zip(NOM, COL)] + [('GRUPO 8 de intensidad', COL[:8]), ('GRUPO 4 geométricos', COL[8:])]
for nombre, cols in GRUPOS:
    D = []
    for r in range(A.rep):
        Zp = Z.copy()
        for _, vl in folds:
            perm = rng.permutation(vl)
            Zp[np.ix_(vl, cols)] = Z[np.ix_(perm, cols)]
        o = perikan(Zp)
        f = fusion(o)
        D.append([base['p_auc'] - roc_auc_score(yd, o), base['p_mcc'] - matthews_corrcoef(yd, (o >= tp).astype(int)), base['f_auc'] - roc_auc_score(yd, f), base['f_mcc'] - matthews_corrcoef(yd, (f >= tf).astype(int))])
    D = np.array(D)
    filas.append(dict(descriptor=nombre, perikan_caida_auc=D[:, 0].mean(), perikan_caida_auc_de=D[:, 0].std(), perikan_caida_mcc=D[:, 1].mean(), fusion_caida_auc=D[:, 2].mean(), fusion_caida_auc_de=D[:, 2].std(), fusion_caida_mcc=D[:, 3].mean(), fusion_caida_mcc_de=D[:, 3].std()))
    print(f'  {nombre:28s} PeriKAN ΔAUC {D[:, 0].mean():+.4f} ΔMCC {D[:, 1].mean():+.4f} · fusión ΔAUC {D[:, 2].mean():+.4f} ΔMCC {D[:, 3].mean():+.4f}', flush=True)
T = pd.DataFrame(filas)
os.makedirs(os.path.join(S20, 'reenvio', 'ablaciones', A.perikan), exist_ok=True)
T.to_csv(os.path.join(S20, 'reenvio', 'ablaciones', A.perikan, 'importancia_descriptores.csv'), index=False)
pd.set_option('display.width', 220)
print(T.sort_values('perikan_caida_auc', ascending=False).round(4).to_string(index=False), flush=True)
print('IMPORTANCIA_LISTA', flush=True)
