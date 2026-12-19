import json, os, sys
import numpy as np, pandas as pd
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
S20 = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5')
src = open(os.path.join(S20, 'metricas_umbral_20260929', 'metricas_umbral_r5.py'), encoding='utf-8').read()
exec(compile(src.split('# ───────────────────────────── métodos (orden de presentación)')[0], 'metricas_umbral_defs', 'exec'))
src = open(os.path.join(S20, 'metricas_umbral_20260929', 'conforme_eval_r5.py'), encoding='utf-8').read()
exec(compile(src.split('# ── LIDC-IDRI, test')[0], 'conforme_defs', 'exec'))
LU = os.path.join(S20, 'reenvio', 'luna25')
L25 = os.path.join(S20, 'luna25')
FIL = pd.read_csv(os.path.join(L25, 'prep', 'filas.csv'))
ids = FIL['NoduleID'].values.astype(str)
EL = json.load(open(os.path.join(S20, 'reenvio', 'fusion', 'eleccion.json')))
ZL = np.load(os.path.join(S20, 'reenvio', 'fusion', 'pred_luna25.npz'))
zo = np.load(os.path.join(L25, 'pred', 'predicciones.npz'))
zc = np.load(os.path.join(LU, 'pred_c2_s0.npz'))
zfu = np.load(os.path.join(LU, 'fuentes_pred.npz'))
for z in (ZL, zo, zc, zfu):
    assert (z['NoduleID'].astype(str) == ids).all()
o_c2, _ = fin('ft/C2', (0,))
o_mt, _ = fin('ref/MTNet_guarda', (0,))
NFU = f'Fusión (KAN[PeriKAN+CT-FM+Radiómica])'
SL = {NFU: (ZL['oof_s0'], ZL['luna25']), 'PeriKAN C2 (s0)': (o_c2, zc['P'].mean(0)), 'MT-Net, nuestro protocolo (s0)': (o_mt, zo['PMT'][0].mean(0))}
ra = K.referencia('A_radiomics_RF')
SL['CT-FM, sonda lineal'] = (zfu['ctfm_oof'], zfu['ctfm'])
SL['Radiómica + RF (5 semillas)'] = (ra['oof'], zfu['radiomica'].mean(0))
for f, nombres in (('pred_nodulex_s0.npz', ('NoduleX, solo CNN', 'NoduleX, CNN + radiómica + RF', 'NoduleX, configuración original')), ('pred_clip_s0.npz', ('CLIP_nodule, Zhuang 2025',))):
    p = os.path.join(LU, f)
    if not os.path.exists(p):
        print(f'(aún no existe {f})', flush=True)
        continue
    z = np.load(p, allow_pickle=True)
    assert (z['NoduleID'].astype(str) == ids).all()
    for i, n in enumerate(nombres):
        SL[n] = (z['oof'][i], z['luna25'][i])
lab = pd.read_csv(os.path.join(SW, 'datos_externos', 'LUNA25', 'LUNA25_Public_Training_Development_Data.csv')).groupby('NoduleID')['label'].first()
yl = lab.loc[ids].values.astype(int)
dl = FIL['diam_etapa1'].values.astype(float)
ok = np.isfinite(dl)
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

def thr(o):
    return float(np.mean([umbral(x) for x in o])) if np.ndim(o) == 2 else umbral(o)
CL = {n: (s, thr(o)) for n, (o, s) in SL.items()}
CL['Diámetro de la Etapa 1'] = (dl, umbral(K.dd))
CLAVES = ['acc', 'sens', 'spec', 'f1_macro', 'mcc', 'bacc']
filas, BL = ([], {})
for sub, m in (('con diámetro', ok), ('todos', np.ones(len(yl), bool))):
    for n, (s, t) in CL.items():
        if n.startswith('Diámetro') and sub == 'todos':
            continue
        e = met(yl[m], s[m], t)
        Bm = rapido_w(yl[m], (s[m] >= t).astype(int), WB[:, m])
        ba = auc_boot(yl[m], s[m], WB[:, m])
        BL[sub, n] = (Bm, e, ba)
        f = dict(subconjunto=sub, metodo=n, n=int(m.sum()), malignos=int(yl[m].sum()), umbral=t, auc=roc_auc_score(yl[m], s[m]), auc_lo=pct(ba)[0], auc_hi=pct(ba)[1], **e)
        for c in CLAVES:
            f[f'{c}_lo'], f[f'{c}_hi'] = pct(Bm[c])
        filas.append(f)
difs = []
for sub in ('con diámetro', 'todos'):
    A_, ea, aa = (BL[sub, NFU][0], BL[sub, NFU][1], BL[sub, NFU][2])
    for n in CL:
        if n == NFU or (sub, n) not in BL:
            continue
        B_, eb, ab = BL[sub, n]
        r = dict(subconjunto=sub, frente_a=n)
        for c in CLAVES:
            r[f'd_{c}'] = ea[c] - eb[c]
            r[f'd_{c}_lo'], r[f'd_{c}_hi'] = pct(A_[c] - B_[c])
            r[f'p_{c}'] = pval(A_[c] - B_[c])
        m = ok if sub == 'con diámetro' else np.ones(len(yl), bool)
        r['d_auc'] = roc_auc_score(yl[m], CL[NFU][0][m]) - roc_auc_score(yl[m], CL[n][0][m])
        r['d_auc_lo'], r['d_auc_hi'] = pct(aa - ab)
        r['p_auc'] = pval(aa - ab)
        difs.append(r)
T = pd.DataFrame(filas)
D = pd.DataFrame(difs)
T.to_csv(os.path.join(LU, 'competidores_metricas.csv'), index=False)
D.to_csv(os.path.join(LU, 'competidores_diferencias.csv'), index=False)
pd.set_option('display.width', 250)
pd.set_option('display.max_colwidth', 45)
print(T[T.subconjunto == 'con diámetro'][['metodo', 'auc', 'acc', 'sens', 'spec', 'f1_macro', 'mcc']].sort_values('auc', ascending=False).round(3).to_string(index=False), flush=True)
fmt = lambda r, p: f"{r[p]:+.3f} [{r[p + '_lo']:+.3f},{r[p + '_hi']:+.3f}]"
print(pd.DataFrame([dict(frente_a=r['frente_a'], auc=fmt(r, 'd_auc'), acc=fmt(r, 'd_acc'), sens=fmt(r, 'd_sens'), spec=fmt(r, 'd_spec'), mcc=fmt(r, 'd_mcc')) for _, r in D[D.subconjunto == 'con diámetro'].iterrows()]).to_string(index=False), flush=True)
print('LUNA25_COMPETIDORES_LISTO', flush=True)
