import json, os, sys, time
import numpy as np, pandas as pd
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
S20 = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5')
src = open(os.path.join(S20, 'metricas_umbral_20260929', 'metricas_umbral_r5.py'), encoding='utf-8').read()
exec(compile(src.split('# ───────────────────────────── métodos (orden de presentación)')[0], 'metricas_umbral_defs', 'exec'))
src = open(os.path.join(S20, 'metricas_umbral_20260929', 'conforme_eval_r5.py'), encoding='utf-8').read()
exec(compile(src.split('# ── LIDC-IDRI, test')[0], 'conforme_defs', 'exec'))
OUTF = os.path.join(K.S20, 'reenvio', 'final')
os.makedirs(OUTF, exist_ok=True)
MARCA = os.path.join(OUTF, 'LUNA25_EVALUADO')
EL = json.load(open(os.path.join(K.S20, 'reenvio', 'fusion', 'eleccion.json')))
ZF = np.load(os.path.join(K.S20, 'reenvio', 'fusion', 'pred_test.npz'))
NF = list(ZF['nombres'])
ZL = np.load(os.path.join(K.S20, 'reenvio', 'fusion', 'pred_luna25.npz'))
assert str(ZL['fusion']) == EL['fusion']
L25 = os.path.join(K.S20, 'luna25')
FIL = pd.read_csv(os.path.join(L25, 'prep', 'filas.csv'))
ids = FIL['NoduleID'].values.astype(str)
zo = np.load(os.path.join(L25, 'pred', 'predicciones.npz'))
zc = np.load(os.path.join(K.S20, 'reenvio', 'luna25', 'pred_c2_s0.npz'))
zfu = np.load(os.path.join(K.S20, 'reenvio', 'luna25', 'fuentes_pred.npz'))
assert (zo['NoduleID'] == ids).all() and (zc['NoduleID'] == ids).all() and (ZL['NoduleID'] == ids).all() and (list(zo['semillas']) == [0])
if os.path.exists(MARCA):
    sys.exit(f'ABORTO: LUNA25 final ya evaluado ({open(MARCA).read().strip()})')
o_c2, _ = fin('ft/C2', (0,))
o_c3, _ = fin('ft/C3', (0,))
o_mt, _ = fin('ref/MTNet_guarda', (0,))
NFU = 'Fusión final (' + EL['fusion'] + ')'
SL = {'PeriKAN, pesos por clase (C2)': (o_c2, zc['P'].mean(0)), 'PeriKAN, pesos por tamaño (C3)': (o_c3, zo['PC3'][0].mean(0)), 'MT-Net, nuestro protocolo': (o_mt, zo['PMT'][0].mean(0)), NFU: (ZL['oof_s0'], ZL['luna25'])}
open(MARCA, 'w').write(f"etiquetas de LUNA25 leídas {time.strftime('%Y-%m-%dT%H:%M:%S')} · fusión {EL['fusion']}\n")
lab = pd.read_csv(os.path.join(SW, 'datos_externos', 'LUNA25', 'LUNA25_Public_Training_Development_Data.csv')).groupby('NoduleID')['label'].agg(['first', 'nunique'])
assert (lab['nunique'] == 1).all()
yl = lab.loc[ids, 'first'].values.astype(int)
dl = FIL['diam_etapa1'].values.astype(float)
ok = np.isfinite(dl)
pid_l = FIL['PatientID'].values.astype(str)
up, inv = np.unique(pid_l, return_inverse=True)
rng = np.random.default_rng(11)
WB = np.array([np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up))[inv] for _ in range(5000)], float)

def auc_boot(y, s, W):
    o = np.argsort(s, kind='mergesort')
    s_, y_, W_ = (s[o], y[o], W[:, o])
    _, ini = np.unique(s_, return_index=True)
    gn = np.add.reduceat(W_ * (y_ == 0), ini, axis=1)
    gp = np.add.reduceat(W_ * (y_ == 1), ini, axis=1)
    num = (gp * (np.cumsum(gn, axis=1) - gn + 0.5 * gn)).sum(1)
    return num / np.maximum(gp.sum(1) * gn.sum(1), 1e-12)
CLAVES = ['acc', 'sens', 'spec', 'f1_mal', 'f1_macro', 'mcc', 'bacc']
filas, BL = ([], {})
CL = {k: (v[1], umbral(v[0])) for k, v in SL.items()}
CL['Diámetro de la Etapa 1'] = (dl, umbral(K.dd))
for sub, m in [('todos', np.ones(len(yl), bool)), ('con diámetro', ok)]:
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
PARES = [(NFU, 'MT-Net, nuestro protocolo'), (NFU, 'PeriKAN, pesos por clase (C2)'), ('PeriKAN, pesos por clase (C2)', 'MT-Net, nuestro protocolo'), (NFU, 'PeriKAN, pesos por tamaño (C3)')]
for sub in ('todos', 'con diámetro'):
    for a_, b_ in PARES + ([(NFU, 'Diámetro de la Etapa 1')] if sub == 'con diámetro' else []):
        (A_, ea, aa), (B_, eb, ab) = (BL[sub, a_], BL[sub, b_])
        r = dict(subconjunto=sub, a=a_, b=b_)
        for c in ['acc', 'sens', 'spec', 'f1_macro', 'mcc']:
            d = A_[c] - B_[c]
            r.update({f'd_{c}': ea[c] - eb[c], f'd_{c}_lo': pct(d)[0], f'd_{c}_hi': pct(d)[1], f'p_{c}': pval(d)})
        d = aa - ab
        m = ok if sub == 'con diámetro' else np.ones(len(yl), bool)
        r.update(d_auc=roc_auc_score(yl[m], CL[a_][0][m]) - roc_auc_score(yl[m], CL[b_][0][m]), d_auc_lo=pct(d)[0], d_auc_hi=pct(d)[1], p_auc=pval(d))
        difs.append(r)
LU = pd.DataFrame(filas)
LU.to_csv(os.path.join(OUTF, 'luna25_final.csv'), index=False)
LD = pd.DataFrame(difs)
LD.to_csv(os.path.join(OUTF, 'luna25_diferencias.csv'), index=False)
bd, bt = (bandas(K.dd), bandas(K.dt))
f2 = lambda n: (ZF['oof'][NF.index(n)], ZF['test'][NF.index(n)])
MT = {'Solo tamaño (RL, log diámetro)': solo_tamano(K.dd, K.dt), 'PeriKAN, pesos por clase (C2)': fin('ft/C2', K.SEMILLAS), 'PeriKAN, pesos por tamaño (C3)': fin('ft/C3', K.SEMILLAS), 'MT-Net, nuestro protocolo': fin('ref/MTNet', K.SEMILLAS), 'Radiómica + RF': f2('Radiomica'), 'CT-FM, sonda lineal': (zfu['ctfm_oof'], zfu['ctfm_test']), NFU: f2(EL['fusion'])}
filas, CORR = ([], {})
for n, (o, t) in MT.items():
    f, CORR[n] = resumen(n, conjuntos(o, yd, bd, t, bt), yt, bt, 'LIDC-IDRI test')
    filas += f
FT = pd.DataFrame(filas)
FT.to_csv(os.path.join(OUTF, 'conforme_final_test.csv'), index=False)
pid_t = K.te['pids'].astype(str)
dc = []
for n in MT:
    if n.startswith('Solo'):
        continue
    for nb, m in [('<6 mm', bt == 0), ('6-8 mm', bt == 1), ('8-15 mm', bt == 2), ('>=15 mm', bt == 3), ('todas', bt >= 0)]:
        d, lo, hi, p = dif_boot(CORR[n], CORR['Solo tamaño (RL, log diámetro)'], m, pid_t)
        dc.append(dict(cohorte='LIDC-IDRI test', modelo=n, banda=nb, d_correctas=d, lo=lo, hi=hi, p=p))
bl = bandas(dl)
ML = {'Solo tamaño (RL, log diámetro)': solo_tamano(K.dd, dl), **SL}
filas, CLL = ([], {})
for n, (o, t) in ML.items():
    f, CLL[n] = resumen(n, conjuntos(o, yd, bd, t, bl), yl, bl, 'LUNA25')
    filas += f
FL = pd.DataFrame(filas)
FL.to_csv(os.path.join(OUTF, 'conforme_final_luna25.csv'), index=False)
for n in ML:
    if n.startswith('Solo'):
        continue
    for nb, m in [('<6 mm', bl == 0), ('6-8 mm', bl == 1), ('8-15 mm', bl == 2), ('>=15 mm', bl == 3), ('todas', bl >= 0)]:
        d, lo, hi, p = dif_boot(CLL[n], CLL['Solo tamaño (RL, log diámetro)'], m, pid_l)
        dc.append(dict(cohorte='LUNA25', modelo=n, banda=nb, d_correctas=d, lo=lo, hi=hi, p=p))
DC = pd.DataFrame(dc)
DC.to_csv(os.path.join(OUTF, 'conforme_final_diferencias.csv'), index=False)
pd.set_option('display.width', 280)
pd.set_option('display.max_colwidth', 45)
print(LU[['subconjunto', 'metodo', 'n', 'auc', 'acc', 'sens', 'spec', 'f1_macro', 'mcc', 'mcc_lo', 'mcc_hi']].round(3).to_string(index=False))
print(LD[['subconjunto', 'a', 'b', 'd_mcc', 'd_mcc_lo', 'd_mcc_hi', 'd_acc', 'd_acc_lo', 'd_acc_hi', 'd_auc', 'd_auc_lo', 'd_auc_hi']].round(3).to_string(index=False))
c = ['cohorte', 'modelo', 'banda', 'n', 'malignos', 'cobertura_malignos', 'cobertura_benignos', 'decisiones_correctas', 'dc_lo', 'dc_hi', 'no_se']
print(FT[c].round(3).to_string(index=False))
print(FL[c].round(3).to_string(index=False))
print(DC.round(3).to_string(index=False))
open(MARCA, 'a').write(f"fin {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
print('FINAL_LUNA25_CONFORME_LISTO', flush=True)
