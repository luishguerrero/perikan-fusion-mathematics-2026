import json, os, sys, time
import numpy as np, pandas as pd
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
S20 = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5')
src = open(os.path.join(S20, 'metricas_umbral_20260929', 'metricas_umbral_r5.py'), encoding='utf-8').read()
exec(compile(src.split('# ───────────────────────────── métodos (orden de presentación)')[0], 'metricas_umbral_defs', 'exec'))
src = open(os.path.join(S20, 'metricas_umbral_20260929', 'conforme_eval_r5.py'), encoding='utf-8').read()
exec(compile(src.split('# ── LIDC-IDRI, test')[0], 'conforme_defs', 'exec'))
A0 = sys.argv[1:]
SECO = '--seco' in A0
FD = os.path.join(K.S20, 'reenvio', A0[A0.index('--dir') + 1] if '--dir' in A0 else 'fusion_definitiva')
OUTF = os.path.join(FD, 'final')
MARCA = os.path.join(OUTF, 'LUNA25_EVALUADO')
if not SECO and (not os.path.exists(os.path.join(OUTF, 'TEST_EVALUADO'))):
    sys.exit('ABORTO: primero tabla_definitiva_r5.py (test), luego LUNA25')
EL = json.load(open(os.path.join(FD, 'eleccion.json')))
FO = pd.read_csv(os.path.join(FD, 'fusion_oof.csv'))
PAPEL = dict(zip(FO.fusion, FO.papel))
ZF = np.load(os.path.join(FD, 'pred_test.npz'))
NF = list(ZF['nombres'])
ZL = np.load(os.path.join(FD, 'pred_luna25.npz'))
NL = list(ZL['nombres'])
assert str(ZL['fusion']) == EL['fusion'] and NL == NF
LU = os.path.join(K.S20, 'reenvio', 'luna25')
L25 = os.path.join(K.S20, 'luna25')
FIL = pd.read_csv(os.path.join(L25, 'prep', 'filas.csv'))
ids = FIL['NoduleID'].values.astype(str)
zo = np.load(os.path.join(L25, 'pred', 'predicciones.npz'))
for z in (ZL, zo):
    assert (z['NoduleID'].astype(str) == ids).all()
if os.path.exists(MARCA):
    sys.exit(f'ABORTO: LUNA25 de la fusión definitiva ya evaluado ({open(MARCA).read().strip()})')
NFU = 'PeriKAN-Fusion (definitiva)'
etiqueta = lambda n: NFU if n == EL['fusion'] else f'{PAPEL[n]}: {n}'
SL = {etiqueta(n): (ZL['oof'][i], ZL['luna'][i]) for i, n in enumerate(NL)}
SL = {NFU: SL.pop(NFU), **SL}
o_mt, _ = fin('ref/MTNet_guarda', (0,))
SL['MT-Net, nuestro protocolo (s0)'] = (o_mt, zo['PMT'][0].mean(0))
for f, nombres in (('pred_nodulex_s0.npz', ('NoduleX, solo CNN (s0)', 'NoduleX, CNN + radiómica + RF (s0)', 'NoduleX, configuración original (s0)')), ('pred_clip_s0.npz', ('CLIP_nodule, Zhuang 2025 (s0)',))):
    z = np.load(os.path.join(LU, f), allow_pickle=True)
    assert (z['NoduleID'].astype(str) == ids).all()
    for i, n in enumerate(nombres):
        SL[n] = (z['oof'][i], z['luna25'][i])
bd, bt = (bandas(K.dd), bandas(K.dt))
f2 = lambda n: (ZF['oof'][NF.index(n)], ZF['test'][NF.index(n)])

def es0(dirrel):
    o = np.full(len(yd), np.nan)
    t = []
    for k in range(5):
        z = np.load(os.path.join(K.S20, dirrel, f'es_s0_f{k}.npz'))
        assert (z['idx_k'] == folds[k][1]).all()
        o[z['idx_k']] = z['pred_k']
        t.append(z['pred_te'])
    return (o, np.mean(t, 0))
rmed = lambda nombre: (lambda D: (D['oof'].mean(0), D['test'].mean(0)))(ref(nombre))
NSA = [n for n in NF if PAPEL[n] == 'sin aumentaciones nuevas'][0]
MT = {'Solo tamaño (RL, log diámetro)': solo_tamano(K.dd, K.dt), NFU: f2(EL['fusion']), 'PeriKAN definitiva (5 semillas)': f2('PeriKAN'), 'CT-FM, sonda aug32': f2('CT-FM'), 'Radiómica + RF': f2('Radiomica'), f'sin aumentaciones nuevas: {NSA}': f2(NSA), 'MT-Net, nuestro protocolo': fin('ref/MTNet', K.SEMILLAS), 'NoduleX, solo CNN': rmed('SOTA_NoduleX_CNN47'), 'NoduleX, configuración original': rmed('SOTA_NoduleX_CNN47_RF_fiel'), 'CLIP_nodule, Zhuang 2025 (s0)': es0('clip_nodule')}
if SECO:
    for n, (o, l) in SL.items():
        assert o.shape == (len(yd),) and l.shape == (len(ids),) and np.isfinite(l).all(), n
    for n, (o, t) in MT.items():
        assert len(o) == len(yd) and len(t) == len(yt) and np.isfinite(t).all(), n
    sys.exit(f'SECO_OK: LUNA25 {len(SL)} modelos + diámetro, conforme del test {len(MT)} modelos; sin etiquetas de LUNA25 ni marca')
open(MARCA, 'w').write(f"etiquetas de LUNA25 leídas {time.strftime('%Y-%m-%dT%H:%M:%S')} · fusión definitiva {EL['fusion']} · {EL['perikan_dir']}\n")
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
    return (gp * (np.cumsum(gn, axis=1) - gn + 0.5 * gn)).sum(1) / np.maximum(gp.sum(1) * gn.sum(1), 1e-12)
CLAVES = ['acc', 'sens', 'spec', 'f1_mal', 'f1_macro', 'mcc', 'bacc']
CL = {k: (v[1], umbral(v[0])) for k, v in SL.items()}
CL['Diámetro de la Etapa 1'] = (dl, umbral(K.dd))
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
    A_, ea, aa = BL[sub, NFU]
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
LUT = pd.DataFrame(filas)
LUT.to_csv(os.path.join(OUTF, 'luna25_definitiva.csv'), index=False)
LUD = pd.DataFrame(difs)
LUD.to_csv(os.path.join(OUTF, 'luna25_diferencias.csv'), index=False)
filas, CORR = ([], {})
for n, (o, t) in MT.items():
    f, CORR[n] = resumen(n, conjuntos(o, yd, bd, t, bt), yt, bt, 'LIDC-IDRI test')
    filas += f
FT = pd.DataFrame(filas)
FT.to_csv(os.path.join(OUTF, 'conforme_test.csv'), index=False)
pid_t = K.te['pids'].astype(str)
dc = []
BANDAS = lambda b: [('<6 mm', b == 0), ('6-8 mm', b == 1), ('8-15 mm', b == 2), ('>=15 mm', b == 3), ('todas', b >= 0)]
for n in MT:
    if n.startswith('Solo'):
        continue
    for nb, m in BANDAS(bt):
        d, lo, hi, p = dif_boot(CORR[n], CORR['Solo tamaño (RL, log diámetro)'], m, pid_t)
        dc.append(dict(cohorte='LIDC-IDRI test', modelo=n, banda=nb, d_correctas=d, lo=lo, hi=hi, p=p))
bl = bandas(dl)
ML = {'Solo tamaño (RL, log diámetro)': solo_tamano(K.dd, dl), **SL}
filas, CLL = ([], {})
for n, (o, t) in ML.items():
    f, CLL[n] = resumen(n, conjuntos(o, yd, bd, t, bl), yl, bl, 'LUNA25')
    filas += f
FLU = pd.DataFrame(filas)
FLU.to_csv(os.path.join(OUTF, 'conforme_luna25.csv'), index=False)
for n in ML:
    if n.startswith('Solo'):
        continue
    for nb, m in BANDAS(bl):
        d, lo, hi, p = dif_boot(CLL[n], CLL['Solo tamaño (RL, log diámetro)'], m, pid_l)
        dc.append(dict(cohorte='LUNA25', modelo=n, banda=nb, d_correctas=d, lo=lo, hi=hi, p=p))
DC = pd.DataFrame(dc)
DC.to_csv(os.path.join(OUTF, 'conforme_diferencias.csv'), index=False)
pd.set_option('display.width', 300)
pd.set_option('display.max_colwidth', 60)
print(LUT[LUT.subconjunto == 'con diámetro'][['metodo', 'n', 'auc', 'acc', 'sens', 'spec', 'f1_macro', 'mcc', 'mcc_lo', 'mcc_hi']].round(3).to_string(index=False))
fmt = lambda r, p: f"{r[p]:+.3f} [{r[p + '_lo']:+.3f},{r[p + '_hi']:+.3f}]"
print(pd.DataFrame([dict(frente_a=r['frente_a'][:60], auc=fmt(r, 'd_auc'), acc=fmt(r, 'd_acc'), sens=fmt(r, 'd_sens'), spec=fmt(r, 'd_spec'), mcc=fmt(r, 'd_mcc')) for _, r in LUD[LUD.subconjunto == 'con diámetro'].iterrows()]).to_string(index=False))
c = ['cohorte', 'modelo', 'banda', 'n', 'malignos', 'cobertura_malignos', 'cobertura_benignos', 'decisiones_correctas', 'dc_lo', 'dc_hi', 'no_se']
print(FT[c].round(3).to_string(index=False))
print(FLU[c].round(3).to_string(index=False))
print(DC[DC.banda == 'todas'].round(3).to_string(index=False))
open(MARCA, 'a').write(f"fin {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
print('LUNA25_DEFINITIVO_LISTO', flush=True)
