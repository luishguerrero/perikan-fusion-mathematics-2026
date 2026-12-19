import json, os, sys, time
import numpy as np, pandas as pd
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
S20 = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5')
src = open(os.path.join(S20, 'metricas_umbral_20260929', 'metricas_umbral_r5.py'), encoding='utf-8').read()
exec(compile(src.split('# ───────────────────────────── métodos (orden de presentación)')[0], 'metricas_umbral_defs', 'exec'))
src = open(os.path.join(S20, 'metricas_umbral_20260929', 'conforme_eval_r5.py'), encoding='utf-8').read()
exec(compile(src.split('# ── LIDC-IDRI, test')[0], 'conforme_defs', 'exec'))
SECO = '--seco' in sys.argv
FD = os.path.join(K.S20, 'reenvio', 'fusion_definitiva')
OUTF = os.path.join(FD, 'final_lndb')
os.makedirs(OUTF, exist_ok=True)
MARCA = os.path.join(OUTF, 'LNDB_EVALUADO')
LDB = os.path.join(K.S20, 'reenvio', 'lndb')
LN = os.path.join(SW, 'datos_externos', 'LNDb')
FO = pd.read_csv(os.path.join(FD, 'fusion_oof.csv'))
PAPEL = dict(zip(FO.fusion, FO.papel))
EL = json.load(open(os.path.join(FD, 'eleccion.json')))
FIL = pd.read_csv(os.path.join(K.S20, 'lndb', 'prep', 'filas.csv'))
ids = FIL['NoduleID'].values.astype(str)
N = len(ids)
Z = np.load(os.path.join(FD, 'lndb', 'pred_lndb.npz'))
assert (Z['NoduleID'].astype(str) == ids).all()
NFU = 'PeriKAN-Fusion (definitiva)'
etq = lambda n: NFU if n == EL['fusion'] else f"{PAPEL.get(n, 'fuente')}: {n}"
SL = {etq(n): (Z['oof'][i], Z['lndb'][i]) for i, n in enumerate(Z['nombres'])}
SL = {NFU: SL.pop(NFU), **SL}
no_eval = []
for f, nm in (('pred_mtnet_s0.npz', 'MT-Net, nuestro protocolo (s0)'), ('pred_nodulex_s0.npz', None), ('pred_clip_s0.npz', None)):
    p = os.path.join(LDB, f)
    if not os.path.exists(p):
        no_eval.append(f)
        continue
    z = np.load(p, allow_pickle=True)
    assert (z['NoduleID'].astype(str) == ids).all()
    nombres = [str(x) for x in z['nombres']] if 'nombres' in z.files else [nm]
    for i, n in enumerate(nombres):
        SL[n] = (np.atleast_2d(z['oof'])[i], np.atleast_2d(z['lndb'])[i])
dl = FIL['diam_etapa1'].values.astype(float)
ok = np.isfinite(dl)
pid = FIL['PatientID'].values.astype(str)
for n, (o, l) in SL.items():
    assert o.shape == (len(yd),) and l.shape == (N,) and np.isfinite(l).all(), n
print(f'modelos: {len(SL)} + diámetro · no evaluados (sin predicciones): {no_eval} · nódulos {N}, con diámetro {int(ok.sum())}', flush=True)
if SECO:
    sys.exit('SECO_OK: sin etiquetas de LNDb ni marca')
if os.path.exists(MARCA):
    sys.exit(f'ABORTO: LNDb ya evaluado ({open(MARCA).read().strip()})')
open(MARCA, 'w').write(f"etiquetas de LNDb leídas {time.strftime('%Y-%m-%dT%H:%M:%S')} · fusión definitiva {EL['fusion']} · {EL.get('perikan_dir')}\n")
A = pd.read_csv(os.path.join(LN, 'allNods.csv'))
A['NoduleID'] = A['LNDbID'].astype(int).astype(str) + '_' + A['FindingID'].astype(int).astype(str)
Cr = pd.read_csv(os.path.join(LN, 'chars_trainNodules.csv'))
Cr['NoduleID'] = Cr['LNDbID'].astype(int).astype(str) + '_' + Cr['FindingID'].astype(int).astype(str)
A = A.set_index('NoduleID').loc[ids]
G = Cr.groupby('NoduleID')['malignancy'].apply(list)

def mayoria(rs):
    c = np.array([sum((r <= 2 for r in rs)), sum((r == 3 for r in rs)), sum((r >= 4 for r in rs))])
    if (c == c.max()).sum() > 1 or c.argmax() == 1:
        return -1
    return 0 if c.argmax() == 0 else 1
y_may = np.array([mayoria(G[n]) if n in G.index else -2 for n in ids])
m_ = A['Malignancy'].values
y_med = np.where(m_ > 3, 1, np.where(m_ < 3, 0, -1))
y_pri = np.where(y_may == -2, y_med, y_may)
nlec = np.array([len(G[n]) if n in G.index else len(str(A.at[n, 'RadID']).split(',')) for n in ids])
print(f'etiqueta principal: maligno {int((y_pri == 1).sum())}, benigno {int((y_pri == 0).sum())}, excluido {int((y_pri < 0).sum())} (sin calificaciones por lector -> media: {int((y_may == -2).sum())}); >= 2 lectores con etiqueta {int(((nlec >= 2) & (y_pri >= 0)).sum())}', flush=True)
up, inv = np.unique(pid, return_inverse=True)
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
CL['Diámetro de la Etapa 1'] = (np.where(ok, dl, np.nanmedian(dl)), umbral(K.dd))
filas, difs = ([], [])
SUBS = [('principal, con diámetro', y_pri, ok), ('principal, todos', y_pri, np.ones(N, bool)), ('>= 2 lectores, con diámetro', y_pri, ok & (nlec >= 2)), ('etiqueta por media, con diámetro', y_med, ok)]
for sub, yv, base in SUBS:
    m = base & (yv >= 0)
    y = yv[m]
    BL = {}
    for n, (s, t) in CL.items():
        if n.startswith('Diámetro') and 'todos' in sub:
            continue
        e = met(y, s[m], t)
        Bm = rapido_w(y, (s[m] >= t).astype(int), WB[:, m])
        ba = auc_boot(y, s[m], WB[:, m])
        BL[n] = (Bm, e, ba)
        f = dict(subconjunto=sub, metodo=n, n=int(m.sum()), malignos=int(y.sum()), umbral=t, auc=roc_auc_score(y, s[m]), auc_lo=pct(ba)[0], auc_hi=pct(ba)[1], **e)
        for c in CLAVES:
            f[f'{c}_lo'], f[f'{c}_hi'] = pct(Bm[c])
        filas.append(f)
    A_, ea, aa = BL[NFU]
    for n in BL:
        if n == NFU:
            continue
        B_, eb, ab = BL[n]
        r = dict(subconjunto=sub, frente_a=n)
        for c in CLAVES:
            r[f'd_{c}'] = ea[c] - eb[c]
            r[f'd_{c}_lo'], r[f'd_{c}_hi'] = pct(A_[c] - B_[c])
            r[f'p_{c}'] = pval(A_[c] - B_[c])
        r['d_auc'] = roc_auc_score(y, CL[NFU][0][m]) - roc_auc_score(y, CL[n][0][m])
        r['d_auc_lo'], r['d_auc_hi'] = pct(aa - ab)
        r['p_auc'] = pval(aa - ab)
        difs.append(r)
T = pd.DataFrame(filas)
T.to_csv(os.path.join(OUTF, 'lndb_metricas.csv'), index=False)
D = pd.DataFrame(difs)
D.to_csv(os.path.join(OUTF, 'lndb_diferencias.csv'), index=False)
mc = ok & (y_pri >= 0)
bd = bandas(K.dd)
bl = bandas(dl[mc])
yl = y_pri[mc]
pl = pid[mc]
ML = {'Solo tamaño (RL, log diámetro)': solo_tamano(K.dd, dl[mc]), **{n: (o, l[mc]) for n, (o, l) in SL.items()}}
fc, CLL = ([], {})
for n, (o, t) in ML.items():
    f, CLL[n] = resumen(n, conjuntos(o, yd, bd, t, bl), yl, bl, 'LNDb')
    fc += f
FC = pd.DataFrame(fc)
FC.to_csv(os.path.join(OUTF, 'conforme_lndb.csv'), index=False)
dc = []
for n in ML:
    if n.startswith('Solo'):
        continue
    for nb, mm in [('<6 mm', bl == 0), ('6-8 mm', bl == 1), ('8-15 mm', bl == 2), ('>=15 mm', bl == 3), ('todas', bl >= 0)]:
        d, lo, hi, p = dif_boot(CLL[n], CLL['Solo tamaño (RL, log diámetro)'], mm, pl)
        dc.append(dict(cohorte='LNDb', modelo=n, banda=nb, d_correctas=d, lo=lo, hi=hi, p=p))
DC = pd.DataFrame(dc)
DC.to_csv(os.path.join(OUTF, 'conforme_lndb_diferencias.csv'), index=False)

def pares(y, d, b, tol=0.5):
    mal = [i for i in np.where((y == 1) & (b >= 0))[0]]
    ben = list(np.where((y == 0) & (b >= 0))[0])
    P = []
    for i in sorted(mal, key=lambda i: d[i]):
        cand = [j for j in ben if b[j] == b[i]]
        if not cand:
            continue
        j = min(cand, key=lambda j: abs(d[j] - d[i]))
        if abs(d[j] - d[i]) <= tol:
            P.append((i, j))
            ben.remove(j)
    return np.array(P, int).reshape(-1, 2)

def p_signos(D):
    a = np.abs(D[D != 0]).astype(int)
    obs = int(D.sum())
    off = int(a.sum())
    dist = np.zeros(2 * off + 1)
    dist[off] = 1.0
    for v in a:
        nd = np.zeros_like(dist)
        nd[v:] += 0.5 * dist[:len(dist) - v]
        nd[:len(dist) - v] += 0.5 * dist[v:]
        dist = nd
    return float(dist[off + obs:].sum()) if off else 1.0
Pp = pares(yl, dl[mc], bl)
fb = []
for n, (o, t) in ML.items():
    C = conjuntos(o, yd, bd, t, bl)
    tam = C.sum(1)
    corr = ((tam == 1) & C[np.arange(len(yl)), yl]).astype(int)
    inc = ((tam == 1) & ~C[np.arange(len(yl)), yl]).astype(int)
    Dd = corr[Pp[:, 0]] + corr[Pp[:, 1]] - inc[Pp[:, 0]] - inc[Pp[:, 1]]
    fb.append(dict(cohorte='LNDb', modelo=n, pares=len(Pp), tasa_correctas=float(corr[Pp].mean()) if len(Pp) else np.nan, tasa_incorrectas=float(inc[Pp].mean()) if len(Pp) else np.nan, S=int(Dd.sum()), pares_discordantes=int((Dd != 0).sum()), p_exacto=p_signos(Dd)))
FB = pd.DataFrame(fb)
FB.to_csv(os.path.join(OUTF, 'certificado_lndb.csv'), index=False)
pd.set_option('display.width', 300)
pd.set_option('display.max_colwidth', 60)
for sub in [s[0] for s in SUBS]:
    print(f'== {sub}')
    print(T[T.subconjunto == sub][['metodo', 'n', 'malignos', 'auc', 'auc_lo', 'auc_hi', 'acc', 'sens', 'spec', 'mcc']].sort_values('auc', ascending=False).round(3).to_string(index=False))
fmt = lambda r, p: f"{r[p]:+.3f} [{r[p + '_lo']:+.3f},{r[p + '_hi']:+.3f}]"
print(pd.DataFrame([dict(sub=r.subconjunto[:22], frente_a=r.frente_a[:50], auc=fmt(r, 'd_auc'), acc=fmt(r, 'd_acc'), mcc=fmt(r, 'd_mcc')) for _, r in D.iterrows()]).to_string(index=False))
print(DC[DC.banda == 'todas'].round(3).to_string(index=False))
print(FB.round(4).to_string(index=False))
open(MARCA, 'a').write(f"fin {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
print('LNDB_DEFINITIVO_LISTO', flush=True)
