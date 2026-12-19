import json, os, sys, time
import numpy as np, pandas as pd
from scipy import ndimage as ndi
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
S20 = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5')
src = open(os.path.join(S20, 'metricas_umbral_20260929', 'metricas_umbral_r5.py'), encoding='utf-8').read()
exec(compile(src.split('# ───────────────────────────── métodos (orden de presentación)')[0], 'metricas_umbral_defs', 'exec'))
src = open(os.path.join(S20, 'metricas_umbral_20260929', 'conforme_eval_r5.py'), encoding='utf-8').read()
exec(compile(src.split('# ── LIDC-IDRI, test')[0], 'conforme_defs', 'exec'))
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline
OUTF = os.path.join(K.S20, 'reenvio', 'final')
F_D1 = os.path.join(OUTF, 'diam_etapa1_lidc.npz')
EST = np.ones((3, 3, 3), bool)
diam = lambda n, esp: 2.0 * (3.0 * n * float(np.prod(esp)) / (4.0 * np.pi)) ** (1.0 / 3.0)

def comp5(PM, CEN, ESP):
    out = np.full(len(CEN), np.nan)
    for i in range(len(CEN)):
        m = np.asarray(PM[i]).astype(bool)
        c = np.array(json.loads(CEN[i]))
        esp = np.array(json.loads(ESP[i]), float)
        if not m.any():
            continue
        lab, _ = ndi.label(m, EST)
        l0 = lab[tuple(c)]
        d0 = 0.0
        if l0 == 0:
            dt, ind = ndi.distance_transform_edt(lab == 0, sampling=esp, return_indices=True)
            d0 = float(dt[tuple(c)])
            l0 = lab[tuple(ind[:, c[0], c[1], c[2]])]
        if d0 <= 5.0:
            out[i] = diam((lab == l0).sum(), esp)
    return out
if not os.path.exists(F_D1):
    PAR = os.path.join(K.S20, 'parches')
    d1d = comp5(np.load(os.path.join(PAR, 'dev_pm.npy'), mmap_mode='r'), np.concatenate([K._tr['centroid_in_patch'].values, K._va['centroid_in_patch'].values]), np.concatenate([K._tr['voxel_spacing_mm'].values, K._va['voxel_spacing_mm'].values]))
    d1t = comp5(np.load(os.path.join(PAR, 'test_pm.npy'), mmap_mode='r'), K._tt['centroid_in_patch'].values, K._tt['voxel_spacing_mm'].values)
    np.savez(F_D1, dev=d1d, test=d1t)
Z1 = np.load(F_D1)
d1d, d1t = (Z1['dev'], Z1['test'])
ok_ = np.isfinite(d1d)
print(f'diámetro Etapa 1 en LIDC: dev sin diámetro {int((~ok_).sum())}, test sin diámetro {int(np.isnan(d1t).sum())}; r con el anotado (dev) {np.corrcoef(d1d[ok_], K.dd[ok_])[0, 1]:.3f}', flush=True)
if '--solo-prep' in sys.argv:
    sys.exit(0)
FD = os.path.join(K.S20, 'reenvio', sys.argv[sys.argv.index('--dir') + 1] if '--dir' in sys.argv else 'fusion_definitiva')
OUTF = os.path.join(FD, 'final')
MARCA = os.path.join(OUTF, 'NOVEDAD_EVALUADA')
if '--prueba' not in sys.argv and (not all((os.path.exists(os.path.join(OUTF, m)) for m in ('TEST_EVALUADO', 'LUNA25_EVALUADO')))):
    sys.exit('ABORTO: primero tabla_definitiva_r5.py y luna25_definitivo_r5.py')
EL = json.load(open(os.path.join(FD, 'eleccion.json')))
ZF = np.load(os.path.join(FD, 'pred_test.npz'))
NF = list(ZF['nombres'])
ZL = np.load(os.path.join(FD, 'pred_luna25.npz'))
assert str(ZL['fusion']) == EL['fusion'] and list(ZL['nombres']) == NF
L25 = os.path.join(K.S20, 'luna25')
FIL = pd.read_csv(os.path.join(L25, 'prep', 'filas.csv'))
ids = FIL['NoduleID'].values.astype(str)
zo = np.load(os.path.join(L25, 'pred', 'predicciones.npz'))
LU = os.path.join(K.S20, 'reenvio', 'luna25')
zfu = np.load(os.path.join(K.S20, 'reenvio', 'luna25', 'fuentes_pred.npz'))
assert (zo['NoduleID'] == ids).all() and (ZL['NoduleID'] == ids).all()
f2 = lambda n: (ZF['oof'][NF.index(n)], ZF['test'][NF.index(n)])
NFU = 'PeriKAN-Fusion (definitiva)'
PK = 'PeriKAN definitiva (5 semillas)'
SOLO = 'Solo tamaño (RL, log diámetro)'

def solo_tamano_nan(d_dev, d_new):
    d_dev = np.asarray(d_dev, float)
    ok = np.isfinite(d_dev)
    X = np.log(np.where(ok, d_dev, 1.0))[:, None]
    o = np.full(len(yd), 0.5)
    for trn, vl in folds:
        t_ = trn[ok[trn]]
        v_ = vl[ok[vl]]
        o[v_] = LogisticRegression().fit(X[t_], yd[t_]).predict_proba(X[v_])[:, 1]
    dn = np.asarray(d_new, float)
    pn = np.full(len(dn), 0.5)
    m = np.isfinite(dn)
    pn[m] = LogisticRegression().fit(X[ok], yd[ok]).predict_proba(np.log(dn[m])[:, None])[:, 1]
    return (o, pn)
dl = FIL['diam_etapa1'].values.astype(float)
pid_l = FIL['PatientID'].values.astype(str)
pid_t = K.te['pids'].astype(str)
o_mt, _ = fin('ref/MTNet_guarda', (0,))
zn = np.load(os.path.join(LU, 'pred_nodulex_s0.npz'), allow_pickle=True)
zk = np.load(os.path.join(LU, 'pred_clip_s0.npz'), allow_pickle=True)
assert (zn['NoduleID'].astype(str) == ids).all() and (zk['NoduleID'].astype(str) == ids).all()
fl = lambda n: (ZL['oof'][NF.index(n)], ZL['luna'][NF.index(n)])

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
MOD_L = {SOLO: solo_tamano_nan(d1d, dl), NFU: (ZL['oof_s0'], ZL['luna25']), PK: fl('PeriKAN'), 'MT-Net, nuestro protocolo': (o_mt, zo['PMT'][0].mean(0)), 'NoduleX, solo CNN': (zn['oof'][0], zn['luna25'][0]), 'CLIP_nodule, Zhuang 2025': (zk['oof'][0], zk['luna25'][0])}
MOD_T = {NFU: f2(EL['fusion']), PK: f2('PeriKAN'), 'MT-Net, nuestro protocolo': fin('ref/MTNet', K.SEMILLAS), 'NoduleX, solo CNN': rmed('SOTA_NoduleX_CNN47'), 'CLIP_nodule, Zhuang 2025': es0('clip_nodule')}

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

def pesos(d_src, d_obj):
    s = np.isfinite(d_src)
    t = np.isfinite(d_obj)
    X = np.log(np.concatenate([d_src[s], d_obj[t]]))[:, None]
    z = np.r_[np.zeros(s.sum()), np.ones(t.sum())]
    m = make_pipeline(SplineTransformer(n_knots=5, degree=3), LogisticRegression(C=1.0, max_iter=5000)).fit(X, z)

    def w(d):
        out = np.ones(len(d))
        k = np.isfinite(d)
        p = m.predict_proba(np.log(d[k])[:, None])[:, 1]
        out[k] = np.minimum(p / (1 - p) * s.sum() / t.sum(), 20.0)
        return out
    return (w(d_src), w(d_obj))

def conjuntos_w(p_cal, y_cal, b_cal, w_cal, p_new, b_new, w_new):
    sc_cal = np.column_stack([p_cal, 1 - p_cal])
    sc_new = np.column_stack([p_new, 1 - p_new])
    C = np.zeros((len(p_new), 2), bool)
    for b in range(NB):
        for c in (0, 1):
            I = (b_cal == b) & (y_cal == c)
            o = np.argsort(sc_cal[I, c], kind='mergesort')
            v = sc_cal[I, c][o]
            cw = np.cumsum(w_cal[I][o])
            J = np.where(b_new == b)[0]
            if len(J) == 0:
                continue
            if len(v) == 0:
                C[J, c] = True
                continue
            k = np.searchsorted(cw, (1 - ALFA) * (cw[-1] + w_new[J]) - 1e-09, side='left')
            q = np.where(k < len(v), v[np.minimum(k, len(v) - 1)], np.inf)
            C[J, c] = sc_new[J, c] <= q
    return C
_o, _t = MOD_T[PK]
_b = bandas(K.dd)
_bt = bandas(K.dt)
assert (conjuntos_w(_o, yd, _b, np.ones(len(yd)), _t, _bt, np.ones(len(_t))) == conjuntos(_o, yd, _b, _t, _bt)).all(), 'conjuntos_w ≠ conjuntos con pesos 1'
if '--prueba' in sys.argv:
    for nom, dn in (('LUNA25', dl), ('LIDC-IDRI test', d1t)):
        wc, wn = pesos(d1d, dn)
        print(f'prueba A {nom}: pesos de calibración mediana {np.median(wc):.2f} p5 {np.percentile(wc, 5):.2f} p95 {np.percentile(wc, 95):.2f} truncados {int((wc >= 20).sum())}', flush=True)
    assert abs(p_signos(np.array([1, 1, -1, 0, 2])) - 0.25) < 1e-12 and p_signos(np.array([0, 0])) == 1.0
    print('conjuntos_w reproduce conjuntos con pesos 1: sí · PRUEBA_OK', flush=True)
    sys.exit(0)
if os.path.exists(MARCA):
    sys.exit(f'ABORTO: A/B/C ya evaluados ({open(MARCA).read().strip()})')
open(MARCA, 'w').write(f"etiquetas de test y LUNA25 leídas {time.strftime('%Y-%m-%dT%H:%M:%S')} · fusión definitiva {EL['fusion']} · {EL['perikan_dir']}\n")
lab = pd.read_csv(os.path.join(SW, 'datos_externos', 'LUNA25', 'LUNA25_Public_Training_Development_Data.csv')).groupby('NoduleID')['label'].first()
yl = lab.loc[ids].values.astype(int)
bd1, bt1, bl1 = (bandas(d1d), bandas(d1t), bandas(dl))
filasA, SETS_L = ([], {})
MOD_T1 = {SOLO: solo_tamano_nan(d1d, d1t), **MOD_T}
for cohorte, MODS, y_new, b_new, d_new in (('LUNA25', MOD_L, yl, bl1, dl), ('LIDC-IDRI test', MOD_T1, yt, bt1, d1t)):
    w_cal, w_new = pesos(d1d, d_new)
    for n, (o, t) in MODS.items():
        for tipo, C in (('sin ponderar', conjuntos(o, yd, bd1, t, b_new)), ('ponderada', conjuntos_w(o, yd, bd1, w_cal, t, b_new, w_new))):
            f, _ = resumen(n, C, y_new, b_new, cohorte)
            [x.update(tipo=tipo, diametro='Etapa 1') for x in f]
            filasA += f
            if cohorte == 'LUNA25' and tipo == 'ponderada':
                SETS_L[n] = C
    print(f'A {cohorte}: pesos de calibración mediana {np.median(w_cal):.2f} (p5 {np.percentile(w_cal, 5):.2f}, p95 {np.percentile(w_cal, 95):.2f}); truncados en 20: {int((w_cal >= 20).sum())}', flush=True)
A_ = pd.DataFrame(filasA)
A_.to_csv(os.path.join(OUTF, 'novedad_A_cobertura.csv'), index=False)
res = []
for (coh, mod), g in A_[A_.banda != 'todas'].groupby(['cohorte', 'modelo']):
    u = g[g.tipo == 'sin ponderar'].set_index('banda')
    p_ = g[g.tipo == 'ponderada'].set_index('banda')
    mejor = total = 0
    for bnd in u.index:
        for c in ('cobertura_malignos', 'cobertura_benignos'):
            if np.isfinite(u.at[bnd, c]) and np.isfinite(p_.at[bnd, c]):
                total += 1
                mejor += abs(p_.at[bnd, c] - 0.9) < abs(u.at[bnd, c] - 0.9)
    res.append(dict(cohorte=coh, modelo=mod, celdas_mas_cerca_de_090=mejor, celdas=total, err_abs_medio_sin_ponderar=float(np.nanmean(np.abs(u[['cobertura_malignos', 'cobertura_benignos']].values - 0.9))), err_abs_medio_ponderada=float(np.nanmean(np.abs(p_[['cobertura_malignos', 'cobertura_benignos']].values - 0.9)))))
AR = pd.DataFrame(res)
AR.to_csv(os.path.join(OUTF, 'novedad_A_resumen.csv'), index=False)
filasB = []
bt_a, bd_a = (bandas(K.dt), bandas(K.dd))
MOD_Ta = {SOLO: solo_tamano(K.dd, K.dt), **MOD_T}
for cohorte, y_new, d_new, b_new, SETS in (('LIDC-IDRI test', yt, K.dt, bt_a, {n: conjuntos(o, yd, bd_a, t, bt_a) for n, (o, t) in MOD_Ta.items()}), ('LUNA25', yl, dl, bl1, SETS_L)):
    P = pares(y_new, d_new, b_new)
    for n, C in SETS.items():
        tam = C.sum(1)
        pred1 = C[:, 1] & ~C[:, 0]
        pred0 = C[:, 0] & ~C[:, 1]
        corr = ((tam == 1) & C[np.arange(len(y_new)), y_new]).astype(int)
        inc = ((tam == 1) & ~C[np.arange(len(y_new)), y_new]).astype(int)
        for bnd, m in [('todas', np.ones(len(P), bool))] + [(NOMB[k], b_new[P[:, 0]] == k) for k in range(NB)]:
            Pm = P[m]
            if len(Pm) == 0:
                continue
            D = corr[Pm[:, 0]] + corr[Pm[:, 1]] - inc[Pm[:, 0]] - inc[Pm[:, 1]]
            filasB.append(dict(cohorte=cohorte, modelo=n, banda=bnd, pares=len(Pm), correctas=int(corr[Pm].sum()), incorrectas=int(inc[Pm].sum()), tasa_correctas=float(corr[Pm].mean()), tasa_incorrectas=float(inc[Pm].mean()), S=int(D.sum()), pares_discordantes=int((D != 0).sum()), p_exacto=p_signos(D), dif_diametro_mediana_mm=float(np.median(np.abs(d_new[Pm[:, 0]] - d_new[Pm[:, 1]])))))
B_ = pd.DataFrame(filasB)
B_.to_csv(os.path.join(OUTF, 'novedad_B_certificado.csv'), index=False)
xls = [f for f in (__import__('os').environ.get('PERIKAN_DATA', '.') + '/pdf/tcia-diagnosis-data-2012-04-20 (1).xls', __import__('os').environ.get('PERIKAN_DATA', '.') + '/tcia-diagnosis-data-2012-04-20.xls') if os.path.exists(f)][0]
X = pd.read_excel(xls)
dxp = pd.DataFrame({'pid': X.iloc[:, 0].astype(str).str.strip(), 'dx': X.iloc[:, 1], 'metodo': X.iloc[:, 2]})
dxp = dxp[dxp.dx.isin([1, 2, 3])]
dxp['pato'] = (dxp.dx >= 2).astype(int)
dxp = dxp.set_index('pid')
rat_d = np.concatenate([K._tr['malignancy_label'].values, K._va['malignancy_label'].values]).astype(float)
rat_t = K._tt['malignancy_label'].values.astype(float)
o_ra, t_ra = f2('Radiomica')
SC = {NFU: f2(EL['fusion']), PK: MOD_T[PK], 'MT-Net, nuestro protocolo': MOD_T['MT-Net, nuestro protocolo'], 'NoduleX, solo CNN': MOD_T['NoduleX, solo CNN'], 'CLIP_nodule, Zhuang 2025': MOD_T['CLIP_nodule, Zhuang 2025'], 'Radiómica + RF': (o_ra, t_ra), 'CT-FM, sonda aug32': f2('CT-FM'), 'Diámetro anotado': (K.dd, K.dt), 'Calificación del radiólogo (1-5)': (rat_d, rat_t), 'Etiqueta del estudio (radiólogos)': (yd.astype(float), yt.astype(float))}
TH = {k: umbral(v[0]) for k, v in SC.items()}
TH['Calificación del radiólogo (1-5)'] = 3.5
TH['Etiqueta del estudio (radiólogos)'] = 0.5
pd_dev = pd.Series(K.dev['pids'].astype(str))
pd_te = pd.Series(pid_t)

def por_paciente(pids, s):
    g = pd.DataFrame({'pid': pids.values, 's': s}).groupby('pid')['s'].max()
    g = g[g.index.isin(dxp.index)]
    return (g.index.values, g.values)
filasC, SCP = ([], {})
for sub in ('desarrollo (OOF)', 'test', 'juntos'):
    for n, (o, t) in SC.items():
        if sub == 'desarrollo (OOF)':
            p_, s_ = por_paciente(pd_dev, o)
        elif sub == 'test':
            p_, s_ = por_paciente(pd_te, t)
        else:
            a, b = por_paciente(pd_dev, o)
            c, d = por_paciente(pd_te, t)
            p_, s_ = (np.r_[a, c], np.r_[b, d])
        SCP[sub, n] = (p_, s_)
for sub in ('desarrollo (OOF)', 'test', 'juntos'):
    for metodo_dx, filtro in (('todos', lambda m: np.ones(len(m), bool)), ('biopsia o resección', lambda m: np.isin(m, [2, 3]))):
        ref_p = SCP[sub, NFU][0]
        m = filtro(dxp.loc[ref_p, 'metodo'].values)
        pids = ref_p[m]
        y = dxp.loc[pids, 'pato'].values.astype(int)
        if len(set(y)) < 2:
            continue
        rng = np.random.default_rng(11)
        IB = [rng.integers(0, len(y), len(y)) for _ in range(5000)]
        IB = [i for i in IB if 0 < y[i].sum() < len(i)]
        for n in SC:
            p_, s_ = SCP[sub, n]
            s = pd.Series(s_, index=p_).loc[pids].values
            e = met(y, s, TH[n])
            ba = [roc_auc_score(y[i], s[i]) for i in IB]
            filasC.append(dict(subconjunto=sub, diagnostico=metodo_dx, modelo=n, pacientes=len(y), malignos=int(y.sum()), auc=roc_auc_score(y, s), auc_lo=pct(ba)[0], auc_hi=pct(ba)[1], acc=e['acc'], sens=e['sens'], spec=e['spec'], mcc=e['mcc'], umbral=TH[n]))
C_ = pd.DataFrame(filasC)
C_.to_csv(os.path.join(OUTF, 'novedad_C_patologia.csv'), index=False)
dc = []
for sub in ('desarrollo (OOF)', 'juntos'):
    pids = SCP[sub, NFU][0]
    y = dxp.loc[pids, 'pato'].values.astype(int)
    rng = np.random.default_rng(42)
    IB = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(5000)) if 0 < y[i].sum() < len(i)]
    sF = pd.Series(SCP[sub, NFU][1], index=pids).loc[pids].values
    for b_ in ('Calificación del radiólogo (1-5)', 'Diámetro anotado', 'MT-Net, nuestro protocolo', 'NoduleX, solo CNN', 'CLIP_nodule, Zhuang 2025', PK):
        sB = pd.Series(SCP[sub, b_][1], index=SCP[sub, b_][0]).loc[pids].values
        d = np.array([roc_auc_score(y[i], sF[i]) - roc_auc_score(y[i], sB[i]) for i in IB])
        dc.append(dict(subconjunto=sub, a=NFU, b=b_, d_auc=roc_auc_score(y, sF) - roc_auc_score(y, sB), lo=pct(d)[0], hi=pct(d)[1], p=pval(d)))
DCP = pd.DataFrame(dc)
DCP.to_csv(os.path.join(OUTF, 'novedad_C_diferencias.csv'), index=False)
pd.set_option('display.width', 280)
pd.set_option('display.max_colwidth', 42)
print(AR.round(3).to_string(index=False))
c = ['cohorte', 'modelo', 'tipo', 'banda', 'n', 'cobertura_malignos', 'cobertura_benignos', 'decisiones_correctas', 'no_se']
print(A_[A_.cohorte == 'LUNA25'][c].round(3).to_string(index=False))
print(B_[B_.banda == 'todas'].round(4).to_string(index=False))
print(C_[C_.diagnostico == 'todos'][['subconjunto', 'modelo', 'pacientes', 'malignos', 'auc', 'auc_lo', 'auc_hi', 'acc', 'sens', 'spec']].round(3).to_string(index=False))
print(DCP.round(3).to_string(index=False))
open(MARCA, 'a').write(f"fin {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
print('NOVEDAD_LISTA', flush=True)
