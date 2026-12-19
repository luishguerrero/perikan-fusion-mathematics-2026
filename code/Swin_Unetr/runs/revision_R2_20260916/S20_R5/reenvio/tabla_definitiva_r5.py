import json, os, sys, time
import numpy as np, pandas as pd
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
BASEM = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5', 'metricas_umbral_20260929')
src = open(os.path.join(BASEM, 'metricas_umbral_r5.py'), encoding='utf-8').read()
exec(compile(src.split('I7, I42 = np.array(K.I7), np.array(K.I42)')[0], 'metricas_umbral_defs', 'exec'))
A0 = sys.argv[1:]
SECO = '--seco' in A0
FD = os.path.join(K.S20, 'reenvio', A0[A0.index('--dir') + 1] if '--dir' in A0 else 'fusion_definitiva')
OUTF = os.path.join(FD, 'final')
os.makedirs(OUTF, exist_ok=True)
MARCA = os.path.join(OUTF, 'TEST_EVALUADO')
EL = json.load(open(os.path.join(FD, 'eleccion.json')))
FO = pd.read_csv(os.path.join(FD, 'fusion_oof.csv'))
PAPEL = dict(zip(FO.fusion, FO.papel))
FINAL = f"PeriKAN-Fusion (definitiva): {EL['fusion']}"

def una(dirrel, fase, s=0):
    d = os.path.join(K.S20, dirrel)
    o = np.full(len(yd), np.nan)
    t = []
    for k in range(5):
        z = np.load(os.path.join(d, f'{fase}_s{s}_f{k}.npz'))
        assert (z['idx_k'] == folds[k][1]).all()
        o[z['idx_k']] = z['pred_k']
        t.append(z['pred_te'])
    assert np.isfinite(o).all()
    return dict(oof=o[None], test=np.mean(t, 0)[None], seeds=[s])
ZF = np.load(os.path.join(FD, 'pred_test.npz'))
NF = list(ZF['nombres'])
fus = lambda z, n: dict(oof=z['oof'][list(z['nombres']).index(n)][None], test=z['test'][list(z['nombres']).index(n)][None], seeds=[0])
NUEVAS = [('C2 multiescala 1x+2x (s0)', 'variante', 'ft_zoom/C2', 'fin'), ('C2 + atributos, lambda 0.5 (s0)', 'variante', 'ft_attrjoint/C2/lam0.5', 'fin'), ('Swin UNETR + GAP + KAN, fine-tuning (s0)', 'sota', 'ft_gap/C2', 'es'), ('FMCIB, fine-tuning completo (s0)', 'fundacional', 'fm_ft/fmcib', 'es'), ('CT-FM, fine-tuning completo (s0)', 'fundacional', 'fm_ft/ctfm', 'es'), ('CLIP_nodule, Zhuang 2025 (s0)', 'sota', 'clip_nodule', 'es')]
M2 = [(FINAL, 'propuesto', lambda: fus(ZF, EL['fusion']))]
M2 += [(f'{PAPEL[n]}: {n}', 'fusion definitiva, control', lambda n=n: fus(ZF, n)) for n in NF if n != EL['fusion']]
F1 = os.path.join(K.S20, 'reenvio', 'fusion', 'pred_test.npz')
if os.path.exists(F1):
    Z1 = np.load(F1)
    M2 += [('Fusión del 1-oct (rejilla sin corregir, sin aumentaciones nuevas)', 'fusion 1-oct', lambda: fus(Z1, 'KAN[PeriKAN+CT-FM+Radiomica]'))]
M2 += [(n, g, lambda d=d, f=f: una(d, f)) for n, g, d, f in NUEVAS if os.path.exists(os.path.join(K.S20, d, f'{f}_s0_f4.npz'))]
M2 += M
assert FINAL in [m[0] for m in M2] and len({m[0] for m in M2}) == len(M2), 'nombres repetidos o falta la fusión definitiva'
assert np.allclose(ZF['y_dev'], yd)
if SECO:
    for nombre, grupo, carga in M2:
        D = carga()
        assert D['oof'].shape[1:] == (len(yd),) and D['test'].shape[1:] == (len(yt),) and np.isfinite(D['test']).all(), nombre
        print(f"  seco: {nombre[:80]} S={len(D['seeds'])}", flush=True)
    sys.exit(f'SECO_OK: {len(M2)} filas, sin métricas de test ni marca')
if os.path.exists(MARCA):
    sys.exit(f'ABORTO: el test ya se evaluó ({open(MARCA).read().strip()})')
open(MARCA, 'w').write(f"test evaluado {time.strftime('%Y-%m-%dT%H:%M:%S')} · final = {FINAL} · elección {json.dumps(EL, ensure_ascii=False)}\n")
I7, I42 = (np.array(K.I7), np.array(K.I42))
filas, ENS = ([], {})
for nombre, grupo, carga in M2:
    D = carga()
    S = len(D['seeds'])
    thr = float(np.mean([umbral(D['oof'][i]) for i in range(S)]))
    o = D['oof'].mean(0)
    t = D['test'].mean(0).astype(float)
    e = met(yt, t, thr)
    ENS[nombre] = (t, thr)
    b7 = [roc_auc_score(yt[i], t[i]) for i in I7]
    B = rapido(yt, (t >= thr).astype(int), I7)
    b478 = [K.auc_pares(t, w) for w in K.WC]
    po = (o >= umbral(o)).astype(int)
    filas.append(dict(grupo=grupo, metodo=nombre, semillas=S, umbral=thr, auc=roc_auc_score(yt, t), auc_lo=pct(b7)[0], auc_hi=pct(b7)[1], **{c: e[c] for c in ['acc', 'sens', 'spec', 'ppv', 'npv', 'f1_macro', 'mcc', 'bacc', 'tp', 'fp', 'fn', 'tn']}, mcc_lo=pct(B['mcc'])[0], mcc_hi=pct(B['mcc'])[1], f1_lo=pct(B['f1_macro'])[0], f1_hi=pct(B['f1_macro'])[1], auc478=K.auc_pares(t), auc478_lo=pct(b478)[0], auc478_hi=pct(b478)[1], mcc_oof=matthews_corrcoef(yd, po), auc_oof=roc_auc_score(yd, o), auc144_oof=roc_auc_score(yd[K.IO], o[K.IO])))
    print(f"{nombre[:75]:75s} S={S} AUC {filas[-1]['auc']:.3f} MCC {e['mcc']:.3f} F1 {e['f1_macro']:.3f} 478p {filas[-1]['auc478']:.3f}", flush=True)
T = pd.DataFrame(filas)
T.to_csv(os.path.join(OUTF, 'tabla_definitiva.csv'), index=False)
tF, thF = ENS[FINAL]
BF = rapido(yt, (tF >= thF).astype(int), I42)
eF = met(yt, tF, thF)
aF = np.array([roc_auc_score(yt[i], tF[i]) for i in I42])
pF = np.array([K.auc_pares(tF, w) for w in K.WC])
difs = []
for nombre, _, _ in M2:
    if nombre == FINAL:
        continue
    t, th = ENS[nombre]
    Bm = rapido(yt, (t >= th).astype(int), I42)
    em = met(yt, t, th)
    r = dict(final=FINAL, metodo=nombre)
    for c in ['mcc', 'f1_macro', 'acc', 'sens', 'spec']:
        d = BF[c] - Bm[c]
        r.update({f'd_{c}': eF[c] - em[c], f'd_{c}_lo': pct(d)[0], f'd_{c}_hi': pct(d)[1], f'p_{c}': pval(d)})
    d = aF - np.array([roc_auc_score(yt[i], t[i]) for i in I42])
    r.update(d_auc=roc_auc_score(yt, tF) - roc_auc_score(yt, t), d_auc_lo=pct(d)[0], d_auc_hi=pct(d)[1], p_auc=pval(d))
    d = pF - np.array([K.auc_pares(t, w) for w in K.WC])
    r.update(d_auc478=K.auc_pares(tF) - K.auc_pares(t), d_auc478_lo=pct(d)[0], d_auc478_hi=pct(d)[1], p_auc478=pval(d))
    difs.append(r)
DF = pd.DataFrame(difs)
DF.to_csv(os.path.join(OUTF, 'diferencias_definitiva.csv'), index=False)
pd.set_option('display.width', 300)
pd.set_option('display.max_colwidth', 60)
print(T[['metodo', 'semillas', 'auc', 'acc', 'sens', 'spec', 'f1_macro', 'mcc', 'mcc_lo', 'mcc_hi', 'auc478', 'mcc_oof']].round(3).to_string(index=False))
print(DF[['metodo', 'd_mcc', 'd_mcc_lo', 'd_mcc_hi', 'd_f1_macro', 'd_f1_macro_lo', 'd_f1_macro_hi', 'd_auc', 'd_auc_lo', 'd_auc_hi', 'd_auc478', 'd_auc478_lo', 'd_auc478_hi']].round(3).to_string(index=False))
open(MARCA, 'a').write(f"fin {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
print('TABLA_DEFINITIVA_LISTA', flush=True)
