import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comun_r5 as K
OUT = os.path.join(K.S20, 'seleccion')
os.makedirs(OUT, exist_ok=True)
CANDS = ['C0', 'C1', 'C2', 'C3', 'C4']
M = {c: K.candidato(c, 'fin') for c in CANDS}
filas = []
for c in CANDS:
    o = M[c]['oof'].mean(0)
    b = [K.A(K.yd[q], o[q]) for q in K.BO]
    lo, hi = K.pct(b)
    mcc = [K.matthews_corrcoef(K.yd, (x >= 0.5).astype(int)) for x in M[c]['oof']]
    f = dict(candidato=c, auc_144=K.A(K.yd[K.IO], o[K.IO]), lo=lo, hi=hi, oof_mcc=float(np.mean(mcc)), oof_mcc_sd=float(np.std(mcc, ddof=1)), auc_oof_todas=K.A(K.yd, o))
    if c != 'C0':
        r = M['C0']['oof'].mean(0)
        d = np.array([K.A(K.yd[q], o[q]) - K.A(K.yd[q], r[q]) for q in K.BO])
        lo, hi = K.pct(d)
        f.update(d_vs_C0=f['auc_144'] - K.A(K.yd[K.IO], r[K.IO]), d_lo=lo, d_hi=hi)
    try:
        e = K.candidato(c, 'es')['oof'].mean(0)
        f['auc_144_parada'] = K.A(K.yd[K.IO], e[K.IO])
    except FileNotFoundError:
        pass
    filas.append(f)
t = pd.DataFrame(filas)
top = t['auc_144'].max()
empate = t[t['auc_144'] >= top - 0.01]
ganador = empate.sort_values('oof_mcc', ascending=False).iloc[0]['candidato']
t['en_empate'] = t['candidato'].isin(empate['candidato'])
t['ganador'] = t['candidato'] == ganador
t.to_csv(os.path.join(OUT, 'seleccion.csv'), index=False)
json.dump(dict(ganador=ganador, auc_max=float(top), candidatos_en_empate=list(empate['candidato']), semillas=list(K.SEMILLAS)), open(os.path.join(OUT, 'seleccion.json'), 'w'), indent=1)
pd.set_option('display.width', 250)
print(t.round(4).to_string(index=False))
print(f'\nGANADOR: {ganador}')
print('SELECCION_LISTA')
