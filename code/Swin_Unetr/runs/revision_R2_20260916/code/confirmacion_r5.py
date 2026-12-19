import datetime, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comun_r5 as K
OUT = os.path.join(K.S20, 'confirmacion')
os.makedirs(OUT, exist_ok=True)
MARCA = os.path.join(OUT, 'EJECUTADA')
if os.path.exists(MARCA):
    sys.exit(f'La confirmación ya se ejecutó ({open(MARCA).read().strip()}). No se repite.')
sel = json.load(open(os.path.join(K.S20, 'seleccion', 'seleccion.json')))
W = sel['ganador']
open(MARCA, 'w').write(datetime.datetime.now().isoformat() + f' ganador={W}\n')
G = K.candidato(W, 'fin')['test'].mean(0)
REF = {'MT-Net': 'SOTA_MTNet_Classnet', 'NoduleX (original settings)': 'SOTA_NoduleX_CNN47_RF_fiel', 'Mehta, image + biomarkers': 'SOTA_Mehta_CNN3D_bio_RF', 'LR relative size': 'T0-a_LR_solo_tamano'}
T = {k: K.referencia(v)['test'].mean(0) for k, v in REF.items()}
if W != 'C0':
    T['C0'] = K.candidato('C0', 'fin')['test'].mean(0)
T['Annotated diameter'] = K.dt

def dif(s):
    d = np.array([K.auc_pares(G, w) - K.auc_pares(s, w) for w in K.WC])
    lo, hi = K.pct(d)
    return dict(d=K.auc_pares(G) - K.auc_pares(s), d_lo=lo, d_hi=hi, p=K.pval(d))
b = [K.auc_pares(G, w) for w in K.WC]
lo, hi = K.pct(b)
res = dict(ganador=W, semillas=list(K.SEMILLAS), auc_pares=K.auc_pares(G), lo=lo, hi=hi)
pri = dif(T['MT-Net'])
pri['veredicto'] = 'superior' if pri['d_lo'] > 0 else 'inferior' if pri['d_hi'] < 0 else 'comparable'
res['primaria_vs_MTNet'] = pri
fam = [k for k in ('NoduleX (original settings)', 'Mehta, image + biomarkers', 'C0') if k in T]
sec = {k: dif(T[k]) for k in fam}
p = np.array([sec[k]['p'] for k in fam])
o = np.argsort(p)
adj = np.empty(len(p))
run = 0.0
for r, j in enumerate(o):
    run = max(run, min(1.0, (len(p) - r) * p[j]))
    adj[j] = run
for k, a_ in zip(fam, adj):
    sec[k]['p_holm'] = float(a_)
res['secundarias'] = sec
filas = [dict(metodo=f'{W} (elegido)', auc_pares=res['auc_pares'], lo=lo, hi=hi)]
for k, s in T.items():
    b = [K.auc_pares(s, w) for w in K.WC]
    l2, h2 = K.pct(b)
    filas.append(dict(metodo=k, auc_pares=K.auc_pares(s), lo=l2, hi=h2, **dif(s)))
for c in ['C0', 'C1', 'C2', 'C3', 'C4']:
    if c in (W, 'C0'):
        continue
    s = K.candidato(c, 'fin')['test'].mean(0)
    b = [K.auc_pares(s, w) for w in K.WC]
    l2, h2 = K.pct(b)
    filas.append(dict(metodo=f'{c} (variante, descriptivo)', auc_pares=K.auc_pares(s), lo=l2, hi=h2, **dif(s)))
pd.DataFrame(filas).to_csv(os.path.join(OUT, 'pares.csv'), index=False)
tc = []
for k, s in [(f'{W} (elegido)', G)] + list(T.items()):
    b = [K.A(K.yt[i], s[i]) for i in K.I7]
    l2, h2 = K.pct(b)
    f = dict(metodo=k, auc_test=K.A(K.yt, s), lo=l2, hi=h2)
    if k != f'{W} (elegido)':
        d = np.array([K.A(K.yt[i], G[i]) - K.A(K.yt[i], s[i]) for i in K.I42])
        l3, h3 = K.pct(d)
        f.update(d=K.A(K.yt, G) - K.A(K.yt, s), d_lo=l3, d_hi=h3, p=K.pval(d))
    tc.append(f)
pd.DataFrame(tc).to_csv(os.path.join(OUT, 'test_completo.csv'), index=False)
json.dump(res, open(os.path.join(OUT, 'confirmacion.json'), 'w'), indent=1, default=float)
pd.set_option('display.width', 250)
print(json.dumps(res, indent=1, default=float))
print(pd.DataFrame(filas).round(4).to_string(index=False))
print(pd.DataFrame(tc).round(4).to_string(index=False))
print('CONFIRMACION_LISTA')
