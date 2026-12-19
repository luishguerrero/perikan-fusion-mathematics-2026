import glob, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
R2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.dirname(R2)

def sota(m):
    P = []
    for s in ('s0', 's5'):
        P += list(np.load(f'{RUNS}/sota/perseed_{m}_{s}.npz')['test_probs'])
    return P

def pp(f):
    return list(np.load(f)['test_probs'])
M = {'Perinodular + KAN (proposed)': [np.load(f)['test_p'] for f in sorted(glob.glob(f'{R2}/S16/npz/MS__opt_anillo_geo__KAN__s*.npz'))]}
for n, m in [('MT-Net, classification branch', 'SOTA_MTNet_Classnet'), ('NoduleX, CNN + radiomics + RF', 'SOTA_NoduleX_CNN47_RF'), ('NoduleX, original settings', 'SOTA_NoduleX_CNN47_RF_fiel'), ('NoduleX, CNN alone', 'SOTA_NoduleX_CNN47'), ('Mehta, image + biomarkers + volumetrics', 'SOTA_Mehta_CNN3D_bio_vol_RF'), ('Mehta, image + biomarkers', 'SOTA_Mehta_CNN3D_bio_RF'), ('Mehta, image + volumetrics', 'SOTA_Mehta_CNN3D_vol_RF'), ('Mehta, biomarkers, RF', 'SOTA_Mehta_biomarcadores_RF'), ('Mehta, 3D CNN', 'SOTA_Mehta_CNN3D'), ('Mehta, biomarkers, LR', 'SOTA_Mehta_biomarcadores_LR'), ('Mehta, 3D CNN + RF', 'SOTA_Mehta_CNN3D_RF')]:
    M[n] = sota(m)
SP = f'{RUNS}/semillas_principal'
PR = f'{R2}/prod/semillas_principal'
M['Radiomic features + RF'] = pp(f'{SP}/perseed_A_radiomics_RF.npz')
M['3D CNN (ResNet-18)'] = pp(f'{SP}/perseed_B_cnn3d_resnet18_s0.npz') + pp(f'{SP}/perseed_B_cnn3d_resnet18_s5.npz')
M['LR, physical volume'] = pp(f'{SP}/perseed_T0-a2_LR_volumen_fisico.npz')
M['Multi-Head Attention + KAN'] = [np.load(f)['test_p'] for f in sorted(glob.glob(f'{R2}/S7/npz/COMB_R_RO__MHA-4h__KAN__*__s*.npz'))]
for n, f in [('LR, relative size', 'T0-a_LR_solo_tamano'), ('LR, f_geo', 'T0-b_LR_geo4'), ('RF, f_geo', 'T0-c_RF_geo4'), ('Linear probe', 'C_linear_probe_GAP772')]:
    M[n] = pp(f'{PR}/perseed_{f}.npz')
z = np.load(glob.glob(f'{R2}/S16/npz/MS__opt_anillo_geo__KAN__s*.npz')[0])
y = z['y_te'].astype(int)
a = z['is_group_a'].astype(bool)
rng = np.random.default_rng(42)
I = [rng.integers(0, len(y), len(y)) for _ in range(5000)]
I = [i for i in I if 0 < y[i].sum() < len(i)]
ia = np.nonzero(a)[0]
IA = [ia[rng.integers(0, len(ia), len(ia))] for _ in range(5000)]
IA = [i for i in IA if 0 < y[i].sum() < len(i)]
E0 = np.mean(M['Perinodular + KAN (proposed)'], 0)
filas = []
for n, P in M.items():
    E = np.mean(P, 0)
    d = np.array([A(y[i], E0[i]) - A(y[i], E[i]) for i in I]) if n != 'Perinodular + KAN (proposed)' else None
    dA = np.array([A(y[i], E0[i]) - A(y[i], E[i]) for i in IA]) if d is not None else None
    filas.append(dict(metodo=n, semillas=len(P), auc_test_media=np.mean([A(y, p) for p in P]), auc_test_sd=np.std([A(y, p) for p in P], ddof=1) if len(P) > 1 else 0, auc_test_ens=A(y, E), auc_A_ens=A(y[a], E[a]), dif_ens=None if d is None else A(y, E0) - A(y, E), ic_lo=None if d is None else np.percentile(d, 2.5), ic_hi=None if d is None else np.percentile(d, 97.5), p=None if d is None else 2 * min((d <= 0).mean(), (d >= 0).mean()), dif_A=None if d is None else A(y[a], E0[a]) - A(y[a], E[a]), icA_lo=None if d is None else np.percentile(dA, 2.5), icA_hi=None if d is None else np.percentile(dA, 97.5)))
df = pd.DataFrame(filas).sort_values('auc_test_ens', ascending=False).round(4)
df.to_csv(f'{R2}/S16/sota_test_ensemble.csv', index=False)
print(df.to_string())
