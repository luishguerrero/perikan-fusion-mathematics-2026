import os, sys, time
import numpy as np, pandas as pd, torch
A0 = sys.argv[1:]
DISP = A0[A0.index('--device') + 1] if '--device' in A0 else '0'
sys.argv = [sys.argv[0], '--cand', 'C2', '--fase', 'final', '--device', DISP]
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
src = open(os.path.join(SW, 'runs', 'revision_R2_20260916', 'code', 'ft_r5.py')).read()
exec(compile(src.split('seeds = [int(s) for s in a.seeds.split(",")]')[0], 'ft_r5_defs', 'exec'))
PRE = os.path.join(S20, 'luna25', 'prep')
OUTL = os.path.join(S20, 'reenvio', 'luna25')
os.makedirs(OUTL, exist_ok=True)
e_c2 = lambda k: os.path.join(S20, 'ft', 'C2', f'estado_s0_f{k}.pt')
f_c2 = lambda k: os.path.join(S20, 'ft', 'C2', f'fin_s0_f{k}.npz')
F_OUT = os.path.join(OUTL, 'pred_c2_s0.npz')
if os.path.exists(F_OUT):
    sys.exit(f'ABORTO: {F_OUT} ya existe')

def carga_c2(k):
    est = torch.load(e_c2(k), map_location='cpu')
    est = {kk: v.float() if v.is_floating_point() else v for kk, v in est.items()}
    tr = np.sort(folds[k][0])
    mu = X0_D[tr].mean(0)
    sd = X0_D[tr].std(0)
    sd[sd < 10 * np.finfo(np.float64).eps] = 1.0
    m = Modelo(swin(), make_classifier(hc, D, torch.device('cpu'), seed=0), mu, sd)
    m.load_state_dict(est, strict=True)
    m.mu.copy_(torch.as_tensor(mu, dtype=torch.float32))
    m.sd.copy_(torch.as_tensor(sd, dtype=torch.float32))
    return m.to(dev_)
assert os.path.exists(os.path.join(PRE, 'PREP_LUNA25_LISTO'))
FIL = pd.read_csv(os.path.join(PRE, 'filas.csv'))
N = len(FIL)
IMG_L = torch.from_numpy(np.load(os.path.join(PRE, 'img.f16.npy')))
PM_L = torch.from_numpy(np.load(os.path.join(PRE, 'pm.u8.npy')))
EX_L = np.load(os.path.join(PRE, 'extra.npy'))
assert len(IMG_L) == len(PM_L) == len(EX_L) == N and np.isfinite(EX_L).all()
P = np.zeros((5, N))
chk = []
t0 = time.time()
for k in range(5):
    model = carga_c2(k)
    dp = np.abs(predice(model, IMG_T, PM_T, EX_T, np.arange(len(y_te))) - np.load(f_c2(k))['pred_te'])
    chk.append(dict(k=k, med_dp=float(np.median(dp)), max_dp=float(dp.max())))
    print(f"  C2 s0 k{k}: LIDC test |Δp| mediana {chk[-1]['med_dp']:.1e} máx {chk[-1]['max_dp']:.1e}", flush=True)
    assert chk[-1]['med_dp'] < 0.001, chk[-1]
    P[k] = predice(model, IMG_L, PM_L, EX_L, np.arange(N))
    assert np.isfinite(P[k]).all()
    print(f'    LUNA25 predicho ({(time.time() - t0) / 60:.0f} min)', flush=True)
    del model
    torch.cuda.empty_cache()
np.savez(F_OUT, NoduleID=FIL['NoduleID'].values.astype(str), P=P)
pd.DataFrame(chk).to_csv(os.path.join(OUTL, 'control_lidc_c2.csv'), index=False)
print('LUNA25_C2_LISTO', flush=True)
