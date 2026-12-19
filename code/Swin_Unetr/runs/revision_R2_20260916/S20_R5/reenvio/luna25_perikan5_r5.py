import os, sys, time
import numpy as np, pandas as pd, torch
A0 = sys.argv[1:]
arg = lambda n, d=None: A0[A0.index(n) + 1] if n in A0 else d
DIR, TAG, DISP = (arg('--dir'), arg('--tag'), arg('--device', '0'))
assert DIR and TAG
sys.argv = [sys.argv[0], '--cand', 'C2', '--fase', 'final', '--device', DISP]
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
src = open(os.path.join(SW, 'runs', 'revision_R2_20260916', 'code', 'ft_rc_r5.py'), encoding='utf-8').read()
exec(compile(src.split('seeds = [int(s) for s in a.seeds.split(",")]')[0], 'ft_rc_r5_defs', 'exec'))
PRE = os.path.join(S20, 'luna25', 'prep')
OUTL = os.path.join(S20, 'reenvio', 'luna25')
os.makedirs(OUTL, exist_ok=True)
D = os.path.join(S20, DIR)
F_OUT = os.path.join(OUTL, f'pred_perikan5_{TAG}.npz')
F_CTL = os.path.join(OUTL, f'control_lidc_{TAG}.csv')

def carga(s, k):
    est = torch.load(os.path.join(D, f'estado_s{s}_f{k}.pt'), map_location='cpu')
    est = {kk: v.float() if v.is_floating_point() else v for kk, v in est.items()}
    tr = np.sort(folds[k][0])
    mu = X0_D[tr].mean(0)
    sd = X0_D[tr].std(0)
    sd[sd < 10 * np.finfo(np.float64).eps] = 1.0
    m = Modelo(swin(), make_classifier(hc, D_FEAT, torch.device('cpu'), seed=0), mu, sd)
    m.load_state_dict(est, strict=True)
    m.mu.copy_(torch.as_tensor(mu, dtype=torch.float32))
    m.sd.copy_(torch.as_tensor(sd, dtype=torch.float32))
    return m.to(dev_)
D_FEAT = X0_D.shape[1]
assert os.path.exists(os.path.join(PRE, 'PREP_LUNA25_LISTO'))
FIL = pd.read_csv(os.path.join(PRE, 'filas.csv'))
N = len(FIL)
IMG_L = torch.from_numpy(np.load(os.path.join(PRE, 'img.f16.npy')))
PM_L = torch.from_numpy(np.load(os.path.join(PRE, 'pm.u8.npy')))
EX_L = np.load(os.path.join(PRE, 'extra.npy'))
assert len(IMG_L) == len(PM_L) == len(EX_L) == N and np.isfinite(EX_L).all()
P = np.full((5, 5, N), np.nan)
chk = []
if os.path.exists(F_OUT):
    z = np.load(F_OUT)
    P = z['P']
    chk = pd.read_csv(F_CTL).to_dict('records') if os.path.exists(F_CTL) else []
t0 = time.time()
for s in range(5):
    if np.isfinite(P[s]).all():
        print(f'  semilla {s}: ya predicha', flush=True)
        continue
    for k in range(5):
        model = carga(s, k)
        dp = np.abs(predice(model, IMG_T, PM_T, EX_T, np.arange(len(y_te)), bs=2) - np.load(os.path.join(D, f'fin_s{s}_f{k}.npz'))['pred_te'])
        chk.append(dict(s=s, k=k, med_dp=float(np.median(dp)), max_dp=float(dp.max())))
        print(f"  {TAG} s{s} k{k}: LIDC test |Δp| mediana {chk[-1]['med_dp']:.1e} máx {chk[-1]['max_dp']:.1e}", flush=True)
        assert chk[-1]['med_dp'] < 0.001, chk[-1]
        P[s, k] = predice(model, IMG_L, PM_L, EX_L, np.arange(N), bs=2)
        assert np.isfinite(P[s, k]).all()
        del model
        torch.cuda.empty_cache()
    np.savez(F_OUT, NoduleID=FIL['NoduleID'].values.astype(str), P=P)
    pd.DataFrame(chk).to_csv(F_CTL, index=False)
    print(f'  semilla {s} guardada ({(time.time() - t0) / 60:.0f} min)', flush=True)
print(f'LUNA25_PERIKAN5_{TAG.upper()}_LISTO', flush=True)
