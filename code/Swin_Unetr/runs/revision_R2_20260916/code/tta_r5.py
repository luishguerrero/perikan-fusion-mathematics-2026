import os, sys, time
import numpy as np, torch
A0 = sys.argv[1:]
cand = A0[A0.index('--cand') + 1]
disp = A0[A0.index('--device') + 1]
sys.argv = [sys.argv[0], '--cand', cand, '--device', disp]
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
src = open(os.path.join(SW, 'runs', 'revision_R2_20260916', 'code', 'rasgos_ft_r5.py')).read()
exec(compile(src.split('Z_dev = np.full(')[0], 'rasgos_ft_r5_defs', 'exec'))
OUTT = os.path.join(S20, 'tta', cand)
os.makedirs(OUTT, exist_ok=True)
TR = [(fz, fx, k) for fz in (0, 1) for fx in (0, 1) for k in range(4)]

def orienta(t, fz, fx, k):
    if fz:
        t = t.flip(2)
    if fx:
        t = t.flip(4)
    return torch.rot90(t, k, dims=(3, 4)) if k else t

@torch.no_grad()
def predice_tta(model, IMG, PM, EXT, idx, bs=8):
    model.eval()
    P = np.zeros((len(TR), len(idx)))
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        x0 = IMG[b].to(dev_).float().unsqueeze(1)
        pm0 = PM[b].to(dev_).float().unsqueeze(1)
        ex = torch.from_numpy(EXT[b]).float().to(dev_)
        for r, (fz, fx, k) in enumerate(TR):
            x = orienta(x0, fz, fx, k)
            pm = orienta(pm0, fz, fx, k)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hs = model.s.swinViT(x, model.s.normalize)
            z = model.descriptor(hs, pm, ex)
            with torch.autocast('cuda', enabled=False):
                lg = model.head(((z - model.mu) / model.sd).clamp(-10, 10))
            P[r, i:i + len(b)] = torch.softmax(lg.float(), 1)[:, 1].cpu().numpy()
    return P
P_dev = np.full((len(TR), len(y_dev)), np.nan)
P_te = np.full((5, len(TR), len(y_te)), np.nan)
t0 = time.time()
for k in range(5):
    tr, vl = folds[k]
    t = time.time()
    fin = np.load(os.path.join(FT, f'fin_s0_f{k}.npz'))
    assert (fin['idx_k'] == vl).all()
    est = torch.load(os.path.join(FT, f'estado_s0_f{k}.pt'), map_location='cpu')
    est = {kk: v.float() if v.is_floating_point() else v for kk, v in est.items()}
    mu = X0_D[np.sort(tr)].mean(0)
    sd = X0_D[np.sort(tr)].std(0)
    sd[sd < 10 * np.finfo(np.float64).eps] = 1.0
    model = Modelo(swin(), make_classifier(hc, D, torch.device('cpu'), seed=0), mu, sd)
    model.load_state_dict(est, strict=True)
    model.mu.copy_(torch.as_tensor(mu, dtype=torch.float32))
    model.sd.copy_(torch.as_tensor(sd, dtype=torch.float32))
    model = model.to(dev_)
    P_dev[:, vl] = predice_tta(model, IMG_D, PM_D, EX_D, vl)
    P_te[k] = predice_tta(model, IMG_T, PM_T, EX_T, np.arange(len(y_te)))
    print(f"  pliegue {k}: identidad frente a fin_s0: max|Δp| pliegue {np.abs(P_dev[0, vl] - fin['pred_k']).max():.2e}, test {np.abs(P_te[k, 0] - fin['pred_te']).max():.2e} ({time.time() - t:.0f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
np.savez(os.path.join(OUTT, 'tta.npz'), P_dev=P_dev, P_te=P_te, transformaciones=np.array(TR))
print(f'TTA_{cand}_LISTO ({time.time() - t0:.0f}s)', flush=True)
