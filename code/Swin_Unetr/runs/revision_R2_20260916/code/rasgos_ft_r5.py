import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
CODE = os.path.join(SW, 'runs', 'revision_R2_20260916', 'code')
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
ap = argparse.ArgumentParser()
ap.add_argument('--cand', required=True, choices=['C2', 'C3'])
ap.add_argument('--device', default='0')
a = ap.parse_args()
from monai.networks.nets import SwinUNETR
import datos_pliegue_r3 as DP
from celdas_r2 import head_de
from benchmark_pooling_methods import make_classifier
S20 = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5')
PAR = os.path.join(S20, 'parches')
FT = os.path.join(S20, 'ft', a.cand)
OUT = os.path.join(S20, 'ft_cabeza', a.cand)
os.makedirs(OUT, exist_ok=True)
dev_ = torch.device(f'cuda:{a.device}')
torch.cuda.set_device(dev_)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev, te, cop, folds, bl, is_a = DP.cargar(('geo',))
y_dev = dev['y'].astype(int)
y_te = te['y'].astype(int)
dd, _ = DP.diametros(dev, cop)
p = json.load(open(os.path.join(S20, '..', 'S16', 'ganador.json')))
p = p.get('best_params', p)
hc = head_de(p, 'KAN')
t0 = time.time()
IMG_D = torch.from_numpy(np.load(os.path.join(PAR, 'dev_img.npy')))
IMG_T = torch.from_numpy(np.load(os.path.join(PAR, 'test_img.npy')))
PM_D = torch.from_numpy(np.load(os.path.join(PAR, 'dev_pm.npy')))
PM_T = torch.from_numpy(np.load(os.path.join(PAR, 'test_pm.npy')))
EX_D = np.load(os.path.join(PAR, 'dev_extra.npy'))
EX_T = np.load(os.path.join(PAR, 'test_extra.npy'))
X0_D = np.hstack([np.load(os.path.join(PAR, 'dev_msgfull.npy')), EX_D])
D = X0_D.shape[1]
assert D == 2892, D
assert len(IMG_D) == len(y_dev) == len(dd) and len(IMG_T) == len(y_te)
print(f'== rasgos {a.cand} · datos en memoria {time.time() - t0:.0f}s · dev {len(y_dev)} test {len(y_te)} · D={D}', flush=True)
AMP = F.adaptive_max_pool3d

def st(v, m):
    den = m.sum(dim=(2, 3, 4)).clamp(min=1.0)
    mu = (v * m).sum(dim=(2, 3, 4)) / den
    var = (v * v * m).sum(dim=(2, 3, 4)) / den - mu * mu
    return (mu, var.clamp(min=1e-10).sqrt())

class Modelo(nn.Module):

    def __init__(self, s, head, mu, sd):
        super().__init__()
        self.s = s
        self.head = head
        self.register_buffer('mu', torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer('sd', torch.as_tensor(sd, dtype=torch.float32))

    def descriptor(self, hs, pm, extra):
        fe = []
        for l in range(4):
            f = hs[l].float()
            mk = AMP(pm, f.shape[2:])
            ring = (F.max_pool3d(mk, 3, 1, 1) - mk).clamp(min=0)
            fe += [*st(f, mk), *st(f, ring)]
        return torch.cat(fe + [extra], 1)

def swin():
    try:
        return SwinUNETR(img_size=(96, 96, 96), in_channels=1, out_channels=2, feature_size=48, use_checkpoint=False)
    except TypeError:
        return SwinUNETR(in_channels=1, out_channels=2, feature_size=48, use_checkpoint=False)

@torch.no_grad()
def extrae(model, IMG, PM, EXT, idx, bs=8):
    model.eval()
    Z, P = ([], [])
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        x = IMG[b].to(dev_).float().unsqueeze(1)
        pm = PM[b].to(dev_).float().unsqueeze(1)
        ex = torch.from_numpy(EXT[b]).float().to(dev_)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hs = model.s.swinViT(x, model.s.normalize)
        z = model.descriptor(hs, pm, ex)
        with torch.autocast('cuda', enabled=False):
            lg = model.head(((z - model.mu) / model.sd).clamp(-10, 10))
        Z.append(z.float().cpu().numpy())
        P.append(torch.softmax(lg.float(), 1)[:, 1].cpu().numpy())
    return (np.concatenate(Z), np.concatenate(P).astype(np.float64))
Z_dev = np.full((len(y_dev), D), np.nan, np.float32)
Z_te = np.full((5, len(y_te), D), np.nan, np.float32)
fold_of = np.full(len(y_dev), -1)
dif_k, dif_te = ([], [])
for k in range(5):
    t = time.time()
    tr, vl = folds[k]
    fin = np.load(os.path.join(FT, f'fin_s0_f{k}.npz'))
    assert (fin['idx_k'] == vl).all()
    est = torch.load(os.path.join(FT, f'estado_s0_f{k}.pt'), map_location='cpu')
    est = {kk: v.float() if v.is_floating_point() else v for kk, v in est.items()}
    mu = X0_D[np.sort(tr)].mean(0)
    sd = X0_D[np.sort(tr)].std(0)
    sd[sd < 10 * np.finfo(np.float64).eps] = 1.0
    model = Modelo(swin(), make_classifier(hc, D, torch.device('cpu'), seed=0), mu, sd)
    r = model.load_state_dict(est, strict=True)
    model.mu.copy_(torch.as_tensor(mu, dtype=torch.float32))
    model.sd.copy_(torch.as_tensor(sd, dtype=torch.float32))
    model = model.to(dev_)
    zk, pk = extrae(model, IMG_D, PM_D, EX_D, vl)
    zt, pt = extrae(model, IMG_T, PM_T, EX_T, np.arange(len(y_te)))
    Z_dev[vl] = zk
    Z_te[k] = zt
    fold_of[vl] = k
    dif_k.append(float(np.abs(pk - fin['pred_k']).max()))
    dif_te.append(float(np.abs(pt - fin['pred_te']).max()))
    print(f'  pliegue {k}: {len(vl)} dev + {len(y_te)} test · max|Δp| frente a fin_s0_f{k}: pliegue {dif_k[-1]:.2e}, test {dif_te[-1]:.2e} ({time.time() - t:.0f}s)', flush=True)
    del model
    torch.cuda.empty_cache()
assert not np.isnan(Z_dev).any() and (not np.isnan(Z_te).any()) and (fold_of >= 0).all()
np.savez(os.path.join(OUT, 'rasgos.npz'), Z_dev=Z_dev, Z_te=Z_te, y_dev=y_dev, y_te=y_te, fold_of=fold_of, dd=dd, dif_pred_k=np.array(dif_k), dif_pred_te=np.array(dif_te))
print(f'RASGOS_{a.cand}_LISTO ({time.time() - t0:.0f}s)', flush=True)
