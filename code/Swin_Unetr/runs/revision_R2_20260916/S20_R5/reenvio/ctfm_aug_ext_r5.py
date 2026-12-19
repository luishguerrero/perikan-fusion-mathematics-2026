import argparse, ast, os, sys, time
import numpy as np, torch, torch.nn.functional as F, nibabel as nib
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
R2 = os.path.join(SW, 'runs', 'revision_R2_20260916')
S20 = os.path.join(R2, 'S20_R5')
OUT = os.path.join(S20, 'reenvio', 'ctfm_aug')
ap = argparse.ArgumentParser()
ap.add_argument('--device', default='cuda:0')
ap.add_argument('--conjunto', required=True, choices=['test', 'luna25', 'lndb'])
a = ap.parse_args()
DEV = torch.device(a.device)
os.chdir(f'{SW}/runs')
PT = 'pretrained_R3'
TRANS = [(z, k, x) for z in (0, 1) for k in range(4) for x in (0, 1)]
from monai.networks.nets.segresnet_ds import SegResEncoder
from safetensors.torch import load_file

def limpia(sd, prefijos=('module.', 'trunk.', 'model.', 'backbone.')):
    out = {}
    for k, v in sd.items():
        for p in prefijos:
            if k.startswith(p):
                k = k[len(p):]
        out[k] = v
    return out
ct = SegResEncoder(spatial_dims=3, in_channels=1, init_filters=32, blocks_down=(1, 2, 2, 4, 4))
sdc = limpia(load_file(f'{PT}/ctfm_model.safetensors'))
t = ct.state_dict()
ok = {k: v for k, v in sdc.items() if k in t and v.shape == t[k].shape}
assert len(ok) == len(t)
ct.load_state_dict(ok)
ct = ct.eval().to(DEV)

def region(feats, mt):
    out = []
    for f in feats:
        f = f.float()
        mk = F.adaptive_max_pool3d(mt, f.shape[2:])
        ring = (F.max_pool3d(mk, 3, 1, 1) - mk).clamp(min=0)
        for r in (mk, ring):
            den = r.sum(dim=(2, 3, 4)).clamp(min=1.0)
            mu = (f * r).sum(dim=(2, 3, 4)) / den
            out += [mu, ((f * f * r).sum(dim=(2, 3, 4)) / den - mu * mu).clamp(min=0).sqrt()]
    return torch.cat(out, 1).flatten().cpu().numpy()

def tr_(t, z, k, x):
    if z:
        t = t.flip(2)
    if k:
        t = torch.rot90(t, k, dims=(3, 4))
    if x:
        t = t.flip(4)
    return t
if a.conjunto == 'test':
    from split_utils import manifest_rows, load_cache
    from monai.networks.nets import SwinUNETR
    from config_train import TrainConfig
    DATA = f'{SW}/../LIDC_processed'
    P = load_cache(with_bn=False, cache_dir='bn_cache')
    filas = list(manifest_rows('test', P['pid_test']).itertuples())
    REF = np.load(f'{PT}/emb_region_ctfm.npz')['X_te']
    cfg = TrainConfig()
    s1 = SwinUNETR(img_size=cfg.img_size, in_channels=cfg.in_channels, out_channels=cfg.seg_classes, feature_size=cfg.feature_size, use_checkpoint=False)
    ck = torch.load(f'{SW}/runs/stage1_lr_6e-4_hd_0.5_no_last/best_model.pt', map_location='cpu', weights_only=False)
    sd = {k.replace('module.', ''): v for k, v in ck.get('model_state', ck.get('model_state_dict', ck)).items()}
    sd = {k[len('swin_unetr.'):] if k.startswith('swin_unetr.') else k[2:] if k.startswith('s.') else k: v for k, v in sd.items()}
    t = s1.state_dict()
    s1.load_state_dict({k: v for k, v in sd.items() if k in t and v.shape == t[k].shape}, strict=False)
    s1 = s1.eval().to(DEV)

    def entrada(i):
        v = np.asarray(nib.load(f'{DATA}/test/{filas[i].image_path}').dataobj).astype(np.float32)
        x = np.clip((v - cfg.hu_min) / (cfg.hu_max - cfg.hu_min), 0, 1).astype(np.float32)
        with torch.no_grad():
            M = (s1(torch.from_numpy(x)[None, None].to(DEV)).argmax(1) == 1).float()[:, None]
        return (v, M)
    N = len(filas)
else:
    PRE = os.path.join(S20, 'lndb' if a.conjunto == 'lndb' else 'luna25', 'prep')
    HU = np.load(os.path.join(PRE, 'hu.i16.npy'), mmap_mode='r')
    PM = np.load(os.path.join(PRE, 'pm.u8.npy'), mmap_mode='r')
    REF = np.load(os.path.join(S20, 'reenvio', 'lndb' if a.conjunto == 'lndb' else 'luna25', 'ctfm_region.npy'))
    N = len(HU)
    assert len(REF) == N

    def entrada(i):
        return (np.array(HU[i]).astype(np.float32), torch.from_numpy(np.array(PM[i], np.float32))[None, None].to(DEV))
assert len(REF) == N
E = np.zeros((len(TRANS), N, REF.shape[1]), np.float16)
t0 = time.time()
with torch.no_grad():
    for i in range(N):
        v, M = entrada(i)
        v2 = torch.from_numpy(np.clip((v + 1024.0) / 3072.0, 0, 1).astype(np.float32))[None, None].to(DEV)
        for j, (z, k, xf) in enumerate(TRANS):
            E[j, i] = region(ct(tr_(v2, z, k, xf)), tr_(M, z, k, xf))
        if i % 250 == 0:
            print(f'  {a.conjunto} {i}/{N} ({time.time() - t0:.0f}s)', flush=True)
d = np.abs(E[0].astype(np.float32) - REF)
rel = float(np.median(d / (np.abs(REF) + 0.001)))
print(f'control identidad {a.conjunto}: mediana |Δ| relativo {rel:.2e}, correlación {np.corrcoef(E[0].astype(np.float32).ravel(), REF.ravel())[0, 1]:.6f}', flush=True)
assert rel < 0.01, 'la identidad no reproduce los embebidos guardados'
assert np.isfinite(E.astype(np.float32)).all()
np.save(os.path.join(OUT, f'emb_{a.conjunto}_aug.npy'), E)
print(f'CTFM_AUG_{a.conjunto.upper()}_LISTO ({(time.time() - t0) / 60:.0f} min)', flush=True)
