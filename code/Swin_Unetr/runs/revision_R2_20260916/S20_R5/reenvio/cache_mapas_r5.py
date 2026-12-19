import argparse, os, sys, time
import numpy as np, torch, torch.nn.functional as F
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
ap = argparse.ArgumentParser()
ap.add_argument('--device', default='cuda:1')
ap.add_argument('--lote', type=int, default=4)
a = ap.parse_args()
from monai.networks.nets import SwinUNETR
S20 = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5')
OUT = os.path.join(S20, 'attn')
os.makedirs(OUT, exist_ok=True)
CKPT = os.path.join(SW, 'runs', 'stage1_lr_6e-4_hd_0.5_no_last', 'best_model.pt')
D_ = torch.device(a.device)
try:
    s = SwinUNETR(img_size=(96, 96, 96), in_channels=1, out_channels=2, feature_size=48, use_checkpoint=False)
except TypeError:
    s = SwinUNETR(in_channels=1, out_channels=2, feature_size=48, use_checkpoint=False)
ck = torch.load(CKPT, map_location='cpu', weights_only=False)
sd = ck.get('model_state', ck.get('model_state_dict', ck))
sd = {k.replace('module.', ''): v for k, v in sd.items()}
sd = {k[len('swin_unetr.'):] if k.startswith('swin_unetr.') else k: v for k, v in sd.items()}
r = s.load_state_dict({k: v for k, v in sd.items() if k in s.state_dict()}, strict=False)
assert not r.missing_keys
s = s.eval().to(D_)
FUENTES = {'dev': ('parches/dev_img.npy', 'parches/dev_pm.npy'), 'test': ('parches/test_img.npy', 'parches/test_pm.npy'), 'luna': ('luna25/prep/img.f16.npy', 'luna25/prep/pm.u8.npy')}
t0 = time.time()
for nom, (fi, fp) in FUENTES.items():
    IMG = np.load(os.path.join(S20, fi), mmap_mode='r')
    PM = np.load(os.path.join(S20, fp), mmap_mode='r')
    N = len(IMG)
    om = lambda k, sh, dt: np.lib.format.open_memmap(os.path.join(OUT, f'{nom}_{k}.npy'), mode='w+', dtype=dt, shape=sh)
    L1, L2 = (om('L1', (N, 96, 12, 12, 12), np.float16), om('L2', (N, 192, 12, 12, 12), np.float16))
    M1, M2 = (om('M1', (N, 12, 12, 12), np.uint8), om('M2', (N, 12, 12, 12), np.uint8))
    C = np.zeros((N, 3), np.float32)
    O1 = np.zeros((N, 3), np.int16)
    for i in range(0, N, a.lote):
        x = torch.from_numpy(np.asarray(IMG[i:i + a.lote], np.float32)).unsqueeze(1).to(D_)
        m = torch.from_numpy(np.asarray(PM[i:i + a.lote], np.float32)).unsqueeze(1).to(D_)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            hs = s.swinViT(x, s.normalize)
        h1, h2 = (hs[1].float(), hs[2].float())
        assert h1.shape[1:] == (96, 24, 24, 24) and h2.shape[1:] == (192, 12, 12, 12)
        m1 = F.adaptive_max_pool3d(m, (24, 24, 24))
        m2 = F.adaptive_max_pool3d(m, (12, 12, 12))
        for b in range(x.shape[0]):
            j = i + b
            idx = torch.nonzero(m[b, 0] > 0).float()
            c = idx.mean(0).cpu().numpy() if len(idx) else np.full(3, 47.5, np.float32)
            C[j] = c
            o = np.clip(np.floor(c / 4).astype(int) - 6, 0, 12)
            O1[j] = o
            L1[j] = h1[b, :, o[0]:o[0] + 12, o[1]:o[1] + 12, o[2]:o[2] + 12].cpu().numpy().astype(np.float16)
            M1[j] = m1[b, 0, o[0]:o[0] + 12, o[1]:o[1] + 12, o[2]:o[2] + 12].cpu().numpy().astype(np.uint8)
            L2[j] = h2[b].cpu().numpy().astype(np.float16)
            M2[j] = m2[b, 0].cpu().numpy().astype(np.uint8)
        if i % 800 == 0:
            print(f'  {nom} {i}/{N} ({time.time() - t0:.0f} s)', flush=True)
    L1.flush()
    L2.flush()
    M1.flush()
    M2.flush()
    np.save(os.path.join(OUT, f'{nom}_C.npy'), C)
    np.save(os.path.join(OUT, f'{nom}_O1.npy'), O1)
    print(f'{nom}: {N} nódulos; máscara vacía en {int((np.asarray(M2).reshape(N, -1).sum(1) == 0).sum())} ({time.time() - t0:.0f} s)', flush=True)
print('CACHE_MAPAS_LISTO', flush=True)
