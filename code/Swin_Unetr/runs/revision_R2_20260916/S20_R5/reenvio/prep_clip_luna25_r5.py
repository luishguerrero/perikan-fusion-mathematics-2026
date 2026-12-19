import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.ndimage import rotate
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
torch.set_num_threads(1)
PRE = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5', 'luna25', 'prep')
OUT = os.path.join(SW, 'runs', 'sota_clip', 'datos')
FIL = pd.read_csv(os.path.join(PRE, 'filas.csv'))

def remuestrea(v, esp, obj):
    t = torch.from_numpy(v)[None, None].float()
    size = [max(1, int(round(s * e / obj))) for s, e in zip(v.shape, esp)]
    return F.interpolate(t, size=size, mode='trilinear', align_corners=False)[0, 0].numpy()

def recorta(v, c, n, fondo=-1024.0):
    out = np.full((n, n, n), fondo, np.float32)
    lo = [int(round(ci)) - n // 2 for ci in c]
    src = tuple((slice(max(l, 0), min(l + n, s)) for l, s in zip(lo, v.shape)))
    dst = tuple((slice(sl.start - l, sl.stop - l) for sl, l in zip(src, lo)))
    out[dst] = v[src]
    return out

def planos(img):
    ci = img.shape[0] // 2
    out = [img[ci, :, :], img[:, ci, :], img[:, :, ci]]
    r02 = rotate(img, 45, axes=(0, 2), reshape=False)
    r12 = rotate(img, 45, axes=(1, 2), reshape=False)
    r01 = rotate(img, 45, axes=(0, 1), reshape=False)
    out += [r02[ci, :, :], r02[:, :, ci], r01[ci, :, :], r01[:, ci, :], r12[:, ci, :], r12[:, :, ci]]
    return np.stack(out).astype(np.float32)

def uno(i):
    HU = np.load(os.path.join(PRE, 'hu.i16.npy'), mmap_mode='r')
    r = FIL.iloc[i]
    v = np.asarray(HU[i]).astype(np.float32)
    esp = r[['esp_z', 'esp_y', 'esp_x']].values.astype(float)
    c = r[['nz', 'ny', 'nx']].values.astype(float)
    img = recorta(remuestrea(v, esp, 1.0), c * esp, 100)
    img = (np.clip(img, -1000, 500) + 1000.0) / 1500.0
    return planos(img).astype(np.float16)
if __name__ == '__main__':
    t0 = time.time()
    with Pool(24) as pool:
        X = np.stack(pool.map(uno, range(len(FIL)), chunksize=8))
    np.save(os.path.join(OUT, 'planos_luna25.npy'), X)
    np.save(os.path.join(OUT, 'planos_luna25_ids.npy'), FIL['NoduleID'].values.astype(str))
    print(f'PREP_CLIP_LUNA25_LISTO {X.shape} ({(time.time() - t0) / 60:.1f} min)', flush=True)
