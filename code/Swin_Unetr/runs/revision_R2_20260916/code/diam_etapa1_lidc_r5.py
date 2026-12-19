import json, os, sys
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr/runs/revision_R2_20260916/code')
import comun_r5 as K
PAR = os.path.join(K.S20, 'parches')
filas = [('dev', np.load(os.path.join(PAR, 'dev_pm.npy'), mmap_mode='r'), np.concatenate([K._tr['centroid_in_patch'].values, K._va['centroid_in_patch'].values]), np.concatenate([K._tr['voxel_spacing_mm'].values, K._va['voxel_spacing_mm'].values]), K.dd), ('test', np.load(os.path.join(PAR, 'test_pm.npy'), mmap_mode='r'), K._tt['centroid_in_patch'].values, K._tt['voxel_spacing_mm'].values, K.dt)]
EST = np.ones((3, 3, 3), bool)

def diam(n, esp):
    return 2.0 * (3.0 * n * float(np.prod(esp)) / (4.0 * np.pi)) ** (1.0 / 3.0)
for nom, PM, CEN, ESP, DM in filas:
    res = {r: [] for r in ('todo', 'comp', 'comp5')}
    dist = []
    vacias = 0
    for i in range(len(DM)):
        m = np.asarray(PM[i]).astype(bool)
        c = np.array(json.loads(CEN[i]))
        esp = np.array(json.loads(ESP[i]), float)
        if not m.any():
            vacias += 1
            [res[r].append(np.nan) for r in res]
            dist.append(np.nan)
            continue
        res['todo'].append(diam(m.sum(), esp))
        lab, nc = ndi.label(m, EST)
        l0 = lab[tuple(c)]
        if l0 > 0:
            d0 = 0.0
        else:
            dt, ind = ndi.distance_transform_edt(lab == 0, sampling=esp, return_indices=True)
            d0 = float(dt[tuple(c)])
            l0 = lab[tuple(ind[:, c[0], c[1], c[2]])]
        dist.append(d0)
        n = (lab == l0).sum()
        res['comp'].append(diam(n, esp))
        res['comp5'].append(diam(n, esp) if d0 <= 5.0 else np.nan)
    dist = np.array(dist)
    print(f'== {nom}: {len(DM)} nódulos · máscara vacía {vacias} · centroide fuera de la máscara {(dist > 0).sum()} (distancia a la componente, mm: mediana {(np.nanmedian(dist[dist > 0]) if (dist > 0).any() else 0):.1f}, > 5 mm {(dist > 5).sum()})')
    for r, v in res.items():
        v = np.array(v)
        ok = np.isfinite(v)
        e = v[ok] - DM[ok]
        print(f"  {r:6s} con diámetro {ok.sum():4d} · r Pearson {np.corrcoef(v[ok], DM[ok])[0, 1]:.3f} · Spearman {__import__('scipy.stats').stats.spearmanr(v[ok], DM[ok])[0]:.3f} · error mediano {np.median(e):+.2f} mm · |error| mediano {np.median(np.abs(e)):.2f} · |error| <= 1 mm {np.mean(np.abs(e) <= 1):.2f} · p95 |error| {np.percentile(np.abs(e), 95):.2f}")
