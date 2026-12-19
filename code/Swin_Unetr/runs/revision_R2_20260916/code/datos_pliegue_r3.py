import json, os, re, sys
import numpy as np, pandas as pd
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
from c_brazos import pid2fold, folds_de
from split_utils import build_group_a_mask, manifest_rows
S19 = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S19_R3_pliegues')
CACHE = os.path.join(S19, 'cache')
LIDC = os.path.join(SW, '..', 'LIDC_processed')
BASE = ('y', 'pids', 'ruta')

def _L(d, s, k):
    return np.load(os.path.join(d, f'{s}_{k}.npy'), allow_pickle=True)

def cargar(claves=('geo', 'msg')):
    O = {s: {k: _L(os.path.join(CACHE, 'orig'), s, k) for k in tuple(claves) + BASE} for s in ('train', 'val', 'test')}
    n_tr = len(O['train']['y'])
    dev = {k: np.concatenate([O['train'][k], O['val'][k]]) for k in O['train']}
    dev['n_tr'] = n_tr
    te = O['test']
    mapa = pid2fold()
    folds = folds_de(dev['pids'], mapa)
    cop = []
    for k in range(5):
        c = {kk: _L(os.path.join(CACHE, f'F{k}'), 'copias', kk) for kk in tuple(claves) + BASE}
        assert all((mapa[str(p)] != k for p in c['pids'])), f'F{k}: hay copias de pacientes del pliegue retenido'
        cop.append(c)
    bl = json.load(open(os.path.join(CACHE, 'orig', 'bloques.json')))
    is_a = build_group_a_mask('test', te['pids'])
    return (dev, te, cop, folds, bl, is_a)

def selector(bl, bloques):

    def f(d):
        cols = []
        for b in bloques:
            if b.startswith('ms4:'):
                cols.append(d['ms4'][:, slice(*bl['ms4'][b[4:]])])
            elif b.startswith('mm:'):
                cols.append(d['mm'][:, slice(*bl['mm'][b[3:]])])
            else:
                cols.append(d['msg'][:, slice(*bl['msg'][b])])
        return np.hstack(cols).astype(np.float64)
    return f

def diametros(dev, cop):
    n_tr = dev['n_tr']
    tr = manifest_rows('train', dev['pids'][:n_tr], manifest=os.path.join(LIDC, 'train', 'manifests', 'patch_manifest_originals_only.csv'))
    va = manifest_rows('val', dev['pids'][n_tr:])
    dd = np.concatenate([tr['diameter_mm'].values, va['diameter_mm'].values]).astype(float)
    clave = {(str(p), str(int(n))): d for p, n, d in zip(tr['patient_id'].astype(str), tr['nodule_id'], tr['diameter_mm'].astype(float))}
    dc = []
    for c in cop:
        v = []
        for p, r in zip(c['pids'], c['ruta']):
            m = re.search('_([^_]+)_(\\d{5})\\.nii\\.gz$', os.path.basename(str(r)))
            v.append(clave[str(p), m.group(1)])
        dc.append(np.array(v, float))
    return (dd, dc)

def pesos_tamano(logd_fit, y_fit, logd, y, clip=(0.2, 5.0)):
    from scipy.stats import gaussian_kde
    k_all = gaussian_kde(logd_fit)
    k_c = {c: gaussian_kde(logd_fit[y_fit == c]) for c in (0, 1)}
    w = np.empty(len(logd))
    for c in (0, 1):
        m = y == c
        w[m] = k_all(logd[m]) / k_c[c](logd[m])
    w = np.clip(w, *clip)
    for c in (0, 1):
        m = y == c
        w[m] *= m.sum() / w[m].sum()
    return w
