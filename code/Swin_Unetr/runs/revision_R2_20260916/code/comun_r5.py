import os, sys
import numpy as np
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
CODE = os.path.join(SW, 'runs', 'revision_R2_20260916', 'code')
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
from sklearn.metrics import roc_auc_score as A, matthews_corrcoef
from split_utils import manifest_rows
import datos_pliegue_r3 as DP
S20 = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5')
SEMILLAS = (0, 1, 2, 3, 4)
DIR_CAND = {'C0': 'cabeza/C0', 'C1': 'cabeza/C1', 'C2': 'ft/C2', 'C3': 'ft/C3', 'C4': 'cabeza/C4'}
dev, te, cop, folds, bl, is_a = DP.cargar(('geo',))
yd, yt = (dev['y'].astype(int), te['y'].astype(int))
n_tr = dev['n_tr']
_tr = manifest_rows('train', dev['pids'][:n_tr], manifest=os.path.join(DP.LIDC, 'train', 'manifests', 'patch_manifest_originals_only.csv'))
_va = manifest_rows('val', dev['pids'][n_tr:])
_tt = manifest_rows('test', te['pids'])
dd = np.concatenate([_tr['diameter_mm'].values, _va['diameter_mm'].values]).astype(float)
dt = _tt['diameter_mm'].values.astype(float)

def emparejar():
    mal = list(np.where(yd == 1)[0])
    ben = list(np.where(yd == 0)[0])
    pares = []
    for i in sorted(mal, key=lambda i: dd[i]):
        j = min(ben, key=lambda b: abs(dd[b] - dd[i]))
        if abs(dd[j] - dd[i]) <= 0.5:
            pares.append((i, j))
            ben.remove(j)
    return np.array(pares)
PO = emparejar()
IO = PO.ravel()
assert len(PO) == 144
_r11 = np.random.default_rng(11)
BO = [PO[_r11.integers(0, len(PO), len(PO))].ravel() for _ in range(5000)]
CI, CJ = np.where((yt[:, None] == 1) & (yt[None, :] == 0) & (np.abs(dt[:, None] - dt[None, :]) <= 1.0))
assert len(CI) == 478
_up, _inv = np.unique(te['pids'].astype(str), return_inverse=True)
_rr = np.random.default_rng(11)
WC = []
for _ in range(5000):
    _k = np.bincount(_rr.integers(0, len(_up), len(_up)), minlength=len(_up))[_inv]
    _w = _k[CI] * _k[CJ]
    if _w.sum() > 0:
        WC.append(_w)
_r7 = np.random.default_rng(7)
I7 = [i for i in (_r7.integers(0, len(yt), len(yt)) for _ in range(5000)) if 0 < yt[i].sum() < len(i)]
_r42 = np.random.default_rng(42)
I42 = [i for i in (_r42.integers(0, len(yt), len(yt)) for _ in range(5000)) if 0 < yt[i].sum() < len(i)]
pct = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
pval = lambda d: float(min(1.0, 2 * min((np.asarray(d) <= 0).mean(), (np.asarray(d) >= 0).mean())))

def auc_pares(s, w=None):
    d = s[CI] - s[CJ]
    return float(np.average((d > 0) + 0.5 * (d == 0), weights=w))

def candidato(c, fase='fin'):
    d = os.path.join(S20, DIR_CAND[c])
    oof, tst = ([], [])
    for s in SEMILLAS:
        o = np.full(len(yd), np.nan)
        t = []
        for k in range(5):
            z = np.load(os.path.join(d, f'{fase}_s{s}_f{k}.npz'))
            assert (z['idx_k'] == folds[k][1]).all()
            o[z['idx_k']] = z['pred_k']
            t.append(z['pred_te'])
        assert not np.isnan(o).any()
        oof.append(o)
        tst.append(np.mean(t, 0))
    return dict(oof=np.array(oof), test=np.array(tst))

def referencia(nombre):
    z = np.load(os.path.join(DP.S19, 'sota', f'{nombre}.npz'))
    assert (z['y_te'] == yt).all()
    k = np.isin(z['seeds'], SEMILLAS)
    assert k.sum() == len(SEMILLAS), (nombre, z['seeds'])
    return dict(oof=z['oof_probs'][k], test=z['test_probs'][k])
