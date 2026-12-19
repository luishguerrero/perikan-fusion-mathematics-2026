import json, os, sys
import numpy as np, pandas as pd
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
S20 = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5')
sys.path.insert(0, os.path.join(SW, 'runs', 'revision_R2_20260916', 'code'))
import comun_r5 as K
ids = pd.read_csv(os.path.join(S20, 'lndb', 'prep', 'filas.csv'))['NoduleID'].values.astype(str)
assert (np.load(os.path.join(SW, 'runs', 'sota_clip', 'datos', 'planos_lndb_ids.npy')) == ids).all()
o = np.full(len(K.yd), np.nan)
o_viejo = np.full(len(K.yd), np.nan)
T, TV, L = ([], [], [])
for k in range(5):
    z = np.load(os.path.join(S20, 'clip_nodule_lndb', f'es_s0_f{k}.npz'))
    v = np.load(os.path.join(S20, 'clip_nodule', f'es_s0_f{k}.npz'))
    assert (z['idx_k'] == K.folds[k][1]).all()
    o[z['idx_k']] = z['pred_k']
    o_viejo[v['idx_k']] = v['pred_k']
    T.append(z['pred_te'])
    TV.append(v['pred_te'])
    L.append(z['pred_lndb'])
t, tv = (np.mean(T, 0), np.mean(TV, 0))
ctrl = dict(test_max=float(np.abs(t - tv).max()), test_mediana=float(np.median(np.abs(t - tv))), test_corr=float(np.corrcoef(t, tv)[0, 1]), oof_corr=float(np.corrcoef(o, o_viejo)[0, 1]))
print('control CLIP reentrenado frente al original:', {k: round(v, 4) for k, v in ctrl.items()}, flush=True)
np.savez(os.path.join(S20, 'reenvio', 'lndb', 'pred_clip_s0.npz'), NoduleID=ids, nombres=np.array(['CLIP_nodule, Zhuang 2025 (s0)']), oof=o[None], test=t[None], lndb=np.mean(L, 0)[None], control=json.dumps(ctrl))
print('JUNTA_CLIP_LISTA', flush=True)
