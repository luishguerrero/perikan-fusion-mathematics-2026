import json, os, sys
import numpy as np, torch
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
R = f'{SW}/runs'
N = f'{R}/revision_R2_20260916/S19_R3_pliegues/cache/orig'
L = lambda s, k: np.load(f'{N}/{s}_{k}.npy', allow_pickle=True)
T = lambda d, s, k: torch.load(f'{R}/{d}/{s}_{k}.pt', weights_only=False)
M = lambda d, s: np.load(f'{R}/{d}/{s}_ms.npy')
n = {'train': 1146, 'val': 213, 'test': 225}
bl = json.load(open(f'{N}/bloques.json'))
b3 = json.load(open(f'{R}/bn_cache_R2_MS3_COMB/ms_bloques.json'))
ok = True
for s in ('train', 'val', 'test'):
    k = n[s]
    y = L(s, 'y')
    p = L(s, 'pids')
    yr = T('bn_cache_noaug', s, 'y').numpy().ravel()
    pr = np.load(f'{R}/bn_cache_noaug/{s}_pids.npy', allow_pickle=True)
    c1 = len(y) == k and (y == yr).all() and (p.astype(str) == pr.astype(str)).all()
    geo = L(s, 'geo')
    g3 = T('bn_cache_R2_MS3_COMB', s, 'geo').numpy()[:k]
    bn = L(s, 'bn').astype(np.float32)
    bn3 = T('bn_cache_R2_MS3_COMB', s, 'bn').float().numpy()[:k]
    msg = L(s, 'msg')
    mg = M('bn_cache_R3_GLOBAL', s)[:k]
    ms4 = L(s, 'ms4')
    m4 = M('bn_cache_R2_MS4_COMB', s)[:k]
    m3 = M('bn_cache_R2_MS3_COMB', s)[:k]
    sub = np.hstack([msg[:, slice(*bl['msg'][b])] for b in b3])
    d = dict(geo=np.abs(geo - g3).max(), bn=np.abs(bn - bn3).max(), msg=np.abs(msg - mg).max(), msg_rel=np.abs(msg - mg).max() / np.abs(mg).max(), ms3=np.abs(sub - m3).max(), ms4=np.abs(ms4 - m4).max())
    print(f"{s}: filas={len(y)} orden/etiquetas={('OK' if c1 else 'FALLA')} " + ' '.join((f'{a}={v:.2e}' for a, v in d.items())))
    ok &= c1 and d['geo'] < 0.001 and (d['bn'] < 0.01) and (d['msg'] < 0.01) and (d['ms3'] < 0.01) and (d['ms4'] < 0.01)
    ret = L(s, 'ret')
    print(f'   anillo mm vacío→1 celda por nivel: {ret.sum(0).astype(int).tolist()} de {len(ret)}')
print('VERIFICACION', 'PASA' if ok else 'FALLA')
