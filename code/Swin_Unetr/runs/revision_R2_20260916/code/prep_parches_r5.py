import json, os, sys
import numpy as np, torch
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
CODE = os.path.join(SW, 'runs', 'revision_R2_20260916', 'code')
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
from config_train import TrainConfig
from dataset import get_val_transforms
import datos_pliegue_r3 as DP
OUT = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5', 'parches')
os.makedirs(OUT, exist_ok=True)
cfg = TrainConfig()
T = get_val_transforms(cfg)
dev, te, cop, folds, bl, is_a = DP.cargar(('geo', 'msg'))
ORIG = os.path.join(DP.CACHE, 'orig')
NIV = [f'n{l}_{k}' for l in range(4) for k in ('mmean', 'msd', 'rmean', 'rsd')]
IMG = ['img_mmean', 'img_msd', 'img_mpct', 'img_rmean', 'img_rsd', 'img_rpct']
sel_niv = DP.selector(bl, NIV)
sel_img = DP.selector(bl, IMG)
roots = {'train': cfg.train_root, 'val': cfg.val_root, 'test': os.path.join(cfg.data_root, 'test')}
print('raíces:', roots, flush=True)

def carga(split_rutas, pm_packed, nombre):
    N = len(split_rutas)
    img = np.zeros((N, 96, 96, 96), np.float16)
    ref = np.zeros((N, 96, 96, 96), np.uint8)
    for i, (sp, r) in enumerate(split_rutas):
        lab = r.replace('nodule_patches/', 'nodule_patch_masks/')
        d = T({'image': os.path.join(roots[sp], r), 'mask': os.path.join(roots[sp], lab)})
        img[i] = d['image'][0].numpy().astype(np.float16)
        m = d['mask'][0].numpy()
        assert set(np.unique(m)).issubset({0, 1}), (r, np.unique(m))
        ref[i] = m.astype(np.uint8)
        if i % 200 == 0:
            print(f'  {nombre} {i}/{N}', flush=True)
    pm = np.unpackbits(pm_packed, axis=1)[:, :96 ** 3].reshape(N, 96, 96, 96)
    return (img, ref, pm)
rt = {s: np.load(os.path.join(ORIG, f'{s}_ruta.npy'), allow_pickle=True).astype(str) for s in ('train', 'val', 'test')}
OPM = os.path.join(DP.CACHE, 'orig_pm')
for s in ('train', 'val', 'test'):
    assert (np.load(os.path.join(OPM, f'{s}_ruta.npy'), allow_pickle=True).astype(str) == rt[s]).all(), s
    d = np.abs(np.load(os.path.join(OPM, f'{s}_msg.npy')).astype(np.float64) - np.load(os.path.join(ORIG, f'{s}_msg.npy')).astype(np.float64)).max()
    print(f'  orig_pm vs orig, {s}: mismas filas, max|Δ msg| = {d:.2e}', flush=True)
    assert d < 0.0001
pmk = {s: np.load(os.path.join(OPM, f'{s}_predmask.npy')) for s in ('train', 'val', 'test')}
assert len(rt['train']) == dev['n_tr'] and len(rt['train']) + len(rt['val']) == len(dev['y']) and (len(rt['test']) == len(te['y']))
rd = [('train', r) for r in rt['train']] + [('val', r) for r in rt['val']]
img, ref, pm = carga(rd, np.concatenate([pmk['train'], pmk['val']]), 'dev')
np.save(os.path.join(OUT, 'dev_img.npy'), img)
np.save(os.path.join(OUT, 'dev_ref.npy'), ref)
np.save(os.path.join(OUT, 'dev_pm.npy'), pm)
np.save(os.path.join(OUT, 'dev_extra.npy'), np.hstack([sel_img(dev), dev['geo'].astype(np.float64)]))
np.save(os.path.join(OUT, 'dev_msgfull.npy'), sel_niv(dev))
img, ref, pm = carga([('test', r) for r in rt['test']], pmk['test'], 'test')
np.save(os.path.join(OUT, 'test_img.npy'), img)
np.save(os.path.join(OUT, 'test_ref.npy'), ref)
np.save(os.path.join(OUT, 'test_pm.npy'), pm)
np.save(os.path.join(OUT, 'test_extra.npy'), np.hstack([sel_img(te), te['geo'].astype(np.float64)]))
np.save(os.path.join(OUT, 'test_msgfull.npy'), sel_niv(te))
json.dump(dict(n_dev=int(len(dev['y'])), n_test=int(len(te['y'])), niv=NIV, img=IMG), open(os.path.join(OUT, 'info.json'), 'w'), indent=1)
print('PREP_LISTO', flush=True)
