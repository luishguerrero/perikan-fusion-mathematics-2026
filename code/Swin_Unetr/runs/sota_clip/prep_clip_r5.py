import ast, json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, torch, torch.nn.functional as F, nibabel as nib
from scipy.ndimage import rotate
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
from split_utils import manifest_rows, load_cache
torch.set_num_threads(1)
os.chdir(f'{SW}/runs')
DATA = f'{SW}/../LIDC_processed'
OUT = f'{SW}/runs/sota_clip/datos'
os.makedirs(OUT, exist_ok=True)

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

def uno(args):
    nom, image_path, esp, c = args
    v = np.asarray(nib.load(f'{DATA}/{nom}/{image_path}').dataobj).astype(np.float32)
    esp = np.asarray(ast.literal_eval(esp), float)
    c = np.asarray(ast.literal_eval(c), float)
    img = recorta(remuestrea(v, esp, 1.0), c * esp, 100)
    img = (np.clip(img, -1000, 500) + 1000.0) / 1500.0
    return planos(img)
SUT = {1: 'extremely subtle', 2: 'moderately subtle', 3: 'fairly subtle', 4: 'moderately obvious', 5: 'obvious'}
INT = {1: 'soft tissue', 2: 'fluid', 3: 'fat', 4: 'air'}
CAL = {1: 'popcorn calcification is present', 2: 'laminated calcification is present', 3: 'solid calcification is present', 4: 'non-central calcification is present', 5: 'central calcification is present', 6: 'no calcification is seen'}
SPH = {1: 'linear', 2: 'ovoid to linear', 3: 'ovoid', 4: 'ovoid to round', 5: 'round'}
MAR = {1: 'poorly defined', 2: 'nearly poorly defined', 3: 'moderately defined', 4: 'nearly sharp', 5: 'sharp'}
GRA = {1: 'no', 2: 'nearly no', 3: 'medium', 4: 'nearly marked', 5: 'marked'}
TEX = {1: 'non-solid ground-glass', 2: 'non-solid mixed', 3: 'part-solid', 4: 'solid mixed', 5: 'solid'}

def texto(r):
    try:
        q = {k: int(np.clip(np.round(r[k]), lo, hi)) for k, lo, hi in [('subtlety', 1, 5), ('internalStructure', 1, 4), ('calcification', 1, 6), ('sphericity', 1, 5), ('margin', 1, 5), ('lobulation', 1, 5), ('spiculation', 1, 5), ('texture', 1, 5)]}
    except (ValueError, TypeError):
        return 'Findings: pulmonary nodule on chest CT. Impression: A pulmonary nodule is seen, and its margin, lobulation, spiculation, shape, texture, internal structure and calcification were not rated by the radiologists.'
    return f"Findings: pulmonary nodule on chest CT. Impression: The nodule is {SUT[q['subtlety']]} with {MAR[q['margin']]} margins. It shows {GRA[q['lobulation']]} lobulation and {GRA[q['spiculation']]} spiculation. Its shape is {SPH[q['sphericity']]}, its texture is {TEX[q['texture']]}, its internal structure is {INT[q['internalStructure']]}, and {CAL[q['calcification']]}."
if __name__ == '__main__':
    P = load_cache(with_bn=False, cache_dir='bn_cache')
    C = load_cache(with_bn=False, cache_dir='bn_cache_noaug')
    tr = manifest_rows('train', C['pid_train'], manifest=f'{DATA}/train/manifests/patch_manifest_originals_only.csv')
    va = manifest_rows('val', C['pid_val'])
    te = manifest_rows('test', P['pid_test'])
    BIO = f'{SW}/runs/sota/biomarcadores'
    N0 = 1146
    bt, bv, bte = (pd.read_csv(f'{BIO}/{s}_bio.csv') for s in ('train', 'val', 'test'))
    bd = pd.concat([bt.iloc[:N0], bv], ignore_index=True)
    T = {}
    for parte, bloques, bio in (('dev', [('train', tr), ('val', va)], bd), ('test', [('test', te)], bte)):
        filas = [(nom, r.image_path, r.voxel_spacing_mm, r.centroid_in_patch) for nom, df in bloques for r in df.itertuples()]
        ids = pd.concat([df[['patient_id', 'nodule_id']] for _, df in bloques], ignore_index=True)
        assert (ids['patient_id'].astype(str).values == bio.patient_id.astype(str).values).all() and (ids['nodule_id'].astype(int).values == bio.nodule_id.astype(int).values).all()
        t0 = time.time()
        with Pool(24) as pool:
            X = np.stack(pool.map(uno, filas, chunksize=8))
        np.save(f'{OUT}/planos_{parte}.npy', X.astype(np.float16))
        T[parte] = [texto(r) for _, r in bio.iterrows()]
        print(parte, X.shape, f'{time.time() - t0:.0f}s', 'ejemplo:', T[parte][0], flush=True)
    y_dev = np.concatenate([np.asarray(C['y_train']), np.asarray(C['y_val'])])
    y_te = np.asarray(P['y_test'])
    json.dump(T, open(f'{OUT}/textos.json', 'w'), indent=0)
    np.savez(f'{OUT}/etiquetas.npz', y_dev=y_dev, y_te=y_te)
    print('PREP_CLIP_LISTO', flush=True)
