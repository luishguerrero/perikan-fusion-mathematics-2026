import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
_DIR = os.path.dirname(os.path.abspath(__file__))
LIDC_ROOT = os.path.join(os.path.dirname(_DIR), 'LIDC_processed')
BN_CACHE = os.path.join(_DIR, 'runs', 'bn_cache')
N_SPLITS = 5
SEED = 42

def load_cache(cache_dir=BN_CACHE, with_bn=True, geo3_voxel=False):

    def L(f):
        return torch.load(os.path.join(cache_dir, f), weights_only=False)
    out = {}
    for name in ('train', 'val', 'test'):
        if with_bn:
            out[f'bn_{name}'] = L(f'{name}_bn.pt').float()
        out[f'geo_{name}'] = L(f'{name}_geo.pt').float().numpy().astype(np.float64)
        if geo3_voxel:
            from geo_options import geo3_voxel as _g3v
            out[f'geo_{name}'] = _g3v(out[f'geo_{name}'])
        out[f'y_{name}'] = L(f'{name}_y.pt').long().numpy()
        out[f'pid_{name}'] = np.load(os.path.join(cache_dir, f'{name}_pids.npy'), allow_pickle=True)
    return out

def cv_pool(C):
    geo = np.concatenate([C['geo_train'], C['geo_val']], axis=0)
    y = np.concatenate([C['y_train'], C['y_val']])
    groups = np.concatenate([C['pid_train'], C['pid_val']])
    return (geo, y, groups)

def official_folds(y, groups, n_splits=N_SPLITS, seed=SEED):
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dummy = np.zeros((len(y), 1))
    return list(skf.split(dummy, y, groups=groups))

def manifest_rows(split, pid_ref=None, lidc_root=LIDC_ROOT, manifest='patch_manifest.csv', keep=(1, 2, 4, 5)):
    data_root = os.path.join(lidc_root, split)
    df = pd.read_csv(os.path.join(data_root, manifest)) if os.path.isabs(manifest) else pd.read_csv(os.path.join(data_root, 'manifests', manifest))
    valid_rows = []
    for _, row in df.iterrows():
        img = os.path.join(data_root, row['image_path'])
        msk = os.path.join(data_root, row['label_path'])
        if os.path.exists(img) and os.path.exists(msk):
            valid_rows.append(row)
    df = pd.DataFrame(valid_rows).reset_index(drop=True)
    raw = df['malignancy_label'].astype(int)
    df_pos = df[raw.isin(list(keep)).values].reset_index(drop=True)
    df_pos['nodule_id'] = pd.to_numeric(df_pos['nodule_id'], errors='coerce')
    df_pos['data_root'] = data_root
    df_pos['split'] = split
    if pid_ref is not None:
        if len(df_pos) != len(pid_ref):
            raise RuntimeError(f'{split}: longitud {len(df_pos)} != cache {len(pid_ref)}')
        if not np.array_equal(df_pos['patient_id'].values, np.asarray(pid_ref)):
            raise RuntimeError(f'{split}: orden de patient_id NO coincide con el cache')
    return df_pos

def build_group_a_mask(split, pid_ref, lidc_root=LIDC_ROOT):
    data_root = os.path.join(lidc_root, split)
    df = pd.read_csv(os.path.join(data_root, 'manifests', 'patch_manifest.csv'))
    valid_rows = []
    for _, row in df.iterrows():
        img = os.path.join(data_root, row['image_path'])
        msk = os.path.join(data_root, row['label_path'])
        if os.path.exists(img) and os.path.exists(msk):
            valid_rows.append(row)
    df = pd.DataFrame(valid_rows).reset_index(drop=True)
    raw = df['malignancy_label'].astype(int)
    has_nodule = raw.isin([1, 2, 4, 5]).values
    df_pos = df[has_nodule].reset_index(drop=True)
    df_pos['nodule_id'] = pd.to_numeric(df_pos['nodule_id'], errors='coerce')
    nod = pd.read_csv(os.path.join(data_root, 'manifests', 'nodule_manifest.csv'))
    nod_key = nod[['patient_id', 'instance_id', 'consensus_method']].rename(columns={'instance_id': 'nodule_id'})
    nod_key['nodule_id'] = nod_key['nodule_id'].astype(int)
    merged = df_pos.merge(nod_key, on=['patient_id', 'nodule_id'], how='left')
    n_missing = int(merged['consensus_method'].isna().sum())
    if n_missing:
        raise RuntimeError(f'{split}: {n_missing} nódulos sin match en nodule_manifest.csv')
    if len(merged) != len(pid_ref):
        raise RuntimeError(f'{split}: longitud {len(merged)} != cache {len(pid_ref)}')
    if not np.array_equal(merged['patient_id'].values, np.asarray(pid_ref)):
        raise RuntimeError(f'{split}: orden de patient_id NO coincide con bn_cache — no se puede confiar en la máscara de grupo')
    return merged['consensus_method'].values == 'majority'
POOLING_DIR = os.path.join(_DIR, 'runs', 'pooling_optuna')

def load_final_model_test_probs(source='factorial'):
    import json
    if source == 'factorial':
        bj = json.load(open(os.path.join(POOLING_DIR, 'MHA-4h', 'best.json')))
        z = np.load(os.path.join(POOLING_DIR, 'MHA-4h', 'best_probs.npz'))
        return dict(name='MHA-4h+KAN (final, tab:factorial)', y_te=z['y_te'].astype(int), p_te=z['test_probs'].astype(np.float64), thr=float(np.mean(bj['fold_thrs'])), fold_thrs=list(bj['fold_thrs']))
    if source == 'restart':
        d = os.path.join(_DIR, 'runs', 'ablation_no_volume')
        bj = json.load(open(os.path.join(d, 'con_volumen_result.json')))
        z = np.load(os.path.join(d, 'con_volumen_probs.npz'))
        return dict(name='MHA-4h+KAN (rearranque pareado)', y_te=z['y_te'].astype(int), p_te=z['test_probs'].astype(np.float64), thr=float(bj['thr_honesto']), fold_thrs=list(bj['fold_thrs']))
    raise ValueError(source)

def env_provenance():
    import sys, sklearn, scipy, datetime
    prov = dict(started_at=datetime.datetime.now().isoformat(timespec='seconds'), seed=SEED, n_splits=N_SPLITS, python=sys.version.split()[0], numpy=np.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__, pandas=pd.__version__)
    try:
        prov['torch'] = torch.__version__
    except Exception:
        pass
    return prov
