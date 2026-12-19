import argparse
import json
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
from split_utils import load_cache, cv_pool, official_folds, build_group_a_mask, manifest_rows, load_final_model_test_probs, env_provenance, SEED
OUT_DIR = os.path.join(_DIR, 'runs', 'baselines')
MASK_DIR = os.path.join(OUT_DIR, 'pred_masks')
FEAT_DIR = os.path.join(OUT_DIR, 'radiomics')
STAGE1_CKPT = os.path.join(_DIR, 'runs', 'stage1_lr_6e-4_hd_0.5_no_last', 'best_model.pt')
HU_MIN, HU_MAX = (-1000.0, 400.0)
SPLITS = ('train', 'val', 'test')

def compute_geo_hard_np(masks):
    B, D, H, W = masks.shape
    tv = float(D * H * W)
    eps = 1e-08
    gd = np.linspace(0.0, 1.0, D)[:, None, None] * np.ones((D, H, W))
    gh = np.linspace(0.0, 1.0, H)[None, :, None] * np.ones((D, H, W))
    gw = np.linspace(0.0, 1.0, W)[None, None, :] * np.ones((D, H, W))
    geo = np.zeros((B, 4), dtype=np.float64)
    for b in range(B):
        m = masks[b].astype(np.float64)
        n = m.sum()
        geo[b, 0] = n / tv
        if n < 3.0:
            continue
        ns = n + eps
        cd, ch, cw = ((m * gd).sum() / ns, (m * gh).sum() / ns, (m * gw).sum() / ns)
        pd_, ph_, pw_ = (gd - cd, gh - ch, gw - cw)
        cov = np.array([[(m * pd_ * pd_).sum() / ns, (m * pd_ * ph_).sum() / ns, (m * pd_ * pw_).sum() / ns], [(m * pd_ * ph_).sum() / ns, (m * ph_ * ph_).sum() / ns, (m * ph_ * pw_).sum() / ns], [(m * pd_ * pw_).sum() / ns, (m * ph_ * pw_).sum() / ns, (m * pw_ * pw_).sum() / ns]])
        ev = np.linalg.eigvalsh(cov)
        geo[b, 1] = np.clip(max(ev[0], eps) / (max(ev[1], eps) + eps), 0.0, 1.0)
        geo[b, 2] = np.clip(max(ev[0], eps) / (max(ev[2], eps) + eps), 0.0, 1.0)
        geo[b, 3] = np.tanh((m * pd_ * ph_ * pw_).sum() / ns ** 2)
    return geo

def stage_masks(args, C):
    import torch
    import torch.nn as nn
    import nibabel as nib
    from monai.networks.nets import SwinUNETR
    from config_train import TrainConfig
    os.makedirs(MASK_DIR, exist_ok=True)
    cfg = TrainConfig()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    class Enc(nn.Module):

        def __init__(self):
            super().__init__()
            try:
                self.s = SwinUNETR(in_channels=cfg.in_channels, out_channels=cfg.seg_classes, feature_size=cfg.feature_size, use_checkpoint=False)
            except TypeError:
                self.s = SwinUNETR(img_size=cfg.img_size, in_channels=cfg.in_channels, out_channels=cfg.seg_classes, feature_size=cfg.feature_size, use_checkpoint=False)

        @torch.no_grad()
        def forward(self, x):
            return self.s(x)
    model = Enc().to(device)
    ck = torch.load(STAGE1_CKPT, map_location='cpu', weights_only=False)
    sd = ck.get('model_state', ck.get('model_state_dict', ck))
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    nsd = {}
    for k, v in sd.items():
        nk = 's.' + k[len('swin_unetr.'):] if k.startswith('swin_unetr.') else k if k.startswith('s.') else f's.{k}'
        nsd[nk] = v
    miss = model.load_state_dict(nsd, strict=False).missing_keys
    print(f'  Etapa 1 cargada desde {os.path.relpath(STAGE1_CKPT, _DIR)}  missing={len(miss)}')
    model.eval()
    for split in SPLITS:
        out_npz = os.path.join(MASK_DIR, f'{split}_predmask.npz')
        if os.path.exists(out_npz) and (not args.force):
            print(f'  [{split}] máscaras ya existen -> se reutilizan')
            continue
        df = manifest_rows(split, C[f'pid_{split}'])
        n = len(df)
        packed = np.zeros((n, 96 * 96 * 96 // 8), dtype=np.uint8)
        t0 = time.time()
        bs = args.batch_size
        for i0 in range(0, n, bs):
            rows = df.iloc[i0:i0 + bs]
            imgs = []
            for _, r in rows.iterrows():
                a = nib.load(os.path.join(r['data_root'], r['image_path'])).get_fdata()
                a = (np.clip(a, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)
                imgs.append(a.astype(np.float32))
            x = torch.from_numpy(np.stack(imgs))[:, None].to(device)
            with torch.no_grad():
                lg = model(x)
            m = (lg.argmax(1) == 1).cpu().numpy().astype(bool)
            for j in range(len(rows)):
                packed[i0 + j] = np.packbits(m[j].reshape(-1))
            if i0 // bs % 50 == 0:
                el = time.time() - t0
                print(f'    [{split}] {i0 + len(rows)}/{n}  {el:.0f}s (ETA {el / max(i0 + len(rows), 1) * (n - i0 - len(rows)):.0f}s)', flush=True)
        np.savez_compressed(out_npz, packed=packed, shape=np.array([96, 96, 96]))
        print(f'  [{split}] máscaras guardadas ({n}) en {time.time() - t0:.0f}s', flush=True)
    print('\n  Guarda de integridad (geo recomputado vs runs/bn_cache):')
    for split in SPLITS:
        z = np.load(os.path.join(MASK_DIR, f'{split}_predmask.npz'))
        masks = np.unpackbits(z['packed'], axis=1).reshape(-1, 96, 96, 96).astype(bool)
        idx = np.arange(min(60, len(masks)))
        geo_new = compute_geo_hard_np(masks[idx])
        geo_ref = C[f'geo_{split}'][idx]
        dmax = float(np.abs(geo_new - geo_ref).max())
        v0 = float(np.abs(geo_new[:, 0] - geo_ref[:, 0]).max())
        print(f"    [{split}] n={len(idx)}  max|Δgeo|={dmax:.2e}  max|Δtamaño|={v0:.2e}  {('OK' if dmax < 0.001 else '*** DISCREPANCIA ***')}")
        if dmax >= 0.001:
            raise RuntimeError(f'Las máscaras predichas recomputadas no reproducen el geo cacheado ({split}, max|Δ|={dmax:.3e}). No son las máscaras que generaron los resultados publicados — no se sigue.')
_EXTRACTOR = None

def _get_extractor():
    global _EXTRACTOR
    if _EXTRACTOR is None:
        from radiomics import featureextractor
        import radiomics
        radiomics.logger.setLevel(60)
        settings = {'binWidth': 25, 'resampledPixelSpacing': [1.0, 1.0, 1.0], 'interpolator': 'sitkBSpline', 'label': 1, 'correctMask': True, 'geometryTolerance': 0.001, 'minimumROISize': 8}
        ex = featureextractor.RadiomicsFeatureExtractor(**settings)
        ex.disableAllFeatures()
        for c in ('shape', 'firstorder', 'glcm', 'glrlm'):
            ex.enableFeatureClassByName(c)
        _EXTRACTOR = ex
    return _EXTRACTOR

def _extract_one(job):
    import SimpleITK as sitk
    import nibabel as nib
    i, img_path, packed_bytes, spacing = job
    try:
        nii = nib.load(img_path)
        arr = np.asarray(nii.get_fdata(), dtype=np.float64)
        arr = np.clip(arr, HU_MIN, HU_MAX)
        sx, sy, sz = [float(v) for v in nii.header.get_zooms()[:3]]
        m = np.unpackbits(np.frombuffer(packed_bytes, dtype=np.uint8))
        m = m.reshape(96, 96, 96).astype(np.uint8)
        if m.sum() < 8:
            return (i, None, 'máscara predicha vacía o < 8 vóxeles')
        img = sitk.GetImageFromArray(arr)
        msk = sitk.GetImageFromArray(m)
        img.SetSpacing((sx, sy, sz))
        msk.SetSpacing((sx, sy, sz))
        res = _get_extractor().execute(img, msk)
        feats = {k: float(v) for k, v in res.items() if not k.startswith('diagnostics')}
        return (i, feats, None)
    except Exception as e:
        return (i, None, f'{type(e).__name__}: {e}')

def stage_feats(args, C):
    from multiprocessing import Pool
    os.makedirs(FEAT_DIR, exist_ok=True)
    for split in SPLITS:
        out_csv = os.path.join(FEAT_DIR, f'{split}_radiomics.csv')
        if os.path.exists(out_csv) and (not args.force):
            print(f'  [{split}] radiómicas ya existen -> se reutilizan')
            continue
        df = manifest_rows(split, C[f'pid_{split}'])
        z = np.load(os.path.join(MASK_DIR, f'{split}_predmask.npz'))
        packed = z['packed']
        import ast as _ast
        jobs = [(i, os.path.join(r['data_root'], r['image_path']), packed[i].tobytes(), _ast.literal_eval(str(r['voxel_spacing_mm']))) for i, (_, r) in enumerate(df.iterrows())]
        t0 = time.time()
        out, errors = ({}, {})
        with Pool(args.workers) as pool:
            for k, (i, feats, err) in enumerate(pool.imap_unordered(_extract_one, jobs, chunksize=4)):
                if feats is None:
                    errors[i] = err
                else:
                    out[i] = feats
                if (k + 1) % 250 == 0:
                    el = time.time() - t0
                    print(f'    [{split}] {k + 1}/{len(jobs)}  {el:.0f}s (ETA {el / (k + 1) * (len(jobs) - k - 1):.0f}s)  fallos={len(errors)}', flush=True)
        cols = sorted({c for f in out.values() for c in f})
        M = np.full((len(jobs), len(cols)), np.nan)
        for i, f in out.items():
            M[i] = [f.get(c, np.nan) for c in cols]
        fdf = pd.DataFrame(M, columns=cols)
        fdf.insert(0, 'patient_id', df['patient_id'].values)
        fdf.insert(1, 'nodule_id', df['nodule_id'].values)
        fdf.insert(2, 'y', C[f'y_{split}'])
        fdf.to_csv(out_csv, index=False)
        print(f'  [{split}] {len(cols)} features x {len(jobs)} parches en {time.time() - t0:.0f}s; fallos={len(errors)}', flush=True)
        if errors:
            with open(os.path.join(FEAT_DIR, f'{split}_errores.json'), 'w') as f:
                json.dump({str(k): v for k, v in errors.items()}, f, indent=2)
            print(f'    ejemplos de fallo: {list(errors.items())[:3]}')

def stage_fit(args, C):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import matthews_corrcoef
    from stats_paired import find_opt_thr, eval_metrics, bootstrap_ci
    prov = env_provenance()
    import radiomics
    prov['pyradiomics'] = radiomics.__version__
    feats = {s: pd.read_csv(os.path.join(FEAT_DIR, f'{s}_radiomics.csv')) for s in SPLITS}
    fcols = [c for c in feats['train'].columns if c not in ('patient_id', 'nodule_id', 'y')]
    X_dev = np.vstack([feats['train'][fcols].values, feats['val'][fcols].values])
    X_te = feats['test'][fcols].values
    geo_dev, y_dev, groups = cv_pool(C)
    y_te, pid_te = (C['y_test'], C['pid_test'])
    assert len(X_dev) == len(y_dev) and len(X_te) == len(y_te)
    nan_dev = int(np.isnan(X_dev).any(axis=1).sum())
    nan_te = int(np.isnan(X_te).any(axis=1).sum())
    print(f'  Radiómicas: {len(fcols)} features. Filas con NaN: dev={nan_dev}, test={nan_te}')
    folds = official_folds(y_dev, groups)
    is_group_a = build_group_a_mask('test', pid_te)
    grid = [dict(n_estimators=ne, max_depth=md, min_samples_leaf=ml, max_features=mf, class_weight=cw) for ne in (300, 800) for md in (None, 8, 16) for ml in (1, 5, 20) for mf in ('sqrt', 0.3) for cw in ('balanced', None)]

    def run_cv(params):
        oof = np.zeros(len(y_dev))
        thrs, tps = ([], [])
        for fi, (tr, vl) in enumerate(folds):
            med = np.nanmedian(X_dev[tr], axis=0)
            med = np.where(np.isnan(med), 0.0, med)

            def imp(A):
                A = A.copy()
                bad = np.isnan(A)
                A[bad] = np.take(med, np.where(bad)[1])
                return A
            clf = RandomForestClassifier(n_jobs=args.rf_jobs, random_state=SEED + fi, **params)
            clf.fit(imp(X_dev[tr]), y_dev[tr])
            p_vl = clf.predict_proba(imp(X_dev[vl]))[:, 1]
            oof[vl] = p_vl
            thrs.append(find_opt_thr(y_dev[vl], p_vl))
            tps.append(clf.predict_proba(imp(X_te))[:, 1])
        return dict(oof_probs=oof, fold_thrs=thrs, thr_honesto=float(np.mean(thrs)), test_probs=np.mean(np.stack(tps), axis=0))
    best = None
    t0 = time.time()
    for gi, params in enumerate(grid):
        r = run_cv(params)
        mcc = matthews_corrcoef(y_dev, (r['oof_probs'] >= 0.5).astype(int))
        if best is None or mcc > best['oof_mcc']:
            best = dict(params=params, oof_mcc=float(mcc), **r)
            print(f'    [{gi + 1:3d}/{len(grid)}] nuevo mejor CV-MCC={mcc:.4f}  {params}', flush=True)
    print(f'    rejilla completa ({len(grid)}) en {time.time() - t0:.0f}s')
    oof_m = eval_metrics(y_dev, best['oof_probs'])
    test_m = eval_metrics(y_te, best['test_probs'], best['thr_honesto'])
    print(f"  → HP por CV-MCC: {best['params']}")
    print(f"  → CV-MCC={best['oof_mcc']:.4f}  OOF F1={oof_m['f1']:.4f}")
    print(f"  → umbral honesto={best['thr_honesto']:.4f}")
    print(f"  → TEST F1={test_m['f1']:.4f} MCC={test_m['mcc']:.4f} AUC={test_m['auc']:.4f}", flush=True)
    from evaluacion_baseline import evaluar_y_guardar
    evaluar_y_guardar(nombre='A_radiomics_RF', test_probs=best['test_probs'], thr=best['thr_honesto'], y_te=y_te, is_group_a=is_group_a, descripcion=f'PyRadiomics {len(fcols)} descriptores (shape/firstorder/GLCM/GLRLM) dentro de la máscara PREDICHA por la Etapa 1, con resampling isotrópico 1 mm; clasificador Random Forest', cv_mcc=best['oof_mcc'], best_params={k: str(v) for k, v in best['params'].items()}, fold_thrs=best['fold_thrs'], oof_probs=best['oof_probs'], oof_metrics=oof_m, n_boot=args.n_boot, seed=SEED, extra=dict(n_features=len(fcols), feature_names=fcols, pyradiomics=prov.get('pyradiomics'), nan_dev=nan_dev, nan_test=nan_te))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all', choices=['all', 'masks', 'feats', 'fit'])
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--rf-jobs', type=int, default=8)
    ap.add_argument('--n-boot', type=int, default=5000)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    prov = env_provenance()
    print('=' * 78)
    print('TAREA 1 · BASELINE A — Radiómicas + Random Forest (estilo NoduleX)')
    print(f"  inicio={prov['started_at']}  semilla={SEED}")
    print('=' * 78, flush=True)
    C = load_cache(with_bn=False)
    if args.stage in ('all', 'masks'):
        print('\n── ETAPA masks ──────────────────────────────────────────────')
        stage_masks(args, C)
    if args.stage in ('all', 'feats'):
        print('\n── ETAPA feats ──────────────────────────────────────────────')
        stage_feats(args, C)
    if args.stage in ('all', 'fit'):
        print('\n── ETAPA fit ────────────────────────────────────────────────')
        stage_fit(args, C)
if __name__ == '__main__':
    main()
