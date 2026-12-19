import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument('--etapa', required=True, choices=['control', 'ctfm', 'radiomica', 'predice'])
ap.add_argument('--n', type=int, default=24)
ap.add_argument('--hilos', type=int, default=12)
ap.add_argument('--workers', type=int, default=16)
ap.add_argument('--rf-jobs', type=int, default=16)
a = ap.parse_args()
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
R2 = os.path.join(SW, 'runs', 'revision_R2_20260916')
S20 = os.path.join(R2, 'S20_R5')
sys.path.insert(0, os.path.join(R2, 'code'))
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
PRE = os.path.join(S20, 'luna25', 'prep')
OUTL = os.path.join(S20, 'reenvio', 'luna25')
os.makedirs(OUTL, exist_ok=True)
PT = os.path.join(SW, 'runs', 'pretrained_R3')
BASE = os.path.join(SW, 'runs', 'baselines')
HU_MIN, HU_MAX = (-1000.0, 400.0)

def ctfm_modelo(hilos):
    import torch
    from monai.networks.nets.segresnet_ds import SegResEncoder
    from safetensors.torch import load_file
    torch.set_num_threads(hilos)

    def limpia(sd, prefijos=('module.', 'trunk.', 'model.', 'backbone.')):
        out = {}
        for k, v in sd.items():
            for p in prefijos:
                if k.startswith(p):
                    k = k[len(p):]
            out[k] = v
        return out
    m = SegResEncoder(spatial_dims=3, in_channels=1, init_filters=32, blocks_down=(1, 2, 2, 4, 4))
    sd = limpia(load_file(os.path.join(PT, 'ctfm_model.safetensors')))
    tgt = m.state_dict()
    ok = {k: v for k, v in sd.items() if k in tgt and v.shape == tgt[k].shape}
    assert len(ok) == len(tgt), 'CT-FM: faltan tensores'
    m.load_state_dict(ok, strict=True)
    return m.eval()

def ctfm_region(ct, v, M):
    import torch, torch.nn.functional as F
    with torch.no_grad():
        v2 = np.clip((np.asarray(v, np.float32) + 1024.0) / 3072.0, 0, 1).astype(np.float32)
        feats = ct(torch.from_numpy(v2)[None, None])
        mt = torch.from_numpy(np.asarray(M, np.float32))[None, None]
        out = []
        for f in feats:
            f = f.float()
            mk = F.adaptive_max_pool3d(mt, f.shape[2:])
            ring = (F.max_pool3d(mk, 3, 1, 1) - mk).clamp(min=0)
            for r in (mk, ring):
                den = r.sum(dim=(2, 3, 4)).clamp(min=1.0)
                mu = (f * r).sum(dim=(2, 3, 4)) / den
                out += [mu, ((f * f * r).sum(dim=(2, 3, 4)) / den - mu * mu).clamp(min=0).sqrt()]
        return torch.cat(out, 1).flatten().numpy()
_EX = None

def extractor():
    global _EX
    if _EX is None:
        from radiomics import featureextractor
        import radiomics
        radiomics.logger.setLevel(60)
        ex = featureextractor.RadiomicsFeatureExtractor(binWidth=25, resampledPixelSpacing=[1.0, 1.0, 1.0], interpolator='sitkBSpline', label=1, correctMask=True, geometryTolerance=0.001, minimumROISize=8)
        ex.disableAllFeatures()
        for c in ('shape', 'firstorder', 'glcm', 'glrlm'):
            ex.enableFeatureClassByName(c)
        _EX = ex
    return _EX

def radiomica_una(job):
    import SimpleITK as sitk
    i, arr, m, sxyz = job
    try:
        if m.sum() < 8:
            return (i, None, 'máscara predicha vacía o < 8 vóxeles')
        arr = np.clip(np.asarray(arr, np.float64), HU_MIN, HU_MAX)
        img = sitk.GetImageFromArray(arr)
        msk = sitk.GetImageFromArray(np.asarray(m, np.uint8))
        img.SetSpacing(tuple((float(x) for x in sxyz)))
        msk.SetSpacing(tuple((float(x) for x in sxyz)))
        res = extractor().execute(img, msk)
        return (i, {k: float(v) for k, v in res.items() if not k.startswith('diagnostics')}, None)
    except Exception as e:
        return (i, None, f'{type(e).__name__}: {e}')

def radiomica_luna(i):
    HU = np.load(os.path.join(PRE, 'hu.i16.npy'), mmap_mode='r')
    PM = np.load(os.path.join(PRE, 'pm.u8.npy'), mmap_mode='r')
    return radiomica_una((i, np.array(HU[i]), np.array(PM[i]), ESPXYZ[i]))
COLS = [c for c in pd.read_csv(os.path.join(BASE, 'radiomics', 'train_radiomics.csv'), nrows=1).columns if c not in ('patient_id', 'nodule_id', 'y')]
FIL = pd.read_csv(os.path.join(PRE, 'filas.csv'))
N = len(FIL)
ESPXYZ = FIL[['esp_x', 'esp_y', 'esp_z']].values.astype(float)
if a.etapa == 'control':
    import nibabel as nib, datos_pliegue_r3 as DP
    from config_train import TrainConfig
    root = os.path.join(TrainConfig().data_root, 'test')
    rt = np.load(os.path.join(DP.CACHE, 'orig', 'test_ruta.npy'), allow_pickle=True).astype(str)[:a.n]
    tp = np.load(os.path.join(S20, 'parches', 'test_pm.npy'), mmap_mode='r')
    Xte = np.load(os.path.join(PT, 'emb_region_ctfm.npz'))['X_te']
    ct = ctfm_modelo(a.hilos)
    t0 = time.time()
    dc = []
    for i, r in enumerate(rt):
        v = nib.load(os.path.join(root, r)).get_fdata().astype(np.float32)
        e = ctfm_region(ct, v, np.array(tp[i]))
        dc.append(np.abs(e - Xte[i]).max() / (np.abs(Xte[i]).max() + 1e-12))
    print(f'CT-FM regional, {a.n} parches de test de LIDC: max |Δ| relativo {max(dc):.2e} ({(time.time() - t0) / a.n:.1f} s/parche)', flush=True)
    TRc = pd.read_csv(os.path.join(BASE, 'radiomics', 'test_radiomics.csv'))
    pk = np.load(os.path.join(BASE, 'pred_masks', 'test_predmask.npz'))['packed']
    from split_utils import manifest_rows
    man = manifest_rows('test', TRc['patient_id'].values)
    assert (man['nodule_id'].astype(str).values == TRc['nodule_id'].astype(str).values).all()
    dr = []
    t0 = time.time()
    for i in range(min(a.n, 8)):
        nii = nib.load(os.path.join(man['data_root'].iloc[i], man['image_path'].iloc[i]))
        v = np.rint(nii.get_fdata()).astype(np.int16)
        m = np.unpackbits(pk[i]).reshape(96, 96, 96).astype(np.uint8)
        sx, sy, sz = [float(x) for x in nii.header.get_zooms()[:3]]
        _, f, err = radiomica_una((i, v, m, (sx, sy, sz)))
        assert f is not None, err
        a1 = np.array([f[c] for c in COLS])
        a0 = TRc[COLS].values[i].astype(float)
        dr.append(np.nanmax(np.abs(a1 - a0) / (np.abs(a0) + 1e-09)))
        e = np.array(json.loads(man['voxel_spacing_mm'].iloc[i]))[::-1]
        assert np.allclose(e, (sx, sy, sz), atol=0.0001), ('espaciado del manifiesto invertido != cabecera', e, (sx, sy, sz))
    print(f'radiómica, {len(dr)} parches de test de LIDC: max |Δ| relativo por parche {np.round(dr, 6).tolist()} ({(time.time() - t0) / len(dr):.1f} s/parche) · manifiesto (z,y,x) invertido == cabecera: sí', flush=True)
    print('CONTROL_LISTO', flush=True)
elif a.etapa == 'ctfm':
    HU = np.load(os.path.join(PRE, 'hu.i16.npy'), mmap_mode='r')
    PM = np.load(os.path.join(PRE, 'pm.u8.npy'), mmap_mode='r')
    assert len(HU) == len(PM) == N
    ct = ctfm_modelo(a.hilos)
    E = None
    t0 = time.time()
    for i in range(N):
        e = ctfm_region(ct, np.array(HU[i]).astype(np.float32), np.array(PM[i]))
        if E is None:
            E = np.zeros((N, len(e)), np.float32)
        E[i] = e
        if i % 250 == 0:
            print(f'  CT-FM {i}/{N} ({time.time() - t0:.0f} s)', flush=True)
    assert np.isfinite(E).all()
    np.save(os.path.join(OUTL, 'ctfm_region.npy'), E)
    print(f'CTFM_LUNA25_LISTO {E.shape} ({(time.time() - t0) / 60:.0f} min)', flush=True)
elif a.etapa == 'radiomica':
    from multiprocessing import Pool
    t0 = time.time()
    out, err = ({}, {})
    with Pool(a.workers) as pool:
        for k, (i, f, e) in enumerate(pool.imap_unordered(radiomica_luna, range(N), chunksize=4)):
            if f is None:
                err[i] = e
            else:
                out[i] = f
            if (k + 1) % 250 == 0:
                print(f'  radiómica {k + 1}/{N} ({time.time() - t0:.0f} s) fallos={len(err)}', flush=True)
    M = np.full((N, len(COLS)), np.nan)
    for i, f in out.items():
        M[i] = [f.get(c, np.nan) for c in COLS]
    D = pd.DataFrame(M, columns=COLS)
    D.insert(0, 'NoduleID', FIL['NoduleID'].values)
    D.to_csv(os.path.join(OUTL, 'radiomica.csv'), index=False)
    json.dump({str(k): v for k, v in err.items()}, open(os.path.join(OUTL, 'radiomica_errores.json'), 'w'), indent=1)
    print(f'RADIOMICA_LUNA25_LISTA {M.shape} fallos={len(err)} ({(time.time() - t0) / 60:.0f} min)', flush=True)
else:
    sys.argv = [sys.argv[0], '--metodo', 'nodulex', '--rf-jobs', str(a.rf_jobs), '--seeds', '0,1,2,3,4']
    src = open(os.path.join(R2, 'code', 'sota_pliegue_r3.py'), encoding='utf-8').read()
    exec(compile(src.split('# ─────────────────────────────────────────────────────────────────────────────────────────────── NoduleX')[0], 'sota_pliegue_defs', 'exec'))
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    z = np.load(os.path.join(PT, 'emb_region_ctfm.npz'))
    X, Xt = (z['X_dev'], z['X_te'])
    assert (z['y_dev'].astype(int) == y_dev).all()
    XL = np.load(os.path.join(OUTL, 'ctfm_region.npy')).astype(np.float64)
    assert XL.shape == (N, X.shape[1])

    def oof_de(c):
        o = np.zeros(len(y_dev))
        mods = []
        for trn, vl in folds:
            sc = StandardScaler().fit(X[trn])
            lr = LogisticRegression(C=c, max_iter=5000, class_weight='balanced').fit(sc.transform(X[trn]), y_dev[trn])
            o[vl] = lr.predict_proba(sc.transform(X[vl]))[:, 1]
            mods.append((sc, lr))
        return (o, mods)
    sel = {c: matthews_corrcoef(y_dev, (oof_de(c)[0] >= 0.5).astype(int)) for c in (0.0001, 0.001, 0.01, 0.1, 1.0)}
    cbest = max(sel, key=sel.get)
    o_ct, mods = oof_de(cbest)
    p_ct = np.mean([lr.predict_proba(sc.transform(XL))[:, 1] for sc, lr in mods], 0)
    t_ct = np.mean([lr.predict_proba(sc.transform(Xt))[:, 1] for sc, lr in mods], 0)
    print(f'sonda CT-FM: C = {cbest}; LUNA25 predicho (media {p_ct.mean():.3f})', flush=True)
    Rd, Rt, Rc = radiomicas()
    hpA = json.load(open(os.path.join(BASE, 'eval_A_radiomics_RF.json')))['best_params']
    RL = pd.read_csv(os.path.join(OUTL, 'radiomica.csv'))
    assert (RL['NoduleID'].values == FIL['NoduleID'].values).all()
    XR = RL[COLS].values.astype(np.float64)
    ref = np.load(os.path.join(DP.S19, 'sota', 'A_radiomics_RF.npz'))
    PR = []
    t0 = time.time()
    for s in (0, 1, 2, 3, 4):
        oof = np.zeros(len(y_dev))
        tps, pls = ([], [])
        for fi, (tr, vl) in enumerate(folds):
            Xtr = np.vstack([Rd[tr], Rc[fi]])
            ytr = np.concatenate([y_dev[tr], y_cop[fi]])
            imp = imputador(Xtr)
            clf = RandomForestClassifier(**cast_rf(hpA), n_jobs=a.rf_jobs, random_state=s * 100 + fi).fit(imp(Xtr), ytr)
            oof[vl] = clf.predict_proba(imp(Rd[vl]))[:, 1]
            tps.append(clf.predict_proba(imp(Rt))[:, 1])
            pls.append(clf.predict_proba(imp(XR))[:, 1])
        j = int(np.where(ref['seeds'] == s)[0][0])
        dt_, do_ = (np.abs(np.mean(tps, 0) - ref['test_probs'][j]).max(), np.abs(oof - ref['oof_probs'][j]).max())
        print(f'  radiómica s{s}: control test max|Δp| {dt_:.1e} · OOF max|Δp| {do_:.1e} ({time.time() - t0:.0f} s)', flush=True)
        assert dt_ < 1e-09 and do_ < 1e-09, 'el reentrenamiento no reproduce A_radiomics_RF'
        PR.append(np.mean(pls, 0))
    np.savez(os.path.join(OUTL, 'fuentes_pred.npz'), NoduleID=FIL['NoduleID'].values.astype(str), ctfm=p_ct, ctfm_oof=o_ct, ctfm_test=t_ct, radiomica=np.array(PR), semillas=np.array([0, 1, 2, 3, 4]), c_ctfm=cbest)
    print('FUENTES_LUNA25_LISTAS', flush=True)
