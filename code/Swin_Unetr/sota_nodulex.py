import argparse
import ast
import glob
import json
import os
import sys
import time
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
from sklearn.metrics import matthews_corrcoef
from split_utils import load_cache, cv_pool, official_folds, build_group_a_mask, manifest_rows, env_provenance, SEED
from stats_paired import find_opt_thr, eval_metrics
OUT_DIR = os.path.join(_DIR, 'runs', 'sota')
CACHE_DIR = os.path.join(OUT_DIR, 'slice_cache')
BASE_DIR = os.path.join(_DIR, 'runs', 'baselines')
FEAT_DIR = os.path.join(BASE_DIR, 'radiomics')
SPLITS = ('train', 'val', 'test')
PATCH = 96
N_SLICES = 5
ROI_ORIG = 47
N_SEEDS = 10
MAX_EPOCHS = 150
PATIENCE = 25
BATCH = 64
GRID = [dict(opt=o, hu=h, aug=a, roi=r) for o in ('adadelta', 'adam1e-4', 'adam3e-4', 'adam1e-3') for h in ('p400', 'n4096') for a in (False, True) for r in (ROI_ORIG, PATCH)]
HU_WINDOWS = {'p400': (-1000.0, 400.0), 'n4096': (-1000.0, 4096.0)}
NAME_A1 = 'SOTA_NoduleX_CNN47'
NAME_A2 = 'SOTA_NoduleX_CNN47_RF'
NAME_A2F = 'SOTA_NoduleX_CNN47_RF_fiel'
CENTER = 'referencia'

def _suf():
    return '' if CENTER == 'referencia' else '_pred'

def cfg_tag(c):
    return f"{c['opt']}_{c['hu']}_aug{int(c['aug'])}_roi{c['roi']}"

def stage_cache(C, force=False):
    import nibabel as nib
    os.makedirs(CACHE_DIR, exist_ok=True)
    half = N_SLICES // 2
    suf = _suf()
    for split in SPLITS:
        px = os.path.join(CACHE_DIR, f'{split}_5sl{suf}.i16.npy')
        pc = os.path.join(CACHE_DIR, f'{split}_centers{suf}.npy')
        df = manifest_rows(split, C[f'pid_{split}'])
        n = len(df)
        if os.path.exists(px) and os.path.exists(pc) and (not force):
            mm = np.load(px, mmap_mode='r')
            if mm.shape == (n, N_SLICES, PATCH, PATCH):
                print(f'  [{split}] caché ya existe ({n} nódulos)')
                continue
        pred = None
        if CENTER == 'predicha':
            z = np.load(os.path.join(BASE_DIR, 'pred_masks', f'{split}_predmask.npz'))
            pred = np.unpackbits(z['packed'], axis=1).reshape(-1, PATCH, PATCH, PATCH).astype(bool)
            if len(pred) != n:
                raise RuntimeError(f'{split}: {len(pred)} máscaras predichas != {n} filas')
            print(f'  [{split}] centrado en la máscara PREDICHA por la Etapa 1 ({int((pred.reshape(n, -1).sum(1) == 0).sum())} vacías -> centro geométrico)')
        arr = np.lib.format.open_memmap(px, mode='w+', dtype=np.int16, shape=(n, N_SLICES, PATCH, PATCH))
        cen = np.zeros((n, 3), dtype=np.int16)
        chk = []
        t0 = time.time()
        for i, (_, r) in enumerate(df.iterrows()):
            img = nib.load(os.path.join(r['data_root'], r['image_path'])).get_fdata()
            if pred is not None:
                idx = np.argwhere(pred[i])
            else:
                msk = nib.load(os.path.join(r['data_root'], r['label_path'])).get_fdata()
                idx = np.argwhere(msk > 0)
            if len(idx):
                cz, cy, cx = np.rint(idx.mean(0)).astype(int)
            else:
                cz = cy = cx = PATCH // 2
            man = ast.literal_eval(str(r['centroid_in_patch']))
            if len(man) == 3 and pred is None:
                chk.append((int(man[0]), int(cz)))
            cz = int(np.clip(cz, half, PATCH - half - 1))
            cy = int(np.clip(cy, 0, PATCH - 1))
            cx = int(np.clip(cx, 0, PATCH - 1))
            cen[i] = (cz, cy, cx)
            arr[i] = np.rint(img[cz - half:cz + half + 1]).astype(np.int16)
            if (i + 1) % 500 == 0:
                el = time.time() - t0
                print(f'    [{split}] {i + 1}/{n}  {el:.0f}s (ETA {el / (i + 1) * (n - i - 1):.0f}s)', flush=True)
        arr.flush()
        del arr
        np.save(pc, cen)
        if not chk:
            print(f'  [{split}] {n} nódulos en {time.time() - t0:.0f}s', flush=True)
            continue
        chk = np.asarray(chk)
        d = np.abs(chk[:, 0] - chk[:, 1])
        print(f"  [{split}] {n} nódulos en {time.time() - t0:.0f}s  |  guarda: z(manifiesto) vs z(centro de masa) en las {len(chk)} filas con centroide anotado -> max|Δ|={d.max()}  media|Δ|={d.mean():.3f}  {('OK' if d.max() <= 1 else '*** REVISAR ***')}", flush=True)
        if d.max() > 1:
            raise RuntimeError(f'{split}: el centro de masa de la máscara no reproduce el `centroid_in_patch` del manifiesto (max|Δ|={d.max()} cortes). El recorte de cinco cortes no estaría centrado donde el resto del estudio asume — no se sigue.')

def load_slices(device=None):
    import torch
    xs, cs = ({}, {})
    suf = _suf()
    for s in SPLITS:
        a = np.load(os.path.join(CACHE_DIR, f'{s}_5sl{suf}.i16.npy'))
        c = np.load(os.path.join(CACHE_DIR, f'{s}_centers{suf}.npy'))
        t = torch.from_numpy(a)
        xs[s] = t.to(device) if device is not None else t
        cs[s] = torch.from_numpy(c.astype(np.int64))
    tot = sum((v.numel() * 2 for v in xs.values())) / 1000000.0
    print(f"  cortes cargados: {tot:.0f} MB{('' if device is None else f' en {device}')}")
    return (xs, cs)

def build_cnn47(roi=ROI_ORIG, in_ch=N_SLICES, n_classes=2):
    import torch.nn as nn

    def sp(n, k, s):
        return (n - k) // s + 1
    n = roi
    n = sp(n, 2, 2)
    n = sp(n, 2, 2)
    n = sp(n, 2, 1)
    n = sp(n, 2, 1)
    flat = 300 * n * n
    return nn.Sequential(nn.Conv2d(in_ch, 40, 5, padding='same'), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2), nn.Conv2d(40, 80, 5, padding='same'), nn.ReLU(inplace=True), nn.Conv2d(80, 80, 5, padding='same'), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2), nn.Dropout(0.25), nn.Conv2d(80, 100, 3, padding='same'), nn.MaxPool2d(2, 1), nn.ReLU(inplace=True), nn.Dropout(0.25), nn.Conv2d(100, 200, 3, padding='same'), nn.MaxPool2d(2, 1), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Conv2d(200, 500, 3, padding='same'), nn.ReLU(inplace=True), nn.Dropout(0.25), nn.Conv2d(500, 300, 3, padding='same'), nn.Flatten(), nn.Linear(flat, 500), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(500, 200), nn.ReLU(inplace=True), nn.Linear(200, n_classes))

def make_model(cfg, device, seed):
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return build_cnn47(roi=cfg['roi']).to(device)

def penultimate(model, x):
    for m in list(model)[:-1]:
        x = m(x)
    return x

def crop_roi(raw, cen, roi):
    import torch
    if roi >= PATCH:
        return raw.float()
    h = roi // 2
    cy = cen[:, 1].clamp(h, PATCH - roi + h)
    cx = cen[:, 2].clamp(h, PATCH - roi + h)
    oy = (cy - h).view(-1, 1) + torch.arange(roi, device=raw.device).view(1, -1)
    ox = (cx - h).view(-1, 1) + torch.arange(roi, device=raw.device).view(1, -1)
    b = torch.arange(len(raw), device=raw.device).view(-1, 1, 1)
    out = raw[b, :, oy.unsqueeze(2), ox.unsqueeze(1)]
    return out.permute(0, 3, 1, 2).float().contiguous()

def window(x, hu, scale=None):
    lo, hi = HU_WINDOWS[hu]
    x = (x.clamp(lo, hi) - lo) / (hi - lo)
    return x if scale is None else x / scale

def augment(x, gen):
    import torch
    import torch.nn.functional as F
    B = x.shape[0]
    ang = (torch.rand(B, generator=gen, device=x.device) * 2 - 1) * np.pi
    tx = (torch.rand(B, generator=gen, device=x.device) * 2 - 1) * 0.25 * 2
    ty = (torch.rand(B, generator=gen, device=x.device) * 2 - 1) * 0.25 * 2
    c, s = (torch.cos(ang), torch.sin(ang))
    th = torch.zeros(B, 2, 3, device=x.device)
    th[:, 0, 0], th[:, 0, 1], th[:, 0, 2] = (c, -s, tx)
    th[:, 1, 0], th[:, 1, 1], th[:, 1, 2] = (s, c, ty)
    grid = F.affine_grid(th, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=False)

def make_opt(model, cfg):
    import torch
    if cfg['opt'] == 'adadelta':
        return torch.optim.Adadelta(model.parameters(), lr=1.0, rho=0.95, eps=1e-07)
    lr = {'adam1e-4': 0.0001, 'adam3e-4': 0.0003, 'adam1e-3': 0.001}[cfg['opt']]
    return torch.optim.Adam(model.parameters(), lr=lr)

def predict(model, X, cen, cfg, scale, device, feats=False, batch=256):
    import torch
    model.eval()
    ps, fs = ([], [])
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = window(crop_roi(X[i:i + batch], cen[i:i + batch].to(device), cfg['roi']), cfg['hu'], scale)
            if feats:
                f = penultimate(model, x)
                fs.append(f.float().cpu().numpy())
                lg = list(model)[-1](f)
            else:
                lg = model(x)
            ps.append(torch.softmax(lg.float(), 1)[:, 1].cpu().numpy())
    p = np.concatenate(ps)
    return (p, np.concatenate(fs)) if feats else p

def train_one(cfg, X_tr, c_tr, y_tr, X_vl, c_vl, y_vl, device, seed, verbose=False):
    import torch
    import torch.nn as nn
    model = make_model(cfg, device, seed)
    opt = make_opt(model, cfg)
    crit = nn.CrossEntropyLoss()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    gcpu = torch.Generator()
    gcpu.manual_seed(seed)
    lo, hi = HU_WINDOWS[cfg['hu']]
    scale = float((X_tr.float().clamp(lo, hi) - lo).max() / (hi - lo))
    scale = scale if scale > 0 else None
    y_tr_t = torch.from_numpy(np.asarray(y_tr)).long().to(device)
    n = len(y_tr)
    best_mcc, best_state, bad = (-2.0, None, 0)
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n, generator=gcpu).to(device)
        for i in range(0, n - BATCH + 1, BATCH):
            ix = perm[i:i + BATCH]
            x = window(crop_roi(X_tr[ix], c_tr[ix].to(device), cfg['roi']), cfg['hu'], scale)
            if cfg['aug']:
                x = augment(x, gen)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y_tr_t[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
        p_vl = predict(model, X_vl, c_vl, cfg, scale, device)
        pr = (p_vl >= 0.5).astype(int)
        mcc = matthews_corrcoef(y_vl, pr) if len(set(pr.tolist())) > 1 else 0.0
        if mcc > best_mcc:
            best_mcc, bad = (mcc, 0)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if verbose:
            print(f'      ep{ep:3d} val_MCC={mcc:.4f} (best {best_mcc:.4f}, bad {bad})', flush=True)
        if bad >= PATIENCE:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return (model, best_mcc, scale, ep)

def run_cv(cfg, XD, cD, y_dev, folds, XT, cT, device, seed=SEED, verbose=False):
    import torch
    cD, cT = (cD.to(device), cT.to(device))
    oof = np.zeros(len(y_dev))
    thrs, tps = ([], [])
    fdev, fte = ([], [])
    for fi, (tr, vl) in enumerate(folds):
        t0 = time.time()
        itr = torch.from_numpy(tr).to(device)
        ivl = torch.from_numpy(vl).to(device)
        model, bm, scale, eps = train_one(cfg, XD[itr], cD[itr], y_dev[tr], XD[ivl], cD[ivl], y_dev[vl], device, seed * 100 + fi, verbose=verbose)
        p_vl = predict(model, XD[ivl], cD[ivl], cfg, scale, device)
        oof[vl] = p_vl
        thrs.append(find_opt_thr(y_dev[vl], p_vl))
        _, f_dev = predict(model, XD, cD, cfg, scale, device, feats=True)
        p_te, f_te = predict(model, XT, cT, cfg, scale, device, feats=True)
        tps.append(p_te)
        fdev.append(f_dev)
        fte.append(f_te)
        print(f'      fold{fi + 1}/5 val_MCC={bm:.4f} thr={thrs[-1]:.3f} ep={eps} ({time.time() - t0:.0f}s)', flush=True)
        del model
        torch.cuda.empty_cache()
    return dict(oof_probs=oof, fold_thrs=thrs, thr_honesto=float(np.mean(thrs)), test_probs=np.mean(np.stack(tps), axis=0), feats_dev=np.stack(fdev).astype(np.float32), feats_test=np.stack(fte).astype(np.float32))

def parse_idx(spec, n):
    if not spec:
        return list(range(n))
    out = []
    for part in spec.split(','):
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [i for i in out if 0 <= i < n]

def stage_fit(args, C):
    import torch
    device = torch.device(args.device)
    XS, CS = load_slices(device)
    XD = torch.cat([XS['train'], XS['val']], 0)
    cD = torch.cat([CS['train'], CS['val']], 0)
    _, y_dev, groups = cv_pool(C)
    folds = official_folds(y_dev, groups)
    for gi in parse_idx(args.grid_idx, len(GRID)):
        cfg = GRID[gi]
        out = os.path.join(OUT_DIR, f'cfg{gi:02d}_{cfg_tag(cfg)}{_suf()}.npz')
        if os.path.exists(out) and (not args.force):
            print(f'  [config {gi}] {cfg_tag(cfg)} ya existe -> se reutiliza')
            continue
        print(f'\n  [config {gi}/{len(GRID) - 1}] {cfg_tag(cfg)}', flush=True)
        t0 = time.time()
        r = run_cv(cfg, XD, cD, y_dev, folds, XS['test'], CS['test'], device, verbose=args.verbose)
        mcc = matthews_corrcoef(y_dev, (r['oof_probs'] >= 0.5).astype(int))
        print(f'    -> CV-MCC(OOF)={mcc:.4f}  ({time.time() - t0:.0f}s)', flush=True)
        np.savez_compressed(out, oof_probs=r['oof_probs'], test_probs=r['test_probs'], fold_thrs=np.array(r['fold_thrs']), thr_honesto=r['thr_honesto'], oof_mcc=mcc, feats_dev=r['feats_dev'], feats_test=r['feats_test'], cfg=json.dumps(cfg), grid_idx=gi)

def mejor_config(verbose=True):
    suf = _suf()
    cfgs = [p for p in sorted(glob.glob(os.path.join(OUT_DIR, 'cfg*.npz'))) if p.endswith('_pred.npz') == (suf == '_pred')]
    if not cfgs:
        raise SystemExit('No hay configuraciones evaluadas (etapa fit).')
    best, tabla = (None, [])
    for p in cfgs:
        z = np.load(p, allow_pickle=True)
        c = json.loads(str(z['cfg']))
        m = float(z['oof_mcc'])
        tabla.append(dict(cfg=cfg_tag(c), grid_idx=int(z['grid_idx']), cv_mcc=m))
        if best is None or m > best['oof_mcc']:
            best = dict(path=p, cfg=c, oof_mcc=m, grid_idx=int(z['grid_idx']))
    tabla = pd.DataFrame(tabla).sort_values('cv_mcc', ascending=False)
    if verbose:
        print(f'  configuraciones evaluadas: {len(cfgs)} de {len(GRID)}')
        print(tabla.head(10).to_string(index=False))
        print(f"  -> gana {cfg_tag(best['cfg'])} con CV-MCC={best['oof_mcc']:.4f}")
    return (best, tabla, len(cfgs))

def stage_collect(args, C):
    from evaluacion_baseline import evaluar_y_guardar
    _, y_dev, _ = cv_pool(C)
    y_te, pid_te = (C['y_test'], C['pid_test'])
    is_a = build_group_a_mask('test', pid_te)
    best, tabla, n_cfg = mejor_config()
    tabla.to_csv(os.path.join(OUT_DIR, f'busqueda_cnn47{_suf()}.csv'), index=False, float_format='%.6f')
    z = np.load(best['path'], allow_pickle=True)
    nombre = NAME_A1 + ('_centroPredicho' if CENTER == 'predicha' else '')
    extra_desc = '' if CENTER == 'referencia' else ' — CONTROL: ROI centrado en la máscara PREDICHA por la Etapa 1, no en la anotación de los radiólogos'
    oof_m = eval_metrics(y_dev, z['oof_probs'])
    thr = float(z['thr_honesto'])
    test_m = eval_metrics(y_te, z['test_probs'], thr)
    print(f'  umbral honesto={thr:.4f}')
    print(f"  TEST F1={test_m['f1']:.4f} MCC={test_m['mcc']:.4f} AUC={test_m['auc']:.4f}", flush=True)
    evaluar_y_guardar(nombre=nombre, test_probs=z['test_probs'], thr=thr, y_te=y_te, is_group_a=is_a, descripcion='A1 · NoduleX-CNN sola (Causey et al. 2018). CNN 2D multicanal CNN47 replicada de la Figura 5 del original: cinco cortes contiguos como canales, ROI 47x47 px centrado en el centroide de consenso, softmax de la propia red' + extra_desc, cv_mcc=best['oof_mcc'], best_params={k: str(v) for k, v in best['cfg'].items()}, fold_thrs=list(z['fold_thrs']), oof_probs=z['oof_probs'], oof_metrics=oof_m, n_boot=args.n_boot, seed=SEED, out_dir=OUT_DIR, extra=dict(arquitectura='NoduleX CNN47 (Figura 5)', search_budget=n_cfg, search_space=[cfg_tag(c) for c in GRID], max_epochs=MAX_EPOCHS, patience=PATIENCE, batch=BATCH, n_slices=N_SLICES, roi=int(best['cfg']['roi']), centrado=CENTER, publicado_auc={'S1vS45': 0.974, 'S12vS45': 0.938}))
    if CENTER != 'referencia':
        return
    with open(os.path.join(OUT_DIR, 'best_cfg_cnn47.json'), 'w') as f:
        json.dump(dict(cfg=best['cfg'], grid_idx=best['grid_idx'], oof_mcc=best['oof_mcc'], thr_honesto=thr, search_budget=n_cfg, path=os.path.basename(best['path'])), f, indent=2)

def cargar_radiomics():
    f = {s: pd.read_csv(os.path.join(FEAT_DIR, f'{s}_radiomics.csv')) for s in SPLITS}
    cols = [c for c in f['train'].columns if c not in ('patient_id', 'nodule_id', 'y')]
    Xd = np.vstack([f['train'][cols].values, f['val'][cols].values])
    Xt = f['test'][cols].values
    return (Xd, Xt, cols)
RF_GRID = [dict(n_estimators=ne, max_depth=md, min_samples_leaf=ml, max_features=mf, class_weight=cw) for ne in (300, 800) for md in (None, 8, 16) for ml in (1, 5, 20) for mf in ('sqrt', 0.3) for cw in ('balanced', None)]
RF_FIEL = dict(n_estimators=1000, max_depth=None, min_samples_leaf=1, max_features='sqrt', class_weight=None)

def rf_cv(params, Fd, Ft, Xrad_d, Xrad_t, y_dev, folds, n_jobs=8, seed=SEED):
    from sklearn.ensemble import RandomForestClassifier
    oof = np.zeros(len(y_dev))
    thrs, tps = ([], [])
    for fi, (tr, vl) in enumerate(folds):
        Xd = np.hstack([Fd[fi], Xrad_d])
        Xt = np.hstack([Ft[fi], Xrad_t])
        med = np.nanmedian(Xd[tr], axis=0)
        med = np.where(np.isnan(med), 0.0, med)

        def imp(A):
            A = A.copy()
            bad = np.isnan(A)
            if bad.any():
                A[bad] = np.take(med, np.where(bad)[1])
            return A
        clf = RandomForestClassifier(n_jobs=n_jobs, random_state=seed + fi, **params)
        clf.fit(imp(Xd[tr]), y_dev[tr])
        p_vl = clf.predict_proba(imp(Xd[vl]))[:, 1]
        oof[vl] = p_vl
        thrs.append(find_opt_thr(y_dev[vl], p_vl))
        tps.append(clf.predict_proba(imp(Xt))[:, 1])
    return dict(oof_probs=oof, fold_thrs=thrs, thr_honesto=float(np.mean(thrs)), test_probs=np.mean(np.stack(tps), axis=0))

def stage_rf(args, C):
    from evaluacion_baseline import evaluar_y_guardar
    _, y_dev, groups = cv_pool(C)
    folds = official_folds(y_dev, groups)
    y_te, pid_te = (C['y_test'], C['pid_test'])
    is_a = build_group_a_mask('test', pid_te)
    bj = json.load(open(os.path.join(OUT_DIR, 'best_cfg_cnn47.json')))
    z = np.load(os.path.join(OUT_DIR, bj['path']), allow_pickle=True)
    Fd, Ft = (z['feats_dev'].astype(np.float64), z['feats_test'].astype(np.float64))
    Xrad_d, Xrad_t, rcols = cargar_radiomics()
    print(f'  features CNN: {Fd.shape[2]} x 5 folds   radiómicas: {len(rcols)}   total por fold: {Fd.shape[2] + len(rcols)}')
    corridas = []
    best = None
    t0 = time.time()
    for gi, params in enumerate(RF_GRID):
        r = rf_cv(params, Fd, Ft, Xrad_d, Xrad_t, y_dev, folds, args.rf_jobs)
        mcc = matthews_corrcoef(y_dev, (r['oof_probs'] >= 0.5).astype(int))
        if best is None or mcc > best['oof_mcc']:
            best = dict(params=params, oof_mcc=float(mcc), **r)
            print(f'    [{gi + 1:3d}/{len(RF_GRID)}] nuevo mejor CV-MCC={mcc:.4f}  {params}', flush=True)
    print(f'    rejilla RF completa ({len(RF_GRID)}) en {time.time() - t0:.0f}s')
    corridas.append((NAME_A2, best, len(RF_GRID), 'A2 · NoduleX completo (CNN47 + radiómicas + Random Forest). Hiperparámetros del RF elegidos por CV-MCC sobre la misma rejilla de 72 configuraciones que recibió el baseline de radiómicas+RF del manuscrito'))
    r = rf_cv(RF_FIEL, Fd, Ft, Xrad_d, Xrad_t, y_dev, folds, args.rf_jobs)
    mcc = matthews_corrcoef(y_dev, (r['oof_probs'] >= 0.5).astype(int))
    print(f'    A2-fiel (ntrees=1000, resto por defecto): CV-MCC={mcc:.4f}')
    corridas.append((NAME_A2F, dict(params=RF_FIEL, oof_mcc=float(mcc), **r), 1, 'A2-fiel · NoduleX completo con los ajustes exactos del original (randomForest de R, ntrees=1000, resto por defecto); sin búsqueda de hiperparámetros'))
    for nombre, b, budget, desc in corridas:
        oof_m = eval_metrics(y_dev, b['oof_probs'])
        tm = eval_metrics(y_te, b['test_probs'], b['thr_honesto'])
        print(f"  [{nombre}] CV-MCC={b['oof_mcc']:.4f} thr={b['thr_honesto']:.4f} TEST F1={tm['f1']:.4f} MCC={tm['mcc']:.4f} AUC={tm['auc']:.4f}", flush=True)
        evaluar_y_guardar(nombre=nombre, test_probs=b['test_probs'], thr=b['thr_honesto'], y_te=y_te, is_group_a=is_a, descripcion=desc, cv_mcc=b['oof_mcc'], best_params={k: str(v) for k, v in b['params'].items()}, fold_thrs=b['fold_thrs'], oof_probs=b['oof_probs'], oof_metrics=oof_m, n_boot=args.n_boot, seed=SEED, out_dir=OUT_DIR, extra=dict(search_budget=budget, n_features_cnn=int(Fd.shape[2]), n_features_radiomics=len(rcols), cnn_cfg=cfg_tag(bj['cfg']), search_budget_cnn=bj['search_budget'], publicado_auc={'S1vS45': 0.993, 'S12vS45': 0.943}))
        with open(os.path.join(OUT_DIR, f'best_hp_{nombre}.json'), 'w') as f:
            json.dump(dict(params={k: str(v) for k, v in b['params'].items()}, oof_mcc=b['oof_mcc'], thr_honesto=b['thr_honesto'], search_budget=budget), f, indent=2)

def stage_seeds(args, C):
    import torch
    device = torch.device(args.device)
    XS, CS = load_slices(device)
    XD = torch.cat([XS['train'], XS['val']], 0)
    cD = torch.cat([CS['train'], CS['val']], 0)
    _, y_dev, groups = cv_pool(C)
    folds = official_folds(y_dev, groups)
    y_te = C['y_test']
    is_a = build_group_a_mask('test', C['pid_test'])
    bj = json.load(open(os.path.join(OUT_DIR, 'best_cfg_cnn47.json')))
    cfg = bj['cfg']
    rf_hp = {}
    for nm in (NAME_A2, NAME_A2F):
        p = os.path.join(OUT_DIR, f'best_hp_{nm}.json')
        if os.path.exists(p):
            rf_hp[nm] = json.load(open(p))['params']
    Xrad_d, Xrad_t, _ = cargar_radiomics()

    def _b(v):
        return None if v in ('None', None) else v

    def cast(p):
        return dict(n_estimators=int(p['n_estimators']), max_depth=int(p['max_depth']) if _b(p['max_depth']) else None, min_samples_leaf=int(p['min_samples_leaf']), max_features=float(p['max_features']) if str(p['max_features']).replace('.', '').isdigit() else p['max_features'], class_weight=_b(p['class_weight']))
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    suf = '' if args.seed_start == 0 and args.n_seeds >= N_SEEDS else f'_s{args.seed_start}'
    res = {NAME_A1: [], **{k: [] for k in rf_hp}}
    for s in seeds:
        t0 = time.time()
        r = run_cv(cfg, XD, cD, y_dev, folds, XS['test'], CS['test'], device, seed=s)
        r['thr'] = r['thr_honesto']
        r['oof_mcc'] = float(matthews_corrcoef(y_dev, (r['oof_probs'] >= 0.5).astype(int)))
        res[NAME_A1].append(r)
        print(f"    [A1] semilla {s:2d} CV-MCC={r['oof_mcc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        for nm, p in rf_hp.items():
            rr = rf_cv(cast(p), r['feats_dev'].astype(np.float64), r['feats_test'].astype(np.float64), Xrad_d, Xrad_t, y_dev, folds, args.rf_jobs, seed=SEED + s)
            rr['thr'] = rr['thr_honesto']
            rr['oof_mcc'] = float(matthews_corrcoef(y_dev, (rr['oof_probs'] >= 0.5).astype(int)))
            res[nm].append(rr)
            print(f"    [{nm}] semilla {s:2d} CV-MCC={rr['oof_mcc']:.4f}", flush=True)
        for nm, lst in res.items():
            if lst:
                guardar_perseed(nm, lst, y_te, is_a, seeds=seeds[:len(lst)], sufijo=suf)

def guardar_perseed(nombre, res, y_te, is_a, seeds=None, sufijo=''):
    os.makedirs(OUT_DIR, exist_ok=True)
    if seeds is None:
        seeds = list(range(len(res)))
    np.savez(os.path.join(OUT_DIR, f'perseed_{nombre}{sufijo}.npz'), test_probs=np.stack([r['test_probs'] for r in res]), thrs=np.array([r['thr'] for r in res]), oof_mcc=np.array([r['oof_mcc'] for r in res]), seeds=np.array(seeds), y_te=y_te, is_group_a=is_a)
    filas = []
    masks = {'grupo_A': is_a, 'test_completo': np.ones(len(y_te), bool), 'grupo_B': ~is_a}
    for s, r in zip(seeds, res):
        for sub, m in masks.items():
            filas.append(dict(metodo=nombre, seed=s, subset=sub, cv_mcc=r['oof_mcc'], thr=r['thr'], **eval_metrics(y_te[m], r['test_probs'][m], r['thr'])))
    d = pd.DataFrame(filas)
    d.to_csv(os.path.join(OUT_DIR, f'perseed_{nombre}{sufijo}.csv'), index=False, float_format='%.6f')
    ga = d[d.subset == 'grupo_A']
    print(f"      -> {nombre}: grupo_A F1={ga['f1'].mean():.4f}±{ga['f1'].std(ddof=1):.4f}  CV-MCC={d['cv_mcc'].mean():.4f}±{d['cv_mcc'].std(ddof=1):.4f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='fit', choices=['cache', 'fit', 'collect', 'rf', 'seeds', 'export'])
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--grid-idx', default=None, help="subconjunto de la rejilla, p.ej. '0-15' o '0,3,7'")
    ap.add_argument('--n-boot', type=int, default=5000)
    ap.add_argument('--n-seeds', type=int, default=N_SEEDS)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--rf-jobs', type=int, default=8)
    ap.add_argument('--center', default='referencia', choices=['referencia', 'predicha'], help='dónde se centra el ROI: máscara de consenso de los radiólogos (por defecto) o máscara predicha por la Etapa 1')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    global CENTER
    CENTER = args.center
    os.makedirs(OUT_DIR, exist_ok=True)
    prov = env_provenance()
    print('=' * 84)
    print(f'TAREA A — réplica NoduleX (Causey et al. 2018)   etapa: {args.stage}')
    print(f"  inicio={prov['started_at']}  semilla={SEED}  device={args.device}")
    print(f'  presupuesto de búsqueda declarado: {len(GRID)} configuraciones CNN')
    print(f'  centrado del ROI: máscara {CENTER}')
    print('=' * 84, flush=True)
    C = load_cache(with_bn=False)
    if args.stage == 'cache':
        stage_cache(C, force=args.force)
    elif args.stage == 'fit':
        stage_fit(args, C)
    elif args.stage == 'collect':
        stage_collect(args, C)
    elif args.stage == 'rf':
        stage_rf(args, C)
    elif args.stage == 'seeds':
        stage_seeds(args, C)
    else:
        from sota_export import main as export_main
        export_main(args)
if __name__ == '__main__':
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    main()
