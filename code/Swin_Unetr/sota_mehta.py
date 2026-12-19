import argparse
import glob
import json
import os
import re
import sys
import time
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
from sklearn.metrics import matthews_corrcoef
from split_utils import load_cache, cv_pool, official_folds, build_group_a_mask, manifest_rows, env_provenance, SEED, LIDC_ROOT
from stats_paired import find_opt_thr, eval_metrics
OUT_DIR = os.path.join(_DIR, 'runs', 'sota')
BIO_DIR = os.path.join(OUT_DIR, 'biomarcadores')
CACHE_DIR = os.path.join(_DIR, 'runs', 'baselines', 'patch_cache')
SPLITS = ('train', 'val', 'test')
CLUSTER_TOL = 5.0
BIOMARCADORES = ('subtlety', 'internalStructure', 'calcification', 'sphericity', 'margin', 'lobulation', 'spiculation', 'texture')
VOLUMETRICAS = ('diameter', 'surface_area', 'volume')
CNN_SHAPE = (16, 32, 32)
MAX_EPOCHS = 100
PATIENCE = 20
BATCH = 32
N_SEEDS = 10
HU_MIN, HU_MAX = (-1000.0, 400.0)
NAME = {'C1_lr': 'SOTA_Mehta_biomarcadores_LR', 'C1_rf': 'SOTA_Mehta_biomarcadores_RF', 'C2_cnn': 'SOTA_Mehta_CNN3D', 'C2_rf': 'SOTA_Mehta_CNN3D_RF', 'C3': 'SOTA_Mehta_CNN3D_bio_RF', 'C4': 'SOTA_Mehta_CNN3D_vol_RF', 'C5': 'SOTA_Mehta_CNN3D_bio_vol_RF'}
PUBLICADO = {'C1_lr': 0.9165, 'C1_rf': 0.9339, 'C2_cnn': 0.7894, 'C2_rf': 0.7927, 'C3': 0.8652, 'C4': 0.8194, 'C5': 0.8659}

def _parse_parent(image_path):
    m = re.search('(LIDC-IDRI-\\d+)_nodule_(\\d+)', str(image_path))
    if not m:
        raise RuntimeError(f'no se puede identificar el nódulo padre en {image_path}')
    return (m.group(1), int(m.group(2)))

def stage_bio(args, C):
    import pylidc as pl
    os.makedirs(BIO_DIR, exist_ok=True)
    need = {}
    filas = {}
    for split in SPLITS:
        df = manifest_rows(split, C[f'pid_{split}'])
        pares = [_parse_parent(p) for p in df['image_path']]
        filas[split] = pares
        for pid, nid in pares:
            need.setdefault(pid, set()).add(nid)
    print(f'  nódulos padre distintos: {sum((len(v) for v in need.values()))} en {len(need)} pacientes')
    nod = []
    for split in SPLITS:
        p = os.path.join(LIDC_ROOT, split, 'manifests', 'nodule_manifest.csv')
        nod.append(pd.read_csv(p))
    nod = pd.concat(nod, ignore_index=True)
    ref = {}
    for _, r in nod.iterrows():
        ref[r['patient_id'], int(r['instance_id'])] = sorted(json.loads(str(r['scores']).replace("'", '"')))
    cache = os.path.join(BIO_DIR, 'bio_por_nodulo.csv')
    if os.path.exists(cache) and (not args.force):
        tabla = pd.read_csv(cache)
        print(f'  tabla de biomarcadores ya existe ({len(tabla)} nódulos)')
    else:
        regs, fallos = ([], [])
        t0 = time.time()
        for k, (pid, nids) in enumerate(sorted(need.items())):
            scan = pl.query(pl.Scan).filter(pl.Scan.patient_id == pid).first()
            if scan is None:
                fallos.append((pid, None, 'paciente no está en la BD de pylidc'))
                continue
            clusters = scan.cluster_annotations(tol=CLUSTER_TOL, verbose=False)
            for nid in sorted(nids):
                idx = nid - 1
                if idx >= len(clusters):
                    fallos.append((pid, nid, f'instance_id {nid} > {len(clusters)} clusters'))
                    continue
                cl = clusters[idx]
                esperado = ref.get((pid, nid))
                obtenido = sorted((int(a.malignancy) for a in cl))
                if esperado is not None and esperado != obtenido:
                    fallos.append((pid, nid, f'scores {obtenido} != manifiesto {esperado}'))
                    continue
                fila = dict(patient_id=pid, nodule_id=nid, n_anotaciones=len(cl))
                for b in BIOMARCADORES:
                    fila[b] = float(np.median([getattr(a, b) for a in cl]))
                for v in VOLUMETRICAS:
                    fila[v] = float(np.median([getattr(a, v) for a in cl]))
                regs.append(fila)
            if (k + 1) % 100 == 0:
                el = time.time() - t0
                print(f'    {k + 1}/{len(need)} pacientes  {el:.0f}s (ETA {el / (k + 1) * (len(need) - k - 1):.0f}s)  fallos={len(fallos)}', flush=True)
        tabla = pd.DataFrame(regs)
        tabla.to_csv(cache, index=False, float_format='%.6f')
        print(f'  {len(tabla)} nódulos con biomarcadores en {time.time() - t0:.0f}s; fallos={len(fallos)}')
        if fallos:
            pd.DataFrame(fallos, columns=['patient_id', 'nodule_id', 'motivo']).to_csv(os.path.join(BIO_DIR, 'fallos_emparejamiento.csv'), index=False)
            for f in fallos[:5]:
                print(f'      {f}')
    key = {(r['patient_id'], int(r['nodule_id'])): i for i, r in tabla.iterrows()}
    COLS = list(BIOMARCADORES) + list(VOLUMETRICAS)
    for split in SPLITS:
        M = np.full((len(filas[split]), len(COLS)), np.nan)
        miss = 0
        for i, (pid, nid) in enumerate(filas[split]):
            j = key.get((pid, nid))
            if j is None:
                miss += 1
                continue
            M[i] = tabla.loc[j, COLS].values
        out = pd.DataFrame(M, columns=COLS)
        out.insert(0, 'patient_id', [p for p, _ in filas[split]])
        out.insert(1, 'nodule_id', [n for _, n in filas[split]])
        out.insert(2, 'y', C[f'y_{split}'])
        out.to_csv(os.path.join(BIO_DIR, f'{split}_bio.csv'), index=False, float_format='%.6f')
        pct = 100.0 * (1 - miss / max(len(out), 1))
        print(f'  [{split}] {len(out)} filas, {miss} sin biomarcadores ({pct:.1f}% cubiertas)')
        if miss / max(len(out), 1) > 0.02:
            raise RuntimeError(f'{split}: {miss} filas sin biomarcadores (>2%). El emparejamiento con pylidc no es fiable — no se sigue.')

def cargar_bio():
    f = {s: pd.read_csv(os.path.join(BIO_DIR, f'{s}_bio.csv')) for s in SPLITS}
    bio = list(BIOMARCADORES)
    vol = list(VOLUMETRICAS)
    Bd = np.vstack([f['train'][bio].values, f['val'][bio].values])
    Bt = f['test'][bio].values
    Vd = np.vstack([f['train'][vol].values, f['val'][vol].values])
    Vt = f['test'][vol].values
    return (Bd, Bt, Vd, Vt)

def build_malignet(in_ch=1, n_classes=2):
    import torch.nn as nn

    def blk(ci, co):
        return [nn.Conv3d(ci, co, 3, padding=1), nn.ReLU(inplace=True), nn.Conv3d(co, co, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool3d(2, 2)]
    capas = blk(in_ch, 32) + blk(32, 64) + blk(64, 128) + blk(128, 256)
    D, H, W = CNN_SHAPE
    for _ in range(4):
        D, H, W = (max(D // 2, 1), max(H // 2, 1), max(W // 2, 1))
    m = nn.Sequential(*capas, nn.Conv3d(256, 512, 3, padding=1), nn.ReLU(inplace=True), nn.Flatten(), nn.Linear(512 * D * H * W, 1024), nn.ReLU(inplace=True), nn.Linear(1024, 64), nn.ReLU(inplace=True), nn.Linear(64, n_classes))
    for mod in m.modules():
        if isinstance(mod, (nn.Conv3d, nn.Linear)):
            nn.init.xavier_uniform_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
    return m
MASK_DIR = os.path.join(_DIR, 'runs', 'baselines', 'pred_masks')

def cargar_parches(device, roi='bbox', margen=0.25):
    import torch
    import torch.nn.functional as F
    xs = {}
    for s in SPLITS:
        a = np.load(os.path.join(CACHE_DIR, f'{s}_x.f16.npy'))
        n = len(a)
        if roi == 'full':
            t = torch.from_numpy(a).float().unsqueeze(1)
            out = [F.interpolate(t[i:i + 256].to(device), size=CNN_SHAPE, mode='trilinear', align_corners=False) for i in range(0, n, 256)]
            xs[s] = torch.cat(out)
            continue
        if roi == 'bbox':
            z = np.load(os.path.join(MASK_DIR, f'{s}_predmask.npz'))
            pm = np.unpackbits(z['packed'], axis=1).reshape(-1, 96, 96, 96).astype(bool)
        buf = torch.empty((n, 1) + CNN_SHAPE, device=device)
        for i in range(n):
            lo = np.array([24, 24, 24])
            hi = np.array([72, 72, 72])
            if roi == 'bbox':
                idx = np.argwhere(pm[i])
                if len(idx) >= 8:
                    lo, hi = (idx.min(0), idx.max(0) + 1)
                    ext = np.maximum((hi - lo) * margen, 2.0)
                    lo = np.maximum(np.floor(lo - ext).astype(int), 0)
                    hi = np.minimum(np.ceil(hi + ext).astype(int), 96)
            sub = torch.from_numpy(np.asarray(a[i, lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], dtype=np.float32))[None, None].to(device)
            buf[i] = F.interpolate(sub, size=CNN_SHAPE, mode='trilinear', align_corners=False)[0]
        xs[s] = buf
    print(f'  parches roi={roi} reescalados a {CNN_SHAPE}: {sum((v.numel() * 4 for v in xs.values())) / 1000000000.0:.2f} GB en {device}')
    return xs

def penultimate(model, x):
    for m in list(model)[:-1]:
        x = m(x)
    return x

def predict(model, X, device, feats=False, batch=256):
    import torch
    model.eval()
    ps, fs = ([], [])
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = X[i:i + batch]
            if feats:
                f = penultimate(model, x)
                fs.append(f.float().cpu().numpy())
                lg = list(model)[-1](f)
            else:
                lg = model(x)
            ps.append(torch.softmax(lg.float(), 1)[:, 1].cpu().numpy())
    p = np.concatenate(ps)
    return (p, np.concatenate(fs)) if feats else p

def train_one(X_tr, y_tr, X_vl, y_vl, device, lr, wd, seed, verbose=False):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = build_malignet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator()
    g.manual_seed(seed)
    y_t = torch.from_numpy(np.asarray(y_tr)).long().to(device)
    n = len(y_tr)
    best, state, bad = (-2.0, None, 0)
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n, generator=g).to(device)
        for i in range(0, n - BATCH + 1, BATCH):
            ix = perm[i:i + BATCH]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(X_tr[ix]), y_t[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
        p = predict(model, X_vl, device)
        pr = (p >= 0.5).astype(int)
        mcc = matthews_corrcoef(y_vl, pr) if len(set(pr.tolist())) > 1 else 0.0
        if mcc > best:
            best, bad = (mcc, 0)
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if verbose:
            print(f'      ep{ep:3d} val_MCC={mcc:.4f} (best {best:.4f})', flush=True)
        if bad >= PATIENCE:
            break
    if state is not None:
        model.load_state_dict(state)
    return (model, best, ep)

def run_cv_cnn(XD, y_dev, folds, XT, device, lr, wd, seed=SEED):
    import torch
    oof = np.zeros(len(y_dev))
    thrs, tps, fdev, fte = ([], [], [], [])
    for fi, (tr, vl) in enumerate(folds):
        t0 = time.time()
        itr = torch.from_numpy(tr).to(device)
        ivl = torch.from_numpy(vl).to(device)
        model, bm, eps = train_one(XD[itr], y_dev[tr], XD[ivl], y_dev[vl], device, lr, wd, seed * 100 + fi)
        p_vl = predict(model, XD[ivl], device)
        oof[vl] = p_vl
        thrs.append(find_opt_thr(y_dev[vl], p_vl))
        _, f_dev = predict(model, XD, device, feats=True)
        p_te, f_te = predict(model, XT, device, feats=True)
        tps.append(p_te)
        fdev.append(f_dev)
        fte.append(f_te)
        print(f'      fold{fi + 1}/5 val_MCC={bm:.4f} thr={thrs[-1]:.3f} ep={eps} ({time.time() - t0:.0f}s)', flush=True)
        del model
        torch.cuda.empty_cache()
    return dict(oof_probs=oof, fold_thrs=thrs, thr_honesto=float(np.mean(thrs)), test_probs=np.mean(np.stack(tps), axis=0), feats_dev=np.stack(fdev).astype(np.float32), feats_test=np.stack(fte).astype(np.float32))
CNN_GRID = [dict(lr=lr, wd=wd, roi=roi) for roi in ('bbox', 'c48', 'full') for lr in (0.0001, 0.0003, 0.001) for wd in (0.0001,)]

def stage_cnn(args, C):
    import torch
    device = torch.device(args.device)
    _, y_dev, groups = cv_pool(C)
    folds = official_folds(y_dev, groups)
    cargados = None
    for gi, hp in enumerate(CNN_GRID):
        out = os.path.join(OUT_DIR, f'mehta_cnn_cfg{gi}.npz')
        if os.path.exists(out) and (not args.force):
            print(f'  [cfg {gi}] ya existe -> se reutiliza')
            continue
        if cargados != hp['roi']:
            xs = cargar_parches(device, roi=hp['roi'])
            XD = torch.cat([xs['train'], xs['val']], 0)
            cargados = hp['roi']
        print(f"\n  [cfg {gi}/{len(CNN_GRID) - 1}] roi={hp['roi']} lr={hp['lr']:.0e} wd={hp['wd']:.0e}", flush=True)
        t0 = time.time()
        r = run_cv_cnn(XD, y_dev, folds, xs['test'], device, hp['lr'], hp['wd'])
        mcc = matthews_corrcoef(y_dev, (r['oof_probs'] >= 0.5).astype(int))
        print(f'    -> CV-MCC(OOF)={mcc:.4f}  ({time.time() - t0:.0f}s)', flush=True)
        np.savez_compressed(out, oof_probs=r['oof_probs'], test_probs=r['test_probs'], fold_thrs=np.array(r['fold_thrs']), thr_honesto=r['thr_honesto'], oof_mcc=mcc, feats_dev=r['feats_dev'], feats_test=r['feats_test'], lr=hp['lr'], wd=hp['wd'], roi=hp['roi'], grid_idx=gi)

def mejor_cnn():
    cfgs = sorted(glob.glob(os.path.join(OUT_DIR, 'mehta_cnn_cfg*.npz')))
    if not cfgs:
        raise SystemExit('No hay CNN de Mehta entrenada (etapa cnn).')
    best = None
    for p in cfgs:
        z = np.load(p)
        m = float(z['oof_mcc'])
        roi = str(z['roi']) if 'roi' in z else 'full'
        print(f"    {os.path.basename(p)}  roi={roi} lr={float(z['lr']):.0e}  CV-MCC={m:.4f}")
        if best is None or m > best['oof_mcc']:
            best = dict(path=p, oof_mcc=m, lr=float(z['lr']), wd=float(z['wd']), roi=roi)
    print(f"  -> gana roi={best['roi']} lr={best['lr']:.0e} con CV-MCC={best['oof_mcc']:.4f}")
    return (best, len(cfgs))
RF_GRID = [dict(n_estimators=ne, max_depth=md, min_samples_leaf=ml, max_features=mf, class_weight=cw) for ne in (300, 800) for md in (None, 8, 16) for ml in (1, 5, 20) for mf in ('sqrt', 0.3) for cw in ('balanced', None)]
LR_GRID = [dict(C=c, class_weight=cw) for c in (0.01, 0.1, 1.0, 10.0, 100.0) for cw in ('balanced', None)]

def sk_cv(kind, params, Xd, Xt, y_dev, folds, escalar, seed=SEED, n_jobs=8):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    oof = np.zeros(len(y_dev))
    thrs, tps = ([], [])
    for fi, (tr, vl) in enumerate(folds):
        A, B, T = (Xd[tr], Xd[vl], Xt)
        med = np.nanmedian(A, axis=0)
        med = np.where(np.isnan(med), 0.0, med)

        def imp(Z):
            Z = Z.copy()
            bad = np.isnan(Z)
            if bad.any():
                Z[bad] = np.take(med, np.where(bad)[1])
            return Z
        A, B, T = (imp(A), imp(B), imp(T))
        if escalar:
            sc = StandardScaler().fit(A)
            A, B, T = (sc.transform(A), sc.transform(B), sc.transform(T))
        if kind == 'lr':
            clf = LogisticRegression(C=params['C'], class_weight=params['class_weight'], max_iter=5000, random_state=seed + fi)
        else:
            clf = RandomForestClassifier(n_jobs=n_jobs, random_state=seed + fi, **params)
        clf.fit(A, y_dev[tr])
        p_vl = clf.predict_proba(B)[:, 1]
        oof[vl] = p_vl
        thrs.append(find_opt_thr(y_dev[vl], p_vl))
        tps.append(clf.predict_proba(T)[:, 1])
    return dict(oof_probs=oof, fold_thrs=thrs, thr_honesto=float(np.mean(thrs)), test_probs=np.mean(np.stack(tps), axis=0))

def buscar(kind, grid, Xd, Xt, y_dev, folds, escalar, n_jobs=8, etiqueta=''):
    best = None
    t0 = time.time()
    for gi, p in enumerate(grid):
        r = sk_cv(kind, p, Xd, Xt, y_dev, folds, escalar, n_jobs=n_jobs)
        m = matthews_corrcoef(y_dev, (r['oof_probs'] >= 0.5).astype(int))
        if best is None or m > best['oof_mcc']:
            best = dict(params=p, oof_mcc=float(m), **r)
    print(f"    {etiqueta}: CV-MCC={best['oof_mcc']:.4f} sobre {len(grid)} configuraciones ({time.time() - t0:.0f}s)  {best['params']}", flush=True)
    return (best, len(grid))

def rep(A, k):
    return np.hstack([A] * k)

def stage_fit(args, C):
    from evaluacion_baseline import evaluar_y_guardar
    _, y_dev, groups = cv_pool(C)
    folds = official_folds(y_dev, groups)
    y_te = C['y_test']
    is_a = build_group_a_mask('test', C['pid_test'])
    Bd, Bt, Vd, Vt = cargar_bio()
    best_cnn, n_cnn = mejor_cnn()
    z = np.load(best_cnn['path'])
    Fd, Ft = (z['feats_dev'].astype(np.float64), z['feats_test'].astype(np.float64))
    print(f'  biomarcadores: {Bd.shape[1]}   volumétricas: {Vd.shape[1]}   features CNN: {Fd.shape[2]} x 5 folds')
    corridas = []
    b, n = buscar('lr', LR_GRID, Bd, Bt, y_dev, folds, True, args.rf_jobs, 'C1 · LR')
    corridas.append(('C1_lr', b, n, 'C1 · Mehta — regresión logística sobre los 8 biomarcadores semánticos del radiólogo. COTA SOBRE LA ETIQUETA, no método de imagen: los biomarcadores los asignó el mismo radiólogo que asignó la malignidad'))
    b, n = buscar('rf', RF_GRID, Bd, Bt, y_dev, folds, False, args.rf_jobs, 'C1 · RF')
    corridas.append(('C1_rf', b, n, 'C1 · Mehta — random forest sobre los 8 biomarcadores semánticos del radiólogo. COTA SOBRE LA ETIQUETA, no método de imagen'))
    corridas.append(('C2_cnn', dict(params=dict(lr=best_cnn['lr'], wd=best_cnn['wd'], roi=best_cnn['roi']), oof_mcc=best_cnn['oof_mcc'], oof_probs=z['oof_probs'], test_probs=z['test_probs'], fold_thrs=list(z['fold_thrs']), thr_honesto=float(z['thr_honesto'])), n_cnn, 'C2 · Mehta — CNN 3D «Malignet» de 10 capas, solo imagen'))
    b, n = buscar_folds('rf', RF_GRID, Fd, Ft, None, None, y_dev, folds, args.rf_jobs, 'C2 · CNN+RF')
    corridas.append(('C2_rf', b, n, 'C2 · Mehta — random forest sobre las 64 activaciones de la penúltima capa densa de Malignet'))
    for clave, extra, etiqueta, desc in (('C3', rep(Bd, 8), 'C3 · imagen+bio', 'C3 · Mehta — RF sobre 64 features de imagen + 8 biomarcadores repetidos 8x'), ('C4', rep(Vd, 21), 'C4 · imagen+vol', 'C4 · Mehta — RF sobre 64 features de imagen + 3 medidas volumétricas repetidas 21x'), ('C5', np.hstack([rep(Bd, 8), rep(Vd, 21)]), 'C5 · imagen+bio+vol', 'C5 · Mehta — RF sobre 64 features de imagen + biomarcadores + volumétricas')):
        extra_t = {'C3': rep(Bt, 8), 'C4': rep(Vt, 21), 'C5': np.hstack([rep(Bt, 8), rep(Vt, 21)])}[clave]
        b, n = buscar_folds('rf', RF_GRID, Fd, Ft, extra, extra_t, y_dev, folds, args.rf_jobs, etiqueta)
        corridas.append((clave, b, n, desc))
    for clave, b, budget, desc in corridas:
        oof_m = eval_metrics(y_dev, b['oof_probs'])
        tm = eval_metrics(y_te, b['test_probs'], b['thr_honesto'])
        print(f"  [{NAME[clave]}] CV-MCC={b['oof_mcc']:.4f} TEST F1={tm['f1']:.4f} AUC={tm['auc']:.4f}  (publicado AUC={PUBLICADO[clave]:.4f})", flush=True)
        evaluar_y_guardar(nombre=NAME[clave], test_probs=b['test_probs'], thr=b['thr_honesto'], y_te=y_te, is_group_a=is_a, descripcion=desc, cv_mcc=b['oof_mcc'], best_params={k: str(v) for k, v in b['params'].items()}, fold_thrs=b['fold_thrs'], oof_probs=b['oof_probs'], oof_metrics=oof_m, n_boot=args.n_boot, seed=SEED, out_dir=OUT_DIR, extra=dict(search_budget=budget, experimento=clave, publicado_auc_fully_supervised=PUBLICADO[clave], publicado_auc_semi_supervised_bio_rf=0.9396, es_cota_sobre_la_etiqueta=clave.startswith('C1')))
        with open(os.path.join(OUT_DIR, f'best_hp_{NAME[clave]}.json'), 'w') as f:
            json.dump(dict(params={k: str(v) for k, v in b['params'].items()}, oof_mcc=b['oof_mcc'], thr_honesto=b['thr_honesto'], search_budget=budget), f, indent=2)

def buscar_folds(kind, grid, Fd, Ft, extra_d, extra_t, y_dev, folds, n_jobs, etiqueta):
    from sklearn.ensemble import RandomForestClassifier
    best = None
    t0 = time.time()
    for p in grid:
        oof = np.zeros(len(y_dev))
        thrs, tps = ([], [])
        for fi, (tr, vl) in enumerate(folds):
            Xd = Fd[fi] if extra_d is None else np.hstack([Fd[fi], extra_d])
            Xt = Ft[fi] if extra_t is None else np.hstack([Ft[fi], extra_t])
            med = np.nanmedian(Xd[tr], axis=0)
            med = np.where(np.isnan(med), 0.0, med)

            def imp(Z):
                Z = Z.copy()
                bad = np.isnan(Z)
                if bad.any():
                    Z[bad] = np.take(med, np.where(bad)[1])
                return Z
            clf = RandomForestClassifier(n_jobs=n_jobs, random_state=SEED + fi, **p)
            clf.fit(imp(Xd[tr]), y_dev[tr])
            pv = clf.predict_proba(imp(Xd[vl]))[:, 1]
            oof[vl] = pv
            thrs.append(find_opt_thr(y_dev[vl], pv))
            tps.append(clf.predict_proba(imp(Xt))[:, 1])
        m = matthews_corrcoef(y_dev, (oof >= 0.5).astype(int))
        if best is None or m > best['oof_mcc']:
            best = dict(params=p, oof_mcc=float(m), oof_probs=oof, fold_thrs=thrs, thr_honesto=float(np.mean(thrs)), test_probs=np.mean(np.stack(tps), axis=0))
    print(f"    {etiqueta}: CV-MCC={best['oof_mcc']:.4f} sobre {len(grid)} configuraciones ({time.time() - t0:.0f}s)", flush=True)
    return (best, len(grid))

def _b(v):
    return None if v in ('None', None) else v

def _cast_rf(p):
    return dict(n_estimators=int(p['n_estimators']), max_depth=int(p['max_depth']) if _b(p['max_depth']) else None, min_samples_leaf=int(p['min_samples_leaf']), max_features=float(p['max_features']) if str(p['max_features']).replace('.', '').isdigit() else p['max_features'], class_weight=_b(p['class_weight']))

def stage_seeds(args, C):
    import torch
    from sota_nodulex import guardar_perseed
    device = torch.device(args.device)
    _, y_dev, groups = cv_pool(C)
    folds = official_folds(y_dev, groups)
    y_te = C['y_test']
    is_a = build_group_a_mask('test', C['pid_test'])
    Bd, Bt, Vd, Vt = cargar_bio()
    hp = {}
    for clave, nm in NAME.items():
        p = os.path.join(OUT_DIR, f'best_hp_{nm}.json')
        if os.path.exists(p):
            hp[clave] = json.load(open(p))['params']
    if 'C2_cnn' not in hp:
        raise SystemExit('Faltan los hiperparámetros: corre antes --stage fit.')
    xs = cargar_parches(device, roi=hp['C2_cnn'].get('roi', 'bbox'))
    XD = torch.cat([xs['train'], xs['val']], 0)
    lr, wd = (float(hp['C2_cnn']['lr']), float(hp['C2_cnn']['wd']))
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    suf = '' if args.seed_start == 0 and args.n_seeds >= N_SEEDS else f'_s{args.seed_start}'
    res = {k: [] for k in NAME}
    for s in seeds:
        t0 = time.time()
        r = run_cv_cnn(XD, y_dev, folds, xs['test'], device, lr, wd, seed=s)
        r['thr'] = r['thr_honesto']
        r['oof_mcc'] = float(matthews_corrcoef(y_dev, (r['oof_probs'] >= 0.5).astype(int)))
        res['C2_cnn'].append(r)
        Fd = r['feats_dev'].astype(np.float64)
        Ft = r['feats_test'].astype(np.float64)
        for clave, Xd, Xt, kind, esc in (('C1_lr', Bd, Bt, 'lr', True), ('C1_rf', Bd, Bt, 'rf', False)):
            if clave not in hp:
                continue
            p = dict(C=float(hp[clave]['C']), class_weight=_b(hp[clave]['class_weight'])) if kind == 'lr' else _cast_rf(hp[clave])
            rr = sk_cv(kind, p, Xd, Xt, y_dev, folds, esc, seed=SEED + s, n_jobs=args.rf_jobs)
            rr['thr'] = rr['thr_honesto']
            rr['oof_mcc'] = float(matthews_corrcoef(y_dev, (rr['oof_probs'] >= 0.5).astype(int)))
            res[clave].append(rr)
        for clave, ed, et in (('C2_rf', None, None), ('C3', rep(Bd, 8), rep(Bt, 8)), ('C4', rep(Vd, 21), rep(Vt, 21)), ('C5', np.hstack([rep(Bd, 8), rep(Vd, 21)]), np.hstack([rep(Bt, 8), rep(Vt, 21)]))):
            if clave not in hp:
                continue
            rr = _rf_folds(_cast_rf(hp[clave]), Fd, Ft, ed, et, y_dev, folds, args.rf_jobs, SEED + s)
            rr['thr'] = rr['thr_honesto']
            rr['oof_mcc'] = float(matthews_corrcoef(y_dev, (rr['oof_probs'] >= 0.5).astype(int)))
            res[clave].append(rr)
        print(f'    semilla {s:2d} lista ({time.time() - t0:.0f}s)', flush=True)
        for clave, lst in res.items():
            if lst:
                guardar_perseed(NAME[clave], lst, y_te, is_a, seeds=seeds[:len(lst)], sufijo=suf)

def _rf_folds(params, Fd, Ft, extra_d, extra_t, y_dev, folds, n_jobs, seed):
    from sklearn.ensemble import RandomForestClassifier
    oof = np.zeros(len(y_dev))
    thrs, tps = ([], [])
    for fi, (tr, vl) in enumerate(folds):
        Xd = Fd[fi] if extra_d is None else np.hstack([Fd[fi], extra_d])
        Xt = Ft[fi] if extra_t is None else np.hstack([Ft[fi], extra_t])
        med = np.nanmedian(Xd[tr], axis=0)
        med = np.where(np.isnan(med), 0.0, med)

        def imp(Z):
            Z = Z.copy()
            bad = np.isnan(Z)
            if bad.any():
                Z[bad] = np.take(med, np.where(bad)[1])
            return Z
        clf = RandomForestClassifier(n_jobs=n_jobs, random_state=seed + fi, **params)
        clf.fit(imp(Xd[tr]), y_dev[tr])
        pv = clf.predict_proba(imp(Xd[vl]))[:, 1]
        oof[vl] = pv
        thrs.append(find_opt_thr(y_dev[vl], pv))
        tps.append(clf.predict_proba(imp(Xt))[:, 1])
    return dict(oof_probs=oof, fold_thrs=thrs, thr_honesto=float(np.mean(thrs)), test_probs=np.mean(np.stack(tps), axis=0))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='fit', choices=['bio', 'cnn', 'fit', 'seeds'])
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n-boot', type=int, default=5000)
    ap.add_argument('--n-seeds', type=int, default=N_SEEDS)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--rf-jobs', type=int, default=8)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    prov = env_provenance()
    print('=' * 84)
    print(f'TAREA C — réplica Mehta et al. (2021)   etapa: {args.stage}')
    print(f"  inicio={prov['started_at']}  semilla={SEED}  device={args.device}")
    print('  AVISO: C1 (biomarcadores) es una COTA SOBRE LA ETIQUETA, no un')
    print('         método de imagen. Ver la cabecera de este fichero.')
    print('=' * 84, flush=True)
    C = load_cache(with_bn=False)
    if args.stage == 'bio':
        stage_bio(args, C)
    elif args.stage == 'cnn':
        stage_cnn(args, C)
    elif args.stage == 'fit':
        stage_fit(args, C)
    else:
        stage_seeds(args, C)
if __name__ == '__main__':
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    main()
