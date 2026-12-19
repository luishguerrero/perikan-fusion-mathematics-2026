import argparse
import glob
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
from sklearn.metrics import matthews_corrcoef
from split_utils import load_cache, cv_pool, official_folds, build_group_a_mask, manifest_rows, env_provenance, SEED
from stats_paired import find_opt_thr, eval_metrics
OUT_DIR = os.path.join(_DIR, 'runs', 'sota')
CACHE_DIR = os.path.join(OUT_DIR, 'mtnet_cache')
SLICE_DIR = os.path.join(OUT_DIR, 'slice_cache')
MASK_DIR = os.path.join(_DIR, 'runs', 'baselines', 'pred_masks')
SPLITS = ('train', 'val', 'test')
PATCH = 96
ROI = 64
NET_SIZE = 224
HU_MIN, HU_MAX = (-1000.0, 400.0)
BATCH = 32
MAX_EPOCHS = 60
PATIENCE = 12
N_SEEDS = 10
NAME = 'SOTA_MTNet_Classnet'
GRID = [dict(lr=lr, rgb=rgb, aug=aug, mask=mask) for lr in (0.0001, 0.0003) for rgb in ('replicado', '3cortes') for aug in (False, True) for mask in (True, False)]

def cfg_tag(c):
    return f"lr{c['lr']:.0e}_{c['rgb']}_aug{int(c['aug'])}_mask{int(c['mask'])}"

def stage_cache(args, C):
    os.makedirs(CACHE_DIR, exist_ok=True)
    half = 5 // 2
    for split in SPLITS:
        out = os.path.join(CACHE_DIR, f'{split}_mtnet.i16.npy')
        df = manifest_rows(split, C[f'pid_{split}'])
        n = len(df)
        if os.path.exists(out) and (not args.force):
            mm = np.load(out, mmap_mode='r')
            if mm.shape == (n, 6, PATCH, PATCH):
                print(f'  [{split}] caché ya existe ({n} nódulos)')
                continue
        sl = np.load(os.path.join(SLICE_DIR, f'{split}_5sl_pred.i16.npy'))
        cen = np.load(os.path.join(SLICE_DIR, f'{split}_centers_pred.npy'))
        z = np.load(os.path.join(MASK_DIR, f'{split}_predmask.npz'))
        pred = np.unpackbits(z['packed'], axis=1).reshape(-1, PATCH, PATCH, PATCH)
        if len(sl) != n or len(pred) != n:
            raise RuntimeError(f'{split}: longitudes {len(sl)}/{len(pred)} != {n}')
        arr = np.lib.format.open_memmap(out, mode='w+', dtype=np.int16, shape=(n, 6, PATCH, PATCH))
        arr[:, :5] = sl
        for i in range(n):
            cz = int(np.clip(cen[i, 0], half, PATCH - half - 1))
            arr[i, 5] = pred[i, cz].astype(np.int16)
        arr.flush()
        del arr
        vac = int((pred.reshape(n, -1).sum(1) == 0).sum())
        print(f'  [{split}] {n} nódulos  |  máscaras gruesas vacías: {vac}', flush=True)

def load_mtnet(device):
    import torch
    xs, cs = ({}, {})
    for s in SPLITS:
        a = np.load(os.path.join(CACHE_DIR, f'{s}_mtnet.i16.npy'))
        xs[s] = torch.from_numpy(a).to(device)
        cs[s] = torch.from_numpy(np.load(os.path.join(SLICE_DIR, f'{s}_centers_pred.npy')).astype(np.int64)).to(device)
    print(f'  caché MT-Net: {sum((v.numel() * 2 for v in xs.values())) / 1000000.0:.0f} MB en {device}')
    return (xs, cs)

def build_classnet(in_ch=4, n_classes=2, verbose=False):
    import torch
    import torch.nn as nn
    import timm
    m = timm.create_model('legacy_xception', pretrained=True, num_classes=n_classes)
    cambios = []
    if isinstance(m.block12.rep[6], nn.MaxPool2d):
        m.block12.rep[6] = nn.Identity()
        m.block12.skip.stride = (1, 1)
        cambios.append('block12.rep[6] MaxPool -> Identity ; block12.skip stride 2 -> 1')
    for nom in ('conv3', 'conv4'):
        c = getattr(m, nom).conv1
        c.dilation = (2, 2)
        c.padding = (2, 2)
        cambios.append(f'{nom}.conv1 -> dilation 2, padding 2')
    old = m.conv1
    new = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
    with torch.no_grad():
        w = old.weight.data
        new.weight[:, :3] = w
        for k in range(3, in_ch):
            new.weight[:, k] = w.mean(dim=1)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    m.conv1 = new
    cambios.append(f'conv1 -> {in_ch} canales (4º = media de los tres RGB)')
    if verbose:
        for c in cambios:
            print(f'      · {c}')
    return m

def preparar(raw, cen, cfg, device, gen=None, train=False):
    import torch
    import torch.nn.functional as F
    h = ROI // 2
    cy = cen[:, 1].clamp(h, PATCH - ROI + h)
    cx = cen[:, 2].clamp(h, PATCH - ROI + h)
    oy = (cy - h).view(-1, 1) + torch.arange(ROI, device=raw.device).view(1, -1)
    ox = (cx - h).view(-1, 1) + torch.arange(ROI, device=raw.device).view(1, -1)
    b = torch.arange(len(raw), device=raw.device).view(-1, 1, 1)
    x = raw[b, :, oy.unsqueeze(2), ox.unsqueeze(1)].permute(0, 3, 1, 2).float()
    img = x[:, :5]
    msk = x[:, 5:6].clamp(0, 1)
    img = (img.clamp(HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)
    if cfg['rgb'] == 'replicado':
        rgb = img[:, 2:3].repeat(1, 3, 1, 1)
    else:
        rgb = img[:, 1:4]
    x = torch.cat([rgb, msk], 1) if cfg['mask'] else torch.cat([rgb, torch.zeros_like(msk)], 1)
    if train and cfg['aug']:
        x = aug_mtnet(x, gen)
    return F.interpolate(x, size=(NET_SIZE, NET_SIZE), mode='bilinear', align_corners=False)

def aug_mtnet(x, gen):
    import torch
    import torch.nn.functional as F
    B = x.shape[0]
    frac = 0.5 + torch.rand(B, generator=gen, device=x.device) * 0.5
    esc = frac / 1.1
    fh = torch.where(torch.rand(B, generator=gen, device=x.device) < 0.5, -1.0, 1.0)
    fv = torch.where(torch.rand(B, generator=gen, device=x.device) < 0.5, -1.0, 1.0)
    th = torch.zeros(B, 2, 3, device=x.device)
    th[:, 0, 0] = esc * fh
    th[:, 1, 1] = esc * fv
    grid = F.affine_grid(th, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=False)

def predict(model, X, cen, cfg, device, batch=64):
    import torch
    model.eval()
    ps = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = preparar(X[i:i + batch], cen[i:i + batch], cfg, device)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                lg = model(x)
            ps.append(torch.softmax(lg.float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(ps)

def train_one(cfg, X_tr, c_tr, y_tr, X_vl, c_vl, y_vl, device, seed, verbose=False):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = build_classnet(verbose=verbose).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    crit = nn.CrossEntropyLoss()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    gcpu = torch.Generator()
    gcpu.manual_seed(seed)
    y_t = torch.from_numpy(np.asarray(y_tr)).long().to(device)
    n = len(y_tr)
    best, state, bad = (-2.0, None, 0)
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n, generator=gcpu).to(device)
        for i in range(0, n - BATCH + 1, BATCH):
            ix = perm[i:i + BATCH]
            x = preparar(X_tr[ix], c_tr[ix], cfg, device, gen, train=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                loss = crit(model(x), y_t[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
        p = predict(model, X_vl, c_vl, cfg, device)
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

def run_cv(cfg, XD, cD, y_dev, folds, XT, cT, device, seed=SEED, verbose=False):
    import torch
    oof = np.zeros(len(y_dev))
    thrs, tps = ([], [])
    for fi, (tr, vl) in enumerate(folds):
        t0 = time.time()
        itr = torch.from_numpy(tr).to(device)
        ivl = torch.from_numpy(vl).to(device)
        model, bm, eps = train_one(cfg, XD[itr], cD[itr], y_dev[tr], XD[ivl], cD[ivl], y_dev[vl], device, seed * 100 + fi, verbose=verbose and fi == 0)
        p_vl = predict(model, XD[ivl], cD[ivl], cfg, device)
        oof[vl] = p_vl
        thrs.append(find_opt_thr(y_dev[vl], p_vl))
        tps.append(predict(model, XT, cT, cfg, device))
        print(f'      fold{fi + 1}/5 val_MCC={bm:.4f} thr={thrs[-1]:.3f} ep={eps} ({time.time() - t0:.0f}s)', flush=True)
        del model
        torch.cuda.empty_cache()
    return dict(oof_probs=oof, fold_thrs=thrs, thr_honesto=float(np.mean(thrs)), test_probs=np.mean(np.stack(tps), axis=0))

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
    xs, cs = load_mtnet(device)
    XD = torch.cat([xs['train'], xs['val']], 0)
    cD = torch.cat([cs['train'], cs['val']], 0)
    _, y_dev, groups = cv_pool(C)
    folds = official_folds(y_dev, groups)
    for gi in parse_idx(args.grid_idx, len(GRID)):
        cfg = GRID[gi]
        out = os.path.join(OUT_DIR, f'mtnet_cfg{gi:02d}_{cfg_tag(cfg)}.npz')
        if os.path.exists(out) and (not args.force):
            print(f'  [config {gi}] {cfg_tag(cfg)} ya existe -> se reutiliza')
            continue
        print(f'\n  [config {gi}/{len(GRID) - 1}] {cfg_tag(cfg)}', flush=True)
        t0 = time.time()
        r = run_cv(cfg, XD, cD, y_dev, folds, xs['test'], cs['test'], device, verbose=gi == parse_idx(args.grid_idx, len(GRID))[0])
        mcc = matthews_corrcoef(y_dev, (r['oof_probs'] >= 0.5).astype(int))
        print(f'    -> CV-MCC(OOF)={mcc:.4f}  ({time.time() - t0:.0f}s)', flush=True)
        np.savez_compressed(out, oof_probs=r['oof_probs'], test_probs=r['test_probs'], fold_thrs=np.array(r['fold_thrs']), thr_honesto=r['thr_honesto'], oof_mcc=mcc, cfg=json.dumps(cfg), grid_idx=gi)

def mejor_config(verbose=True):
    cfgs = sorted(glob.glob(os.path.join(OUT_DIR, 'mtnet_cfg*.npz')))
    if not cfgs:
        raise SystemExit('No hay configuraciones de MT-Net (etapa fit).')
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
    y_te = C['y_test']
    is_a = build_group_a_mask('test', C['pid_test'])
    best, tabla, n_cfg = mejor_config()
    tabla.to_csv(os.path.join(OUT_DIR, 'busqueda_mtnet.csv'), index=False, float_format='%.6f')
    z = np.load(best['path'], allow_pickle=True)
    thr = float(z['thr_honesto'])
    oof_m = eval_metrics(y_dev, z['oof_probs'])
    tm = eval_metrics(y_te, z['test_probs'], thr)
    print(f'  umbral honesto={thr:.4f}')
    print(f"  TEST F1={tm['f1']:.4f} MCC={tm['mcc']:.4f} AUC={tm['auc']:.4f}", flush=True)
    evaluar_y_guardar(nombre=NAME, test_probs=z['test_probs'], thr=thr, y_te=y_te, is_group_a=is_a, descripcion='B · MT-Net (Tang y Zhang 2024) — RÉPLICA PARCIAL: solo la rama de clasificación (Class-net). Xception ImageNet con el exit flow modificado, entrada de 4 canales (corte + máscara gruesa de la Etapa 1), 64x64 remuestreado a 224x224. NO se replica la destilación de predicciones ni Fine Seg-net', cv_mcc=best['oof_mcc'], best_params={k: str(v) for k, v in best['cfg'].items()}, fold_thrs=list(z['fold_thrs']), oof_probs=z['oof_probs'], oof_metrics=oof_m, n_boot=args.n_boot, seed=SEED, out_dir=OUT_DIR, extra=dict(replica_parcial=True, arquitectura='Xception (legacy_timm) modificada', search_budget=n_cfg, search_space=[cfg_tag(c) for c in GRID], max_epochs=MAX_EPOCHS, patience=PATIENCE, batch=BATCH, publicado=dict(acc=0.919, auc=0.935, sens=0.814, spec=0.95, dice_fine_segnet=0.832)))
    with open(os.path.join(OUT_DIR, 'best_cfg_mtnet.json'), 'w') as f:
        json.dump(dict(cfg=best['cfg'], grid_idx=best['grid_idx'], oof_mcc=best['oof_mcc'], thr_honesto=thr, search_budget=n_cfg, path=os.path.basename(best['path'])), f, indent=2)

def stage_seeds(args, C):
    import torch
    from sota_nodulex import guardar_perseed
    device = torch.device(args.device)
    xs, cs = load_mtnet(device)
    XD = torch.cat([xs['train'], xs['val']], 0)
    cD = torch.cat([cs['train'], cs['val']], 0)
    _, y_dev, groups = cv_pool(C)
    folds = official_folds(y_dev, groups)
    y_te = C['y_test']
    is_a = build_group_a_mask('test', C['pid_test'])
    cfg = json.load(open(os.path.join(OUT_DIR, 'best_cfg_mtnet.json')))['cfg']
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    suf = '' if args.seed_start == 0 and args.n_seeds >= N_SEEDS else f'_s{args.seed_start}'
    res = []
    for s in seeds:
        t0 = time.time()
        r = run_cv(cfg, XD, cD, y_dev, folds, xs['test'], cs['test'], device, seed=s)
        r['thr'] = r['thr_honesto']
        r['oof_mcc'] = float(matthews_corrcoef(y_dev, (r['oof_probs'] >= 0.5).astype(int)))
        res.append(r)
        print(f"    semilla {s:2d} CV-MCC={r['oof_mcc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        guardar_perseed(NAME, res, y_te, is_a, seeds=seeds[:len(res)], sufijo=suf)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='fit', choices=['cache', 'fit', 'collect', 'seeds'])
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--grid-idx', default=None)
    ap.add_argument('--n-boot', type=int, default=5000)
    ap.add_argument('--n-seeds', type=int, default=N_SEEDS)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    prov = env_provenance()
    print('=' * 84)
    print(f'TAREA B — réplica PARCIAL de MT-Net (Tang y Zhang 2024)  etapa: {args.stage}')
    print(f"  inicio={prov['started_at']}  semilla={SEED}  device={args.device}")
    print(f'  presupuesto declarado: {len(GRID)} configuraciones')
    print('  SOLO la rama de clasificación; sin destilación ni Fine Seg-net')
    print('=' * 84, flush=True)
    C = load_cache(with_bn=False)
    if args.stage == 'cache':
        stage_cache(args, C)
    elif args.stage == 'fit':
        stage_fit(args, C)
    elif args.stage == 'collect':
        stage_collect(args, C)
    else:
        stage_seeds(args, C)
if __name__ == '__main__':
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    main()
