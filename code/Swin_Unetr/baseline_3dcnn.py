import argparse
import json
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
from sklearn.metrics import matthews_corrcoef
from split_utils import load_cache, cv_pool, official_folds, build_group_a_mask, manifest_rows, env_provenance, SEED
from stats_paired import find_opt_thr, eval_metrics
from evaluacion_baseline import evaluar_y_guardar
OUT_DIR = os.path.join(_DIR, 'runs', 'baselines')
CACHE_DIR = os.path.join(OUT_DIR, 'patch_cache')
NAME = 'B_cnn3d_resnet18'
HU_MIN, HU_MAX = (-1000.0, 400.0)
SPLITS = ('train', 'val', 'test')
PATCH = 96
N_SEEDS = 10
MAX_EPOCHS = 30
PATIENCE = 8
BATCH = 32

def stage_cache(C, force=False):
    import nibabel as nib
    os.makedirs(CACHE_DIR, exist_ok=True)
    for split in SPLITS:
        path = os.path.join(CACHE_DIR, f'{split}_x.f16.npy')
        df = manifest_rows(split, C[f'pid_{split}'])
        n = len(df)
        if os.path.exists(path) and (not force):
            mm = np.load(path, mmap_mode='r')
            if mm.shape == (n, PATCH, PATCH, PATCH):
                print(f'  [{split}] caché ya existe ({n} parches)')
                continue
        print(f'  [{split}] materializando {n} parches -> {os.path.basename(path)}')
        arr = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16, shape=(n, PATCH, PATCH, PATCH))
        t0 = time.time()
        for i, (_, r) in enumerate(df.iterrows()):
            a = nib.load(os.path.join(r['data_root'], r['image_path'])).get_fdata()
            a = (np.clip(a, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)
            arr[i] = a.astype(np.float16)
            if (i + 1) % 500 == 0:
                el = time.time() - t0
                print(f'    {i + 1}/{n}  {el:.0f}s (ETA {el / (i + 1) * (n - i - 1):.0f}s)', flush=True)
        arr.flush()
        del arr
        print(f'  [{split}] listo en {time.time() - t0:.0f}s', flush=True)

def load_patches(in_ram=True):
    mode = None if in_ram else 'r'
    xs = {}
    for s in SPLITS:
        p = os.path.join(CACHE_DIR, f'{s}_x.f16.npy')
        xs[s] = np.load(p) if in_ram else np.load(p, mmap_mode=mode)
    if in_ram:
        tot = sum((a.nbytes for a in xs.values())) / 1000000000.0
        print(f'  parches en RAM: {tot:.2f} GB')
    return xs

class PatchDS(Dataset):

    def __init__(self, arrays, index, labels):
        self.arrays = arrays
        self.index = index
        self.labels = labels

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        a, r = self.index[i]
        x = np.asarray(self.arrays[a][r], dtype=np.float32)[None]
        return (torch.from_numpy(x), int(self.labels[i]))

def make_model(device, seed):
    from monai.networks.nets import resnet18
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    m = resnet18(spatial_dims=3, n_input_channels=1, num_classes=2)
    return m.to(device)

@torch.no_grad()
def predict(model, ds, device, batch=32):
    model.eval()
    out = []
    for xb, _ in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=4, pin_memory=True):
        with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
            lg = model(xb.to(device, non_blocking=True))
        out.append(torch.softmax(lg.float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)

def train_one(model, ds_tr, ds_vl, y_vl, device, lr, wd, seed, max_epochs=MAX_EPOCHS, patience=PATIENCE, verbose=False):
    g = torch.Generator()
    g.manual_seed(seed)
    dl = DataLoader(ds_tr, batch_size=BATCH, shuffle=True, num_workers=6, pin_memory=True, drop_last=True, generator=g, persistent_workers=True)
    y_tr = np.asarray(ds_tr.labels)
    w = torch.tensor([1.0 / max((y_tr == 0).sum(), 1), 1.0 / max((y_tr == 1).sum(), 1)], dtype=torch.float32)
    w = w / w.sum() * 2.0
    crit = nn.CrossEntropyLoss(weight=w.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-07)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == 'cuda')
    best_mcc, best_state, bad = (-2.0, None, 0)
    for ep in range(1, max_epochs + 1):
        model.train()
        for xb, yb in dl:
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
                loss = crit(model(xb.to(device, non_blocking=True)), yb.to(device, non_blocking=True))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
        sch.step()
        p_vl = predict(model, ds_vl, device)
        mcc = matthews_corrcoef(y_vl, (p_vl >= 0.5).astype(int)) if len(set((p_vl >= 0.5).astype(int).tolist())) > 1 else 0.0
        if mcc > best_mcc:
            best_mcc, bad = (mcc, 0)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if verbose:
            print(f'      ep{ep:3d} val_MCC={mcc:.4f} (best {best_mcc:.4f}, bad {bad})', flush=True)
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return (model, best_mcc)

def build_datasets(xs, C, folds_idx=None):
    n_tr = xs['train'].shape[0]
    arrays = [xs['train'], xs['val'], xs['test']]
    dev_index = [(0, i) for i in range(n_tr)] + [(1, i) for i in range(xs['val'].shape[0])]
    te_index = [(2, i) for i in range(xs['test'].shape[0])]
    return (arrays, dev_index, te_index)

def run_cv(xs, C, lr, wd, device, seed=SEED, verbose=False):
    _, y_dev, groups = cv_pool(C)
    y_te = C['y_test']
    arrays, dev_index, te_index = build_datasets(xs, C)
    folds = official_folds(y_dev, groups)
    ds_te = PatchDS(arrays, te_index, y_te)
    oof = np.zeros(len(y_dev))
    thrs, tps = ([], [])
    for fi, (tr, vl) in enumerate(folds):
        t0 = time.time()
        ds_tr = PatchDS(arrays, [dev_index[i] for i in tr], y_dev[tr])
        ds_vl = PatchDS(arrays, [dev_index[i] for i in vl], y_dev[vl])
        model = make_model(device, seed + fi)
        model, bm = train_one(model, ds_tr, ds_vl, y_dev[vl], device, lr, wd, seed + fi, verbose=verbose)
        p_vl = predict(model, ds_vl, device)
        oof[vl] = p_vl
        thrs.append(find_opt_thr(y_dev[vl], p_vl))
        tps.append(predict(model, ds_te, device))
        print(f'      fold{fi + 1}/5 val_MCC={bm:.4f} thr={thrs[-1]:.3f} ({time.time() - t0:.0f}s)', flush=True)
        del model
        torch.cuda.empty_cache()
    return dict(oof_probs=oof, fold_thrs=thrs, thr_honesto=float(np.mean(thrs)), test_probs=np.mean(np.stack(tps), axis=0))
GRID = [dict(lr=0.0001, wd=0.0001), dict(lr=0.0003, wd=0.0001), dict(lr=0.001, wd=0.0001)]

def stage_fit(args, C):
    xs = load_patches(in_ram=not args.no_ram)
    _, y_dev, _ = cv_pool(C)
    y_te, pid_te = (C['y_test'], C['pid_test'])
    is_a = build_group_a_mask('test', pid_te)
    which = [int(i) for i in args.grid_idx.split(',')] if args.grid_idx else range(len(GRID))
    best = None
    for gi in which:
        hp = GRID[gi]
        print(f"\n  [config {gi}] lr={hp['lr']:.0e} wd={hp['wd']:.0e}", flush=True)
        t0 = time.time()
        r = run_cv(xs, C, hp['lr'], hp['wd'], torch.device(args.device))
        mcc = matthews_corrcoef(y_dev, (r['oof_probs'] >= 0.5).astype(int))
        print(f'    -> CV-MCC(OOF)={mcc:.4f}  ({time.time() - t0:.0f}s)', flush=True)
        np.savez(os.path.join(OUT_DIR, f'{NAME}_cfg{gi}.npz'), oof_probs=r['oof_probs'], test_probs=r['test_probs'], fold_thrs=np.array(r['fold_thrs']), thr_honesto=r['thr_honesto'], oof_mcc=mcc, lr=hp['lr'], wd=hp['wd'])
        if best is None or mcc > best['oof_mcc']:
            best = dict(params=hp, oof_mcc=float(mcc), **r)
    if args.grid_idx:
        print('\n  (corrida parcial de la rejilla: usa --stage collect al terminar todas)')
        return
    oof_m = eval_metrics(y_dev, best['oof_probs'])
    test_m = eval_metrics(y_te, best['test_probs'], best['thr_honesto'])
    print(f"\n  → HP por CV-MCC: {best['params']}  CV-MCC={best['oof_mcc']:.4f}")
    print(f"  → umbral honesto={best['thr_honesto']:.4f}")
    print(f"  → TEST F1={test_m['f1']:.4f} MCC={test_m['mcc']:.4f} AUC={test_m['auc']:.4f}", flush=True)
    evaluar_y_guardar(nombre=NAME, test_probs=best['test_probs'], thr=best['thr_honesto'], y_te=y_te, is_group_a=is_a, descripcion='3D ResNet-18 (monai) entrenada desde cero sobre parches 96³, sin encoder preentrenado ni f_geo; aumentación offline S5', cv_mcc=best['oof_mcc'], best_params={k: str(v) for k, v in best['params'].items()}, fold_thrs=best['fold_thrs'], oof_probs=best['oof_probs'], oof_metrics=oof_m, n_boot=args.n_boot, seed=SEED, extra=dict(arquitectura='resnet18_3d', max_epochs=MAX_EPOCHS, patience=PATIENCE, batch=BATCH, grid=[str(g) for g in grid]))
    with open(os.path.join(OUT_DIR, f'{NAME}_best_hp.json'), 'w') as f:
        json.dump(dict(params=best['params'], oof_mcc=best['oof_mcc'], thr_honesto=best['thr_honesto']), f, indent=2)

def stage_collect(args, C):
    import glob as _g
    _, y_dev, _ = cv_pool(C)
    y_te, pid_te = (C['y_test'], C['pid_test'])
    is_a = build_group_a_mask('test', pid_te)
    cfgs = sorted(_g.glob(os.path.join(OUT_DIR, f'{NAME}_cfg*.npz')))
    if not cfgs:
        raise SystemExit('No hay resultados de configuraciones que juntar.')
    best, best_gi = (None, None)
    print(f'  configuraciones encontradas: {len(cfgs)}')
    for p in cfgs:
        z = np.load(p)
        mcc = float(z['oof_mcc'])
        gi = os.path.basename(p).split('cfg')[1].split('.')[0]
        print(f"    cfg{gi}  lr={float(z['lr']):.0e}  CV-MCC(OOF)={mcc:.4f}")
        if best is None or mcc > best['oof_mcc']:
            best = dict(oof_mcc=mcc, oof_probs=z['oof_probs'], test_probs=z['test_probs'], fold_thrs=list(z['fold_thrs']), thr_honesto=float(z['thr_honesto']), params=dict(lr=float(z['lr']), wd=float(z['wd'])))
            best_gi = gi
    print(f"  -> gana cfg{best_gi} con CV-MCC={best['oof_mcc']:.4f}, lr={best['params']['lr']:.0e}")
    oof_m = eval_metrics(y_dev, best['oof_probs'])
    test_m = eval_metrics(y_te, best['test_probs'], best['thr_honesto'])
    print(f"  umbral honesto={best['thr_honesto']:.4f}")
    print(f"  TEST F1={test_m['f1']:.4f} MCC={test_m['mcc']:.4f} AUC={test_m['auc']:.4f}", flush=True)
    evaluar_y_guardar(nombre=NAME, test_probs=best['test_probs'], thr=best['thr_honesto'], y_te=y_te, is_group_a=is_a, descripcion='3D ResNet-18 (monai) entrenada desde cero sobre parches 96³, sin encoder preentrenado ni f_geo; aumentación offline S5', cv_mcc=best['oof_mcc'], best_params={k: str(v) for k, v in best['params'].items()}, fold_thrs=best['fold_thrs'], oof_probs=best['oof_probs'], oof_metrics=oof_m, n_boot=args.n_boot, seed=SEED, extra=dict(arquitectura='resnet18_3d', max_epochs=MAX_EPOCHS, patience=PATIENCE, batch=BATCH, grid=[str(g) for g in GRID], cfg_ganadora=best_gi))
    with open(os.path.join(OUT_DIR, f'{NAME}_best_hp.json'), 'w') as f:
        json.dump(dict(params=best['params'], oof_mcc=best['oof_mcc'], thr_honesto=best['thr_honesto']), f, indent=2)

def stage_seeds(args, C):
    from scipy import stats
    hp = json.load(open(os.path.join(OUT_DIR, f'{NAME}_best_hp.json')))['params']
    xs = load_patches(in_ram=not args.no_ram)
    y_tr, y_vl, y_te = (C['y_train'], C['y_val'], C['y_test'])
    pid_te = C['pid_test']
    is_a = build_group_a_mask('test', pid_te)
    device = torch.device(args.device)
    arrays = [xs['train'], xs['val'], xs['test']]
    ds_tr = PatchDS(arrays, [(0, i) for i in range(len(y_tr))], y_tr)
    ds_vl = PatchDS(arrays, [(1, i) for i in range(len(y_vl))], y_vl)
    ds_te = PatchDS(arrays, [(2, i) for i in range(len(y_te))], y_te)
    rows = []
    for s in range(args.n_seeds):
        t0 = time.time()
        model = make_model(device, s)
        model, bm = train_one(model, ds_tr, ds_vl, y_vl, device, hp['lr'], hp['wd'], s)
        p_te = predict(model, ds_te, device)
        m_a = eval_metrics(y_te[is_a], p_te[is_a], 0.5)
        m_t = eval_metrics(y_te, p_te, 0.5)
        rows.append(dict(seed=s, subset='grupo_A', **m_a))
        rows.append(dict(seed=s, subset='test_completo', **m_t))
        print(f"    semilla {s:2d}: val_MCC={bm:.4f} | grupo_A F1={m_a['f1']:.4f} MCC={m_a['mcc']:.4f} | test F1={m_t['f1']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        np.savez(os.path.join(OUT_DIR, f'{NAME}_seed{s}_probs.npz'), test_probs=p_te)
        del model
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, f'{NAME}_perseed.csv'), index=False, float_format='%.6f')
    ev = os.path.join(OUT_DIR, 'eval_T0-a_LR_solo_tamano.json')
    lines = ['=' * 78, f'  {NAME} — {args.n_seeds} semillas (protocolo anexos B y C)', '=' * 78]
    for sub in ('grupo_A', 'test_completo'):
        d = df[df['subset'] == sub]
        lines.append(f"\n  [{sub}]  F1={d['f1'].mean():.4f}±{d['f1'].std():.4f}   MCC={d['mcc'].mean():.4f}±{d['mcc'].std():.4f}   AUC={d['auc'].mean():.4f}±{d['auc'].std():.4f}")
        if os.path.exists(ev):
            ref = json.load(open(ev))['subconjuntos'][sub]['point']['f1']
            t, p = stats.ttest_1samp(d['f1'].values, ref)
            lines.append(f"    vs baseline de tamaño (F1={ref:.4f}): t={t:+.2f}  p={p:.4f}  {('DIFERENCIA signif.' if p < 0.05 else 'sin diferencia signif.')}")
    txt = '\n'.join(lines) + '\n' + '=' * 78
    print('\n' + txt)
    with open(os.path.join(OUT_DIR, f'{NAME}_perseed_summary.txt'), 'w') as f:
        f.write(txt + '\n')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='fit', choices=['cache', 'fit', 'collect', 'seeds'])
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n-boot', type=int, default=5000)
    ap.add_argument('--n-seeds', type=int, default=N_SEEDS)
    ap.add_argument('--grid-idx', default=None, help="subconjunto de la rejilla para repartir entre GPUs, p.ej. '0,1'")
    ap.add_argument('--no-ram', action='store_true', help='usar memmap en vez de cargar los parches en RAM')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    prov = env_provenance()
    print('=' * 78)
    print(f'BASELINE B — CNN 3D desde cero   (etapa: {args.stage})')
    print(f"  inicio={prov['started_at']}  semilla={SEED}  device={args.device}")
    print('=' * 78, flush=True)
    C = load_cache(with_bn=False)
    if args.stage == 'cache':
        stage_cache(C, force=args.force)
    elif args.stage == 'fit':
        stage_fit(args, C)
    elif args.stage == 'collect':
        stage_collect(args, C)
    else:
        stage_seeds(args, C)
if __name__ == '__main__':
    main()
