import argparse, time, json, warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.utils.data import DataLoader, TensorDataset
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import joblib, shutil
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import matthews_corrcoef, roc_auc_score, roc_curve, f1_score, confusion_matrix
from eval_trial_features import DropKANHead, MLPHead
N_CLASSES = 2
BATCH_SIZE = 64
MAX_EPOCHS = 200
PATIENCE = 50
WARMUP_EPOCHS = 12
LR_ETA_MIN = 1e-07
GRAD_CLIP = 1.0
SEED = 42
N_SPLITS = 5
CLIP_AFTER_SCALER = 10.0
TOP_K = 10
CSV_EVERY = 50
ARCH_SPACE = {'kan_772': dict(feat_dim=772), 'kan_1156': dict(feat_dim=1156), 'kan_2308': dict(feat_dim=2308), 'mlp_772': dict(feat_dim=772), 'mlp_1156': dict(feat_dim=1156), 'mlp_2308': dict(feat_dim=2308)}

def find_optimal_threshold(y_true, y_proba):
    _, _, thresholds = roc_curve(y_true, y_proba)
    best_mcc, best_thr = (-2.0, 0.5)
    for thr in thresholds:
        preds = (y_proba >= thr).astype(int)
        if len(set(preds)) < 2 and len(set(y_true)) == 2:
            continue
        try:
            m = matthews_corrcoef(y_true, preds)
        except Exception:
            continue
        if m > best_mcc:
            best_mcc, best_thr = (float(m), float(thr))
    return (best_thr, best_mcc)

class WeightedBCE(nn.Module):

    def __init__(self, pos_weight: float):
        super().__init__()
        self.register_buffer('pw', torch.tensor([1.0, pos_weight]))

    def forward(self, logits, targets):
        return F.cross_entropy(logits, targets, weight=self.pw.to(logits.device))

def build_loss(y_tr):
    n_ben = (y_tr == 0).sum().item()
    n_mal = (y_tr == 1).sum().item()
    return WeightedBCE(pos_weight=n_ben / max(n_mal, 1))

def eval_mcc_auc(model, X_vl, y_vl, device, bs=BATCH_SIZE):
    model.eval()
    preds, probs, labels = ([], [], [])
    dl = DataLoader(TensorDataset(X_vl, y_vl), batch_size=bs, shuffle=False)
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            lg = model(xb)
            preds.extend(lg.argmax(1).cpu().numpy())
            probs.extend(torch.softmax(lg, 1)[:, 1].cpu().numpy())
            labels.extend(yb.cpu().numpy())
    preds = np.array(preds)
    labels = np.array(labels)
    probs = np.array(probs)
    mcc = float(matthews_corrcoef(labels, preds)) if len(set(labels)) == 2 else 0.0
    auc = float(roc_auc_score(labels, probs)) if len(set(labels)) == 2 else 0.0
    return (mcc, auc)

def make_head(arch, params, feat_dim):
    depth = params['depth']
    neurons = params['neurons']
    width = [feat_dim] + [neurons] * depth + [N_CLASSES]
    if arch.startswith('kan'):
        return (DropKANHead(width=width, grid_size=params['grid_size'], spline_order=params['spline_order'], dropout_p=params['dropout_p']), width)
    return (MLPHead(width=width, dropout=params.get('dropout', params.get('dropout_p', 0.0)), activation=params['activation']), width)

def suggest_params(trial, arch):
    p = {}
    is_multiscale = arch.endswith('_2308') or arch.endswith('_1156')
    is_kan = arch.startswith('kan')
    p['depth'] = trial.suggest_int('depth', 1, 3) if is_multiscale else trial.suggest_int('depth', 1, 1)
    p['neurons'] = trial.suggest_int('neurons', 3, 32)
    p['dropout_p'] = trial.suggest_float('dropout_p', 0.0, 0.5)
    p['lr'] = trial.suggest_float('lr', 0.0001, 0.005, log=True)
    p['weight_decay'] = trial.suggest_float('weight_decay', 1e-05, 0.01, log=True)
    if is_kan:
        p['grid_size'] = trial.suggest_int('grid_size', 1, 15)
        p['spline_order'] = trial.suggest_int('spline_order', 2, 3)
    else:
        p['dropout'] = p['dropout_p']
        p['activation'] = trial.suggest_categorical('activation', ['relu', 'gelu'])
    return p

def train_fold(arch, params, X_tr, y_tr, X_vl, y_vl, device, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    feat_dim = X_tr.shape[1]
    head, width = make_head(arch, params, feat_dim)
    head.to(device)
    loss_fn = build_loss(y_tr).to(device)
    pin = device.type == 'cuda'
    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True, drop_last=True, pin_memory=pin, num_workers=0)
    opt = AdamW(head.parameters(), lr=params['lr'], weight_decay=params['weight_decay'])
    warm = LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=max(WARMUP_EPOCHS, 1))
    cos = CosineAnnealingLR(opt, T_max=max(max_epochs - WARMUP_EPOCHS, 1), eta_min=LR_ETA_MIN)
    sch = SequentialLR(opt, [warm, cos], milestones=[max(WARMUP_EPOCHS, 1)])
    best_mcc, best_auc, p_cnt = (-1.0, 0.0, 0)
    best_state = None
    for ep in range(1, max_epochs + 1):
        head.train()
        for xb, yb in train_loader:
            xb, yb = (xb.to(device), yb.to(device))
            opt.zero_grad()
            loss_fn(head(xb), yb).backward()
            nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
            opt.step()
        sch.step()
        mcc, auc = eval_mcc_auc(head, X_vl, y_vl, device)
        if mcc > best_mcc:
            best_mcc, best_auc, p_cnt = (mcc, auc, 0)
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        else:
            p_cnt += 1
            if patience > 0 and p_cnt >= patience:
                break
    return (best_mcc, best_auc, best_state, width)

def _save_fold_ckpt(out_dir, fi, arch, params, width, state, sc, vl_idx, mcc, auc, p_vl, y_vl_np):
    out_dir.mkdir(parents=True, exist_ok=True)
    thr_opt, thr_mcc = find_optimal_threshold(y_vl_np, p_vl)
    ck = {'model_state': state, 'params': params, 'width': width, 'arch': arch, 'fold': fi, 'val_idx': vl_idx.tolist(), 'fold_mcc': float(mcc), 'fold_auc': float(auc), 'optimal_threshold': float(thr_opt), 'optimal_threshold_mcc_on_fold_val': float(thr_mcc)}
    if arch.startswith('kan'):
        ck.update(grid_size=params['grid_size'], spline_order=params['spline_order'], dropout_p=params['dropout_p'])
    else:
        ck.update(activation=params['activation'], dropout=params.get('dropout', params.get('dropout_p', 0.0)))
    torch.save(ck, out_dir / f'fold_{fi}.pt')
    joblib.dump(sc, out_dir / f'fold_{fi}_scaler.pkl')
    return (thr_opt, thr_mcc)

def make_objective(arch, X_all_raw, y_all, device, ckpt_root, groups=None):
    y_np = y_all.numpy()
    use_groups = groups is not None

    def objective(trial):
        params = suggest_params(trial, arch)
        torch.manual_seed(SEED + trial.number)
        np.random.seed(SEED + trial.number)
        torch.cuda.manual_seed_all(SEED + trial.number)
        print(f'  >> Trial {trial.number} START  params={params}', flush=True)
        if use_groups:
            skf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
            split_iter = skf.split(X_all_raw, y_np, groups=groups)
        else:
            skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
            split_iter = skf.split(X_all_raw, y_np)
        trial_dir = ckpt_root / f'trial_{trial.number:05d}'
        mccs, aucs, fold_thrs = ([], [], [])
        for fi, (tr_idx, vl_idx) in enumerate(split_iter):
            sc = StandardScaler().fit(X_all_raw[tr_idx])
            X_tr = np.clip(sc.transform(X_all_raw[tr_idx]), -CLIP_AFTER_SCALER, CLIP_AFTER_SCALER)
            X_vl = np.clip(sc.transform(X_all_raw[vl_idx]), -CLIP_AFTER_SCALER, CLIP_AFTER_SCALER)
            X_tr_t = torch.from_numpy(X_tr).float()
            X_vl_t = torch.from_numpy(X_vl).float()
            y_tr_t = y_all[tr_idx]
            y_vl_t = y_all[vl_idx]
            mcc, auc, state, width = train_fold(arch, params, X_tr_t, y_tr_t, X_vl_t, y_vl_t, device)
            head, _ = make_head(arch, params, X_all_raw.shape[1])
            head.load_state_dict(state)
            head.to(device).eval()
            with torch.no_grad():
                lg = head(X_vl_t.to(device))
                p_vl = torch.softmax(lg, 1)[:, 1].cpu().numpy()
            thr_opt, _ = _save_fold_ckpt(trial_dir, fi, arch, params, width, state, sc, vl_idx, mcc, auc, p_vl, y_vl_t.numpy())
            del head
            torch.cuda.empty_cache()
            mccs.append(mcc)
            aucs.append(auc)
            fold_thrs.append(thr_opt)
            mean_so_far = float(np.mean(mccs))
            print(f'     fold {fi + 1}/{N_SPLITS}  mcc={mcc:.4f}  auc={auc:.4f}  thr_opt={thr_opt:.4f}  running_mean={mean_so_far:.4f}', flush=True)
            trial.report(mean_so_far, step=fi)
            if trial.should_prune():
                shutil.rmtree(trial_dir, ignore_errors=True)
                raise optuna.TrialPruned()
        mean_mcc = float(np.mean(mccs))
        std_mcc = float(np.std(mccs))
        mean_auc = float(np.mean(aucs))
        trial.set_user_attr('mean_mcc', mean_mcc)
        trial.set_user_attr('std_mcc', std_mcc)
        trial.set_user_attr('mean_auc', mean_auc)
        trial.set_user_attr('fold_mccs', mccs)
        trial.set_user_attr('fold_thrs', fold_thrs)
        trial.set_user_attr('params', params)
        json.dump({'trial': trial.number, 'params': params, 'fold_mccs': mccs, 'fold_aucs': aucs, 'fold_thrs': fold_thrs, 'mean_mcc': mean_mcc, 'std_mcc': std_mcc, 'mean_auc': mean_auc}, open(trial_dir / 'summary.json', 'w'), indent=2)
        return mean_mcc
    return objective

def _ensemble_eval_on_test(arch, trial_dir, fdir, device):
    folds = sorted(trial_dir.glob('fold_*.pt'))
    if not folds:
        return {}
    X_te = torch.load(fdir / 'test_x.pt', weights_only=False).float().numpy()
    y_te = torch.load(fdir / 'test_y.pt', weights_only=False).long().numpy()
    probs = []
    for fp in folds:
        ck = torch.load(fp, map_location='cpu', weights_only=False)
        sc = joblib.load(trial_dir / fp.name.replace('.pt', '_scaler.pkl'))
        Xt = np.clip(sc.transform(X_te), -CLIP_AFTER_SCALER, CLIP_AFTER_SCALER)
        head, _ = make_head(arch, ck['params'], Xt.shape[1])
        head.load_state_dict(ck['model_state'])
        head.to(device).eval()
        with torch.no_grad():
            pr = torch.softmax(head(torch.from_numpy(Xt).float().to(device)), 1)[:, 1].cpu().numpy()
        probs.append(pr)
        del head
        torch.cuda.empty_cache()
    p_mean = np.mean(np.stack(probs), axis=0)
    thrs_int = [float(torch.load(fp, map_location='cpu', weights_only=False)['optimal_threshold']) for fp in folds]
    thr_int = float(np.mean(thrs_int))
    out = {}
    for tag, t in [('0.5', 0.5), (f'mean_fold_thr={thr_int:.4f}', thr_int)]:
        pd_ = (p_mean >= t).astype(int)
        cm = confusion_matrix(y_te, pd_, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        out[tag] = dict(mcc=float(matthews_corrcoef(y_te, pd_)) if len(set(pd_)) > 1 else 0.0, f1=float(f1_score(y_te, pd_, average='macro')), auc=float(roc_auc_score(y_te, p_mean)), sens=float(sens), spec=float(spec), acc=float((pd_ == y_te).mean()), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True, choices=list(ARCH_SPACE))
    ap.add_argument('--features-dir', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--n-trials', type=int, default=1000)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--study-name', default=None)
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    db = out / f'{args.arch}_cv.db'
    study_name = args.study_name or f'optuna_cv_{args.arch}'
    fdir = Path(args.features_dir)
    X_tr = torch.load(fdir / 'train_x.pt', weights_only=False).float().numpy()
    X_vl = torch.load(fdir / 'val_x.pt', weights_only=False).float().numpy()
    y_tr = torch.load(fdir / 'train_y.pt', weights_only=False).long()
    y_vl = torch.load(fdir / 'val_y.pt', weights_only=False).long()
    X_all = np.concatenate([X_tr, X_vl], axis=0)
    y_all = torch.cat([y_tr, y_vl], dim=0)
    groups = None
    pid_tr = fdir / 'train_pids.npy'
    pid_vl = fdir / 'val_pids.npy'
    if pid_tr.exists() and pid_vl.exists():
        gtr = np.load(pid_tr, allow_pickle=True)
        gvl = np.load(pid_vl, allow_pickle=True)
        if len(gtr) == len(X_tr) and len(gvl) == len(X_vl):
            groups = np.concatenate([gtr, gvl])
            print(f'[{args.arch}] CV patient-level: {len(set(groups))} pacientes únicos', flush=True)
    feat_dim = X_all.shape[1]
    assert feat_dim == ARCH_SPACE[args.arch]['feat_dim']
    print(f'[{args.arch}] device={device} n_trials={args.n_trials} X={X_all.shape} Ben={int((y_all == 0).sum())} Mal={int((y_all == 1).sum())}', flush=True)
    storage = f'sqlite:///{db.resolve()}'
    sampler = TPESampler(seed=SEED, n_startup_trials=15)
    pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=2, interval_steps=1)
    study = optuna.create_study(study_name=study_name, storage=storage, direction='maximize', sampler=sampler, pruner=pruner, load_if_exists=True)
    ckpt_root = out / 'checkpoints'
    ckpt_root.mkdir(parents=True, exist_ok=True)
    csv_path = out / f'top_trials_{args.arch}.csv'

    def _dump_top_csv(st):
        import pandas as pd
        rows = []
        for rank, t in enumerate(sorted([tt for tt in st.trials if tt.value is not None and tt.state == optuna.trial.TrialState.COMPLETE], key=lambda x: x.value, reverse=True)[:30], 1):
            rows.append({'rank': rank, 'trial': t.number, 'mcc': t.value, 'std_mcc': t.user_attrs.get('std_mcc'), 'mean_auc': t.user_attrs.get('mean_auc'), **t.params})
        if rows:
            pd.DataFrame(rows).to_csv(csv_path, index=False)

    def _prune_to_topk(top_nums):
        for p in ckpt_root.glob('trial_*'):
            try:
                n = int(p.name.split('_')[1])
            except:
                continue
            if n not in top_nums:
                shutil.rmtree(p, ignore_errors=True)
    obj = make_objective(args.arch, X_all, y_all, device, ckpt_root, groups=groups)

    def cb(st, t):
        if t.state != optuna.trial.TrialState.COMPLETE:
            return
        ua = t.user_attrs
        print(f"  T{t.number:>4}  mean_mcc={t.value:.4f}  std={ua.get('std_mcc', 0):.4f}  auc={ua.get('mean_auc', 0):.4f}  | best={st.best_value:.4f} (#{st.best_trial.number})", flush=True)
        done = [tt for tt in st.trials if tt.value is not None and tt.state == optuna.trial.TrialState.COMPLETE]
        top = sorted(done, key=lambda x: x.value, reverse=True)[:TOP_K]
        _prune_to_topk({tt.number for tt in top})
        if t.number % CSV_EVERY == 0:
            _dump_top_csv(st)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()
    try:
        study.optimize(obj, n_trials=args.n_trials, callbacks=[cb], catch=(RuntimeError, ValueError), show_progress_bar=False)
    except KeyboardInterrupt:
        print('Interrumpido.')
    print(f'Search finalizada en {(time.time() - t0) / 60:.1f} min')
    _dump_top_csv(study)
    bt = study.best_trial
    print(f'\nBEST TRIAL #{bt.number}  mean_mcc={bt.value:.4f}  params={bt.params}', flush=True)
    best_dir = ckpt_root / f'trial_{bt.number:05d}'
    test_metrics = _ensemble_eval_on_test(args.arch, best_dir, fdir, device)
    for tag, m in test_metrics.items():
        print(f"TEST ENSEMBLE [{tag}]  MCC:{m['mcc']:.4f}  F1:{m['f1']:.4f}  AUC:{m['auc']:.4f}  Sens:{m['sens']:.4f}  Spec:{m['spec']:.4f}  Acc:{m['acc']:.4f}  CM[TN,FP/FN,TP]=[{m['tn']},{m['fp']}/{m['fn']},{m['tp']}]", flush=True)
    json.dump({'best_trial': bt.number, 'best_value': bt.value, 'best_params': bt.params, 'user_attrs': bt.user_attrs, 'test_ensemble_metrics': test_metrics, 'top_k': TOP_K, 'n_folds': N_SPLITS}, open(out / 'best_summary.json', 'w'), indent=2)
if __name__ == '__main__':
    main()
