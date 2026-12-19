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
CLIP_AFTER_SCALER = 10.0
TOP_K = 10
CSV_EVERY = 50
ARCH_FEATDIM = {'kan_772': 772, 'mlp_772': 772, 'kan_2308': 2308, 'mlp_2308': 2308}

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

def suggest_params(trial, arch):
    p = {}
    is_2308 = arch.endswith('_2308')
    is_kan = arch.startswith('kan')
    p['depth'] = trial.suggest_int('depth', 1, 3) if is_2308 else trial.suggest_int('depth', 1, 1)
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

def make_head(arch, params, feat_dim):
    width = [feat_dim] + [params['neurons']] * params['depth'] + [N_CLASSES]
    if arch.startswith('kan'):
        return (DropKANHead(width=width, grid_size=params['grid_size'], spline_order=params['spline_order'], dropout_p=params['dropout_p']), width)
    return (MLPHead(width=width, dropout=params.get('dropout', params.get('dropout_p', 0.0)), activation=params['activation']), width)

class WeightedBCE(nn.Module):

    def __init__(self, pos_weight):
        super().__init__()
        self.register_buffer('pw', torch.tensor([1.0, pos_weight]))

    def forward(self, logits, targets):
        return F.cross_entropy(logits, targets, weight=self.pw.to(logits.device))

def eval_proba(head, X_t, y_t, device, bs=BATCH_SIZE):
    head.eval()
    ps, ys = ([], [])
    dl = DataLoader(TensorDataset(X_t, y_t), batch_size=bs, shuffle=False)
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(device)
            ps.append(torch.softmax(head(xb), 1)[:, 1].cpu().numpy())
            ys.append(yb.numpy())
    return (np.concatenate(ps), np.concatenate(ys))

def train_and_save(arch, params, X_tr, y_tr, X_vl, y_vl, device, sc, out_dir, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    feat_dim = X_tr.shape[1]
    head, width = make_head(arch, params, feat_dim)
    head.to(device)
    loss_fn = WeightedBCE((y_tr == 0).sum().item() / max((y_tr == 1).sum().item(), 1)).to(device)
    pin = device.type == 'cuda'
    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True, drop_last=True, pin_memory=pin)
    opt = AdamW(head.parameters(), lr=params['lr'], weight_decay=params['weight_decay'])
    warm = LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=max(WARMUP_EPOCHS, 1))
    cos = CosineAnnealingLR(opt, T_max=max(max_epochs - WARMUP_EPOCHS, 1), eta_min=LR_ETA_MIN)
    sch = SequentialLR(opt, [warm, cos], milestones=[max(WARMUP_EPOCHS, 1)])
    best_mcc, best_auc, p_cnt = (-1.0, 0.0, 0)
    best_state, best_proba = (None, None)
    for ep in range(1, max_epochs + 1):
        head.train()
        for xb, yb in train_loader:
            xb, yb = (xb.to(device), yb.to(device))
            opt.zero_grad()
            loss_fn(head(xb), yb).backward()
            nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
            opt.step()
        sch.step()
        p_vl, y_v = eval_proba(head, X_vl, y_vl, device)
        pd = (p_vl >= 0.5).astype(int)
        try:
            mcc = float(matthews_corrcoef(y_v, pd)) if len(set(pd)) > 1 else 0.0
            auc = float(roc_auc_score(y_v, p_vl)) if len(set(y_v)) == 2 else 0.0
        except Exception:
            mcc, auc = (0.0, 0.0)
        if mcc > best_mcc:
            best_mcc, best_auc, p_cnt = (mcc, auc, 0)
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best_proba = p_vl
        else:
            p_cnt += 1
            if patience > 0 and p_cnt >= patience:
                break
    thr_opt, thr_mcc = find_optimal_threshold(y_vl.numpy(), best_proba)
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = {'model_state': best_state, 'params': params, 'width': width, 'arch': arch, 'val_mcc': float(best_mcc), 'val_auc': float(best_auc), 'optimal_threshold': float(thr_opt), 'optimal_threshold_mcc_on_val': float(thr_mcc)}
    if arch.startswith('kan'):
        ck.update(grid_size=params['grid_size'], spline_order=params['spline_order'], dropout_p=params['dropout_p'])
    else:
        ck.update(activation=params['activation'], dropout=params.get('dropout', params.get('dropout_p', 0.0)))
    torch.save(ck, out_dir / 'best_model.pt')
    joblib.dump(sc, out_dir / 'scaler.pkl')
    with open(out_dir / 'umbral_opt.txt', 'w') as f:
        f.write(f'{thr_opt:.6f}\n')
    return (best_mcc, best_auc, thr_opt, thr_mcc)

def make_objective(arch, X_tr_raw, y_tr, X_vl_raw, y_vl, device, ckpt_root):

    def objective(trial):
        params = suggest_params(trial, arch)
        torch.manual_seed(SEED + trial.number)
        np.random.seed(SEED + trial.number)
        torch.cuda.manual_seed_all(SEED + trial.number)
        print(f'  >> Trial {trial.number} START  params={params}', flush=True)
        sc = StandardScaler().fit(X_tr_raw)
        X_tr = np.clip(sc.transform(X_tr_raw), -CLIP_AFTER_SCALER, CLIP_AFTER_SCALER)
        X_vl = np.clip(sc.transform(X_vl_raw), -CLIP_AFTER_SCALER, CLIP_AFTER_SCALER)
        X_tr_t = torch.from_numpy(X_tr).float()
        X_vl_t = torch.from_numpy(X_vl).float()
        trial_dir = ckpt_root / f'trial_{trial.number:05d}'
        mcc, auc, thr, mcc_thr = train_and_save(arch, params, X_tr_t, y_tr, X_vl_t, y_vl, device, sc, trial_dir)
        trial.set_user_attr('val_mcc', mcc)
        trial.set_user_attr('val_auc', auc)
        trial.set_user_attr('optimal_threshold', thr)
        trial.set_user_attr('params', params)
        print(f'     val_mcc={mcc:.4f}  val_auc={auc:.4f}  thr_opt={thr:.4f}', flush=True)
        return mcc
    return objective

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True, choices=list(ARCH_FEATDIM))
    ap.add_argument('--features-dir', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--n-trials', type=int, default=1000)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--study-name', default=None)
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    db = out / f'{args.arch}_fv.db'
    study_name = args.study_name or f'optuna_fv_{args.arch}'
    fdir = Path(args.features_dir)
    X_tr = torch.load(fdir / 'train_x.pt', weights_only=False).float().numpy()
    X_vl = torch.load(fdir / 'val_x.pt', weights_only=False).float().numpy()
    y_tr = torch.load(fdir / 'train_y.pt', weights_only=False).long()
    y_vl = torch.load(fdir / 'val_y.pt', weights_only=False).long()
    feat_dim = X_tr.shape[1]
    assert feat_dim == ARCH_FEATDIM[args.arch]
    print(f'[{args.arch}] FIX-VAL device={device} n_trials={args.n_trials} train={X_tr.shape} val={X_vl.shape}', flush=True)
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
        completed = [t for t in st.trials if t.value is not None and t.state == optuna.trial.TrialState.COMPLETE]
        for rank, t in enumerate(sorted(completed, key=lambda x: x.value, reverse=True)[:30], 1):
            rows.append({'rank': rank, 'trial': t.number, 'val_mcc': t.value, 'val_auc': t.user_attrs.get('val_auc'), 'optimal_threshold': t.user_attrs.get('optimal_threshold'), **t.params})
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
    obj = make_objective(args.arch, X_tr, y_tr, X_vl, y_vl, device, ckpt_root)

    def cb(st, t):
        if t.state != optuna.trial.TrialState.COMPLETE:
            return
        ua = t.user_attrs
        print(f"  T{t.number:>4}  val_mcc={t.value:.4f}  val_auc={ua.get('val_auc', 0):.4f}  | best={st.best_value:.4f} (#{st.best_trial.number})", flush=True)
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
    print(f'Search finalizada en {(time.time() - t0) / 60:.1f} min', flush=True)
    _dump_top_csv(study)
    bt = study.best_trial
    print(f'\nBEST TRIAL #{bt.number}  val_mcc={bt.value:.4f}  params={bt.params}', flush=True)
    best_dir = ckpt_root / f'trial_{bt.number:05d}'
    test_metrics = {}
    if (fdir / 'test_x.pt').exists() and (best_dir / 'best_model.pt').exists():
        sc = joblib.load(best_dir / 'scaler.pkl')
        X_te_raw = torch.load(fdir / 'test_x.pt', weights_only=False).float().numpy()
        y_te = torch.load(fdir / 'test_y.pt', weights_only=False).long().numpy()
        X_te = np.clip(sc.transform(X_te_raw), -CLIP_AFTER_SCALER, CLIP_AFTER_SCALER)
        head, _ = make_head(args.arch, bt.params, feat_dim)
        ck = torch.load(best_dir / 'best_model.pt', map_location='cpu', weights_only=False)
        head.load_state_dict(ck['model_state'])
        head.to(device).eval()
        with torch.no_grad():
            pr = torch.softmax(head(torch.from_numpy(X_te).float().to(device)), 1)[:, 1].cpu().numpy()
        thr_opt = float(ck.get('optimal_threshold', 0.5))
        for tag, pd_ in [('thr=0.5', (pr >= 0.5).astype(int)), (f'thr={thr_opt:.4f}', (pr >= thr_opt).astype(int))]:
            cm = confusion_matrix(y_te, pd_, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            sens, spec = (tp / max(tp + fn, 1), tn / max(tn + fp, 1))
            mcc = matthews_corrcoef(y_te, pd_) if len(set(pd_)) > 1 else 0.0
            f1m = f1_score(y_te, pd_, average='macro')
            auc = roc_auc_score(y_te, pr)
            test_metrics[tag] = dict(mcc=float(mcc), f1=float(f1m), auc=float(auc), sens=float(sens), spec=float(spec), acc=float((pd_ == y_te).mean()), cm=[int(tn), int(fp), int(fn), int(tp)])
            print(f'TEST [{tag}]  MCC:{mcc:.4f}  F1:{f1m:.4f}  AUC:{auc:.4f}  Sens:{sens:.4f}  Spec:{spec:.4f}  CM=[{tn},{fp}/{fn},{tp}]', flush=True)
    json.dump({'best_trial': bt.number, 'best_val_mcc': bt.value, 'best_params': bt.params, 'user_attrs': bt.user_attrs, 'test_metrics': test_metrics, 'top_k': TOP_K}, open(out / 'best_summary.json', 'w'), indent=2)
if __name__ == '__main__':
    main()
