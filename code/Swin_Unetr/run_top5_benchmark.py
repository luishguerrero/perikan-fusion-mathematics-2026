from __future__ import annotations
import argparse
import copy
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import matthews_corrcoef, roc_auc_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
TOP5_TRIALS = [{'trial': 1758, 'opt_mcc': 0.67, 'width': [772, 8, 2], 'grid_size': 3, 'spline_order': 2, 'dropout_p': 0.5, 'lr': 0.00697, 'wd': 0.00682, 'label': 'Top1_t1758'}, {'trial': 856, 'opt_mcc': 0.658, 'width': [772, 5, 2], 'grid_size': 3, 'spline_order': 2, 'dropout_p': 0.5, 'lr': 0.00753, 'wd': 0.00383, 'label': 'Top2_t856'}, {'trial': 1408, 'opt_mcc': 0.658, 'width': [772, 4, 2], 'grid_size': 4, 'spline_order': 2, 'dropout_p': 0.5, 'lr': 0.00897, 'wd': 0.00624, 'label': 'Top3_t1408'}, {'trial': 766, 'opt_mcc': 0.657, 'width': [772, 5, 2], 'grid_size': 3, 'spline_order': 3, 'dropout_p': 0.5, 'lr': 0.0068, 'wd': 0.00661, 'label': 'Top4_t766'}, {'trial': 1895, 'opt_mcc': 0.657, 'width': [772, 5, 2], 'grid_size': 3, 'spline_order': 2, 'dropout_p': 0.5, 'lr': 0.00882, 'wd': 0.00253, 'label': 'Top5_t1895'}]
HEAD_TYPES = ['KAN_Propia', 'MLP']

class BSplineKANLayer(nn.Module):

    def __init__(self, input_dim: int, output_dim: int, grid_size: int=4, spline_order: int=3, grid_range: float=1.0):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.grid_size = grid_size
        self.spline_order = spline_order
        h = 2.0 * grid_range / grid_size
        grid = (torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h).unsqueeze(0).expand(input_dim, -1).contiguous()
        self.register_buffer('grid', grid)
        n_bases = grid_size + spline_order
        self.spline_weight = nn.Parameter(torch.empty(output_dim, input_dim, n_bases))
        self.base_weight = nn.Parameter(torch.empty(output_dim, input_dim))
        self.spline_scaler = nn.Parameter(torch.empty(output_dim, input_dim))
        nn.init.kaiming_uniform_(self.spline_weight.view(output_dim, -1))
        nn.init.kaiming_uniform_(self.base_weight)
        nn.init.kaiming_uniform_(self.spline_scaler)
        self.base_act = nn.SiLU()

    def _bspline_basis(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(-1)
        grid = self.grid.unsqueeze(0)
        bases = ((x >= grid[:, :, :-1]) & (x < grid[:, :, 1:])).float()
        for k in range(1, self.spline_order + 1):
            lnum = x - grid[:, :, :-(k + 1)]
            lden = grid[:, :, k:-1] - grid[:, :, :-(k + 1)]
            rnum = grid[:, :, k + 1:] - x
            rden = grid[:, :, k + 1:] - grid[:, :, 1:-k]
            eps = torch.finfo(lden.dtype).eps
            lden = lden.where(lden.abs() > eps, torch.ones_like(lden))
            rden = rden.where(rden.abs() > eps, torch.ones_like(rden))
            bases = lnum / lden * bases[:, :, :-1] + rnum / rden * bases[:, :, 1:]
        return bases.contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(self.base_act(x), self.base_weight)
        splines = self._bspline_basis(x)
        scaled_w = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline_out = torch.einsum('bdn,odn->bo', splines, scaled_w)
        return base_out + spline_out

class DropKANLayer(nn.Module):

    def __init__(self, input_dim: int, output_dim: int, grid_size: int=4, spline_order: int=3, grid_range: float=1.0, p: float=0.0):
        super().__init__()
        self._kan = BSplineKANLayer(input_dim, output_dim, grid_size, spline_order, grid_range)
        self.p = p
        self._drop = nn.Dropout(p=p) if p > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(self._kan.base_act(x), self._kan.base_weight)
        splines = self._kan._bspline_basis(x)
        splines_masked = self._drop(splines)
        scaled_w = self._kan.spline_weight * self._kan.spline_scaler.unsqueeze(-1)
        spline_out = torch.einsum('bdn,odn->bo', splines_masked, scaled_w)
        return base_out + spline_out

class KANHead(nn.Module):

    def __init__(self, width: List[int], grid_size: int=4, spline_order: int=3, dropout_p: float=0.0, geo_bypass_ln: bool=False, n_geo: int=4):
        super().__init__()
        self.geo_bypass_ln = bool(geo_bypass_ln)
        self.n_geo = int(n_geo)
        layers: List[nn.Module] = []
        for i in range(len(width) - 2):
            ln_dim = width[i] - self.n_geo if self.geo_bypass_ln and i == 0 else width[i]
            layers.append(nn.LayerNorm(ln_dim))
            layers.append(DropKANLayer(width[i], width[i + 1], grid_size=grid_size, spline_order=spline_order, p=dropout_p))
        layers.append(nn.LayerNorm(width[-2]))
        last = nn.Linear(width[-2], width[-1])
        nn.init.xavier_uniform_(last.weight)
        nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.geo_bypass_ln:
            return self.net(x)
        lat, geo = (x[:, :-self.n_geo], x[:, -self.n_geo:])
        h = torch.cat([self.net[0](lat), geo], dim=1)
        return self.net[1:](h)

    def param_count(self) -> int:
        return sum((p.numel() for p in self.parameters()))

class MLPHead(nn.Module):

    def __init__(self, width: List[int], dropout_p: float=0.0):
        super().__init__()
        layers: List[nn.Module] = [nn.LayerNorm(width[0])]
        for i in range(len(width) - 1):
            layers.append(nn.Linear(width[i], width[i + 1]))
            if i < len(width) - 2:
                layers.append(nn.GELU())
        self.net = nn.Sequential(*layers)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def param_count(self) -> int:
        return sum((p.numel() for p in self.parameters()))

def build_head(head_type: str, cfg: Dict, device: str, seed: int=42) -> nn.Module:
    width = cfg['width']
    dropout_p = cfg['dropout_p']
    grid_size = cfg['grid_size']
    spline_order = cfg['spline_order']
    torch.manual_seed(seed)
    if head_type == 'KAN_Propia':
        return KANHead(width, grid_size=grid_size, spline_order=spline_order, dropout_p=dropout_p).to(device)
    elif head_type == 'MLP':
        return MLPHead(width, dropout_p=dropout_p).to(device)
    else:
        raise ValueError(f"Unknown head_type: {head_type}. Only 'KAN_Propia' and 'MLP' are supported.")

class WeightedCE(nn.Module):

    def __init__(self, y_train: torch.Tensor):
        super().__init__()
        n_ben = (y_train == 0).sum().item()
        n_mal = (y_train == 1).sum().item()
        pw = torch.tensor([1.0, n_ben / max(n_mal, 1)])
        self.register_buffer('pw', pw)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets, weight=self.pw.to(logits.device))

def compute_metrics(preds: np.ndarray, labels: np.ndarray, probs: np.ndarray) -> Dict:
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec_mal = tp / max(tp + fp, 1)
    prec_ben = tn / max(tn + fn, 1)
    f1_mal = 2 * prec_mal * sens / max(prec_mal + sens, 1e-08)
    f1_ben = 2 * prec_ben * spec / max(prec_ben + spec, 1e-08)
    f1_mac = (f1_mal + f1_ben) / 2.0
    try:
        mcc = float(matthews_corrcoef(labels, preds))
    except Exception:
        mcc = float('nan')
    try:
        auc = float(roc_auc_score(labels, probs)) if len(set(labels)) == 2 else float('nan')
    except Exception:
        auc = float('nan')
    return dict(mcc=mcc, f1_macro=f1_mac, auc=auc, sensitivity=sens, specificity=spec, tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))

class EarlyStopping:

    def __init__(self, patience: int=20):
        self.patience = patience
        self.best = -np.inf
        self.counter = 0
        self.triggered = False

    def step(self, value: float) -> bool:
        if value > self.best:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered

def train_head(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, loss_fn: nn.Module, device: torch.device, lr: float, wd: float, max_epochs: int, warmup_epochs: int, patience: int, label: str='', verbose: bool=True) -> Tuple[Dict, Dict, int]:
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=max(warmup_epochs, 1))
    cosine = CosineAnnealingLR(optimizer, T_max=max(max_epochs - warmup_epochs, 1), eta_min=1e-07)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[max(warmup_epochs, 1)])
    es = EarlyStopping(patience=patience)
    best_mcc = -np.inf
    best_epoch = 0
    best_state = None
    best_m: Dict = {}
    last_m: Dict = {}
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = (xb.to(device), yb.to(device))
            optimizer.zero_grad()
            loss_fn(model(xb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        model.eval()
        vp_, vpr_, vl_ = ([], [], [])
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = (xb.to(device), yb.to(device))
                logits = model(xb)
                vp_.extend(torch.argmax(logits, 1).cpu().numpy())
                vpr_.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy())
                vl_.extend(yb.cpu().numpy())
        val_m = compute_metrics(np.array(vp_), np.array(vl_), np.array(vpr_))
        last_m = val_m.copy()
        last_m['epoch'] = epoch
        cur_mcc = val_m['mcc'] if not np.isnan(val_m['mcc']) else -1.0
        if cur_mcc > best_mcc:
            best_mcc = cur_mcc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_m = val_m.copy()
            best_m['epoch'] = epoch
            if verbose:
                print(f"  [{label}] Ep {epoch:3d}  MCC={cur_mcc:.4f}  F1={val_m['f1_macro']:.4f}  AUC={val_m['auc']:.4f}  Sens={val_m['sensitivity']:.3f}  Spec={val_m['specificity']:.3f}")
        if es.step(cur_mcc):
            if verbose:
                print(f'  [{label}] Early stop @ epoch {epoch}  (best MCC {best_mcc:.4f} @ epoch {best_epoch})')
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return (best_m, last_m, best_epoch)

def run_benchmark(args) -> None:
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'\n🖥️  Device: {device}')
    out_dir = os.path.abspath(args.output_dir)
    ckpt_dir = os.path.join(out_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    fdir = os.path.abspath(args.features_dir)
    X_tr_raw = torch.load(os.path.join(fdir, 'train_x.pt'), weights_only=False).float()
    y_tr = torch.load(os.path.join(fdir, 'train_y.pt'), weights_only=False).long()
    X_vl_raw = torch.load(os.path.join(fdir, 'val_x.pt'), weights_only=False).float()
    y_vl = torch.load(os.path.join(fdir, 'val_y.pt'), weights_only=False).long()
    scaler = StandardScaler()
    X_tr = torch.from_numpy(scaler.fit_transform(X_tr_raw.numpy())).float()
    X_vl = torch.from_numpy(scaler.transform(X_vl_raw.numpy())).float()
    print(f'  Train: {X_tr.shape}  Ben:{(y_tr == 0).sum()}  Mal:{(y_tr == 1).sum()}')
    print(f'  Val  : {X_vl.shape}  Ben:{(y_vl == 0).sum()}  Mal:{(y_vl == 1).sum()}')
    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(X_vl, y_vl), batch_size=args.batch_size, shuffle=False)
    loss_fn = WeightedCE(y_tr).to(device)
    all_results = []
    for cfg in TOP5_TRIALS:
        for head_type in HEAD_TYPES:
            run_label = f"{cfg['label']}_{head_type}_w{cfg['width'][1]}"
            print(f"\n{'=' * 60}")
            print(f'  {run_label}')
            print(f"  Width={cfg['width']}  G={cfg['grid_size']}  k={cfg['spline_order']}  p={cfg['dropout_p']}")
            print(f"  lr={cfg['lr']:.4e}  wd={cfg['wd']:.4e}")
            print(f"{'=' * 60}")
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            model = build_head(head_type, cfg, str(device), seed=args.seed)
            n_params = model.param_count()
            print(f'  Parameters: {n_params:,}')
            best_m, last_m, best_epoch = train_head(model, train_loader, val_loader, loss_fn, device, lr=cfg['lr'], wd=cfg['wd'], max_epochs=args.max_epochs, warmup_epochs=args.warmup_epochs, patience=args.patience, label=run_label, verbose=True)
            run_ckpt_dir = os.path.join(ckpt_dir, run_label)
            os.makedirs(run_ckpt_dir, exist_ok=True)
            best_ckpt = os.path.join(run_ckpt_dir, 'best_model.pt')
            last_ckpt = os.path.join(run_ckpt_dir, 'last_model.pt')
            torch.save({'model_state': model.state_dict(), 'config': cfg, 'head': head_type, 'best_epoch': best_epoch, 'val_metrics': best_m}, best_ckpt)
            if last_m:
                last_state_path = os.path.join(run_ckpt_dir, 'last_model.pt')
                torch.save({'model_state': model.state_dict(), 'config': cfg, 'head': head_type, 'last_epoch': last_m.get('epoch', -1), 'val_metrics': last_m}, last_state_path)
            result = {'label': run_label, 'head': head_type, 'trial': cfg['trial'], 'opt_mcc': cfg['opt_mcc'], 'width': cfg['width'], 'grid_size': cfg['grid_size'], 'spline_order': cfg['spline_order'], 'dropout_p': cfg['dropout_p'], 'lr': cfg['lr'], 'wd': cfg['wd'], 'best_epoch': best_epoch, 'n_params': n_params, 'best_ckpt': best_ckpt, 'last_ckpt': last_ckpt, **{f'val_{k}': v for k, v in best_m.items()}}
            all_results.append(result)
    all_results.sort(key=lambda r: r.get('val_mcc', -99), reverse=True)
    hdr = f"{'Label':<45} {'Head':<14} {'OptMCC':>7}  {'ValMCC':>7}  {'F1mac':>7}  {'AUC':>7}  {'Sens':>6}  {'Spec':>6}  {'BestEp':>7}  {'Params':>10}"
    sep = '=' * len(hdr)
    print(f'\n{sep}')
    print(f'  {hdr}')
    print(f"  {'-' * len(hdr)}")
    for r in all_results:
        print(f"  {r['label']:<45} {r['head']:<14} {r['opt_mcc']:>7.4f}  {r.get('val_mcc', float('nan')):>7.4f}  {r.get('val_f1_macro', float('nan')):>7.4f}  {r.get('val_auc', float('nan')):>7.4f}  {r.get('val_sensitivity', float('nan')):>6.3f}  {r.get('val_specificity', float('nan')):>6.3f}  {r.get('best_epoch', -1):>7d}  {r['n_params']:>10,}")
    print(f'  {sep}')
    top3 = sorted(all_results, key=lambda r: (r.get('val_f1_macro', -99), r.get('val_auc', -99)), reverse=True)[:3]
    print(f"\n{'=' * 60}")
    print('  TOP-3 GLOBAL (by F1-macro then AUC on validation):')
    for rank, r in enumerate(top3, 1):
        print(f"\n  {rank}. {r['label']}")
        print(f"     MCC   : {r.get('val_mcc', float('nan')):.4f}")
        print(f"     F1    : {r.get('val_f1_macro', float('nan')):.4f}")
        print(f"     AUC   : {r.get('val_auc', float('nan')):.4f}")
        print(f"     Sens  : {r.get('val_sensitivity', float('nan')):.3f}")
        print(f"     Spec  : {r.get('val_specificity', float('nan')):.3f}")
        print(f"     Ep    : {r.get('best_epoch', -1)}")
        print(f"     Ckpt  : {r.get('best_ckpt', '')}")
    results_path = os.path.join(out_dir, 'benchmark_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f'\n  Results saved to: {results_path}')
    print(f'  Checkpoints in  : {ckpt_dir}')

def main():
    p = argparse.ArgumentParser(description='Top-5 Optuna benchmark: KAN_Propia vs MLP with matched dropout')
    p.add_argument('--features-dir', required=True, help='Directory with train_x.pt, train_y.pt, val_x.pt, val_y.pt')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--max-epochs', type=int, default=150)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--warmup-epochs', type=int, default=10)
    p.add_argument('--patience', type=int, default=25, help='Early stopping patience (MCC criterion)')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    run_benchmark(args)
if __name__ == '__main__':
    main()
