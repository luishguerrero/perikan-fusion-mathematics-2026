from __future__ import annotations
import argparse
import copy
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, TensorDataset, Subset
from sklearn.metrics import matthews_corrcoef, balanced_accuracy_score, roc_auc_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False
    warnings.warn('matplotlib/seaborn no disponibles — se omitirán los gráficos.')
os.environ['KAN_SAVE_FIG'] = '0'
os.environ['KAN_DISABLE_SAVE'] = '1'
CLS_NAMES = ['Ben', 'Mal']
INPUT_DIM = 772
N_CLASSES = 2
ARCHITECTURES = [[772, 32, 2], [772, 64, 2], [772, 128, 64, 2], [772, 64, 32, 2], [772, 64, 8, 2]]
LR_GRID = [0.001, 0.0001]
HEAD_TYPES = ['KAN_Propia', 'PyKAN', 'MLP']
LOSS_TYPES = ['WeightedBCE']
BSPLINE_GRID = 10
BSPLINE_K = 3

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
        self._kan = BSplineKANLayer(input_dim, output_dim, grid_size=grid_size, spline_order=spline_order, grid_range=grid_range)
        self.p = p
        self._drop = nn.Dropout(p=p) if p > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(self._kan.base_act(x), self._kan.base_weight)
        splines = self._kan._bspline_basis(x)
        splines_masked = self._drop(splines)
        scaled_w = self._kan.spline_weight * self._kan.spline_scaler.unsqueeze(-1)
        spline_out = torch.einsum('bdn,odn->bo', splines_masked, scaled_w)
        return base_out + spline_out

class DropKANHead(nn.Module):

    def __init__(self, width: List[int], grid_size: int=BSPLINE_GRID, spline_order: int=BSPLINE_K, dropout_p: float=0.0):
        super().__init__()
        layers: List[nn.Module] = []
        for i in range(len(width) - 2):
            layers.append(nn.LayerNorm(width[i]))
            layers.append(DropKANLayer(width[i], width[i + 1], grid_size=grid_size, spline_order=spline_order, p=dropout_p))
        layers.append(nn.LayerNorm(width[-2]))
        last_linear = nn.Linear(width[-2], width[-1])
        nn.init.xavier_uniform_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)
        layers.append(last_linear)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def param_count(self) -> int:
        return sum((p.numel() for p in self.parameters()))

def _build_mlp(width: List[int]) -> nn.Sequential:
    layers = [nn.LayerNorm(width[0])]
    for i in range(len(width) - 1):
        layers.append(nn.Linear(width[i], width[i + 1]))
        if i < len(width) - 2:
            layers.append(nn.GELU())
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return net

class MLPHead(nn.Module):

    def __init__(self, width: List[int]):
        super().__init__()
        self.net = _build_mlp(width)

    def forward(self, x):
        return self.net(x)

    def param_count(self):
        return sum((p.numel() for p in self.parameters()))

class BSplineKANHead(nn.Module):

    def __init__(self, width: List[int], grid_size: int=BSPLINE_GRID, spline_order: int=BSPLINE_K):
        super().__init__()
        layers = []
        for i in range(len(width) - 2):
            layers.append(nn.LayerNorm(width[i]))
            layers.append(BSplineKANLayer(width[i], width[i + 1], grid_size=grid_size, spline_order=spline_order))
        layers.append(nn.LayerNorm(width[-2]))
        layers.append(nn.Linear(width[-2], width[-1]))
        nn.init.xavier_uniform_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def param_count(self):
        return sum((p.numel() for p in self.parameters()))

class PyKANHead(nn.Module):

    def __init__(self, width: List[int], grid: int=5, k: int=BSPLINE_K, seed: int=42, device: str='cpu'):
        super().__init__()
        import contextlib, io
        from kan import KAN
        with contextlib.redirect_stdout(io.StringIO()):
            self.kan = KAN(width=width, grid=grid, k=k, seed=seed, device=device)
        self._dev = device

    def forward(self, x):
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            return self.kan(x)

    def parameters(self, recurse=True):
        return self.kan.parameters(recurse)

    def state_dict(self, **kw):
        return self.kan.state_dict(**kw)

    def load_state_dict(self, sd, **kw):
        return self.kan.load_state_dict(sd, **kw)

    def train(self, mode=True):
        self.kan.train(mode)
        return self

    def eval(self):
        self.kan.eval()
        return self

    def to(self, *a, **kw):
        self.kan.to(*a, **kw)
        return self

    def param_count(self):
        return sum((p.numel() for p in self.kan.parameters()))

def build_head(head_type: str, width: List[int], device: str='cpu', seed: int=42, pykan_grid: int=5) -> nn.Module:
    if head_type == 'MLP':
        return MLPHead(width).to(device)
    elif head_type == 'KAN_Propia':
        return BSplineKANHead(width).to(device)
    elif head_type == 'PyKAN':
        return PyKANHead(width, grid=pykan_grid, seed=seed, device=device)
    elif head_type == 'DropKAN':
        return DropKANHead(width, grid_size=BSPLINE_GRID, dropout_p=0.0).to(device)
    else:
        raise ValueError(f'head_type desconocido: {head_type}')

class FocalLoss(nn.Module):

    def __init__(self, alpha: float=0.5, gamma: float=2.0, reduction: str='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        alpha_t = torch.where(targets == 1, torch.tensor(self.alpha, device=logits.device), torch.tensor(1.0 - self.alpha, device=logits.device))
        ce = F.cross_entropy(logits, targets, reduction='none')
        focal = alpha_t * (1.0 - p_t) ** self.gamma * ce
        return focal.mean() if self.reduction == 'mean' else focal.sum()

class WeightedBCE(nn.Module):

    def __init__(self, pos_weight: float=1.0):
        super().__init__()
        self.register_buffer('pw', torch.tensor([1.0, pos_weight]))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets, weight=self.pw.to(logits.device))

def build_loss(loss_type: str, y_train: torch.Tensor) -> nn.Module:
    n_ben = (y_train == 0).sum().item()
    n_mal = (y_train == 1).sum().item()
    pos_weight = n_ben / max(n_mal, 1)
    if loss_type == 'CE':
        return nn.CrossEntropyLoss()
    elif loss_type == 'Focal':
        return FocalLoss(alpha=0.5, gamma=2.0)
    elif loss_type == 'WeightedBCE':
        return WeightedBCE(pos_weight=pos_weight)
    else:
        raise ValueError(f'loss_type desconocido: {loss_type}')

def compute_metrics(preds: np.ndarray, true_y: np.ndarray, probs: np.ndarray, threshold: float=0.5) -> Dict[str, float]:
    preds = np.asarray(preds, dtype=int)
    true_y = np.asarray(true_y, dtype=int)
    probs = np.asarray(probs, dtype=float)
    cm = confusion_matrix(true_y, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision_mal = tp / max(tp + fp, 1)
    precision_ben = tn / max(tn + fn, 1)
    f1_mal = 2 * precision_mal * sensitivity / max(precision_mal + sensitivity, 1e-08)
    f1_ben = 2 * precision_ben * specificity / max(precision_ben + specificity, 1e-08)
    f1_macro = (f1_mal + f1_ben) / 2.0
    g_mean = np.sqrt(sensitivity * specificity)
    try:
        mcc = matthews_corrcoef(true_y, preds)
    except Exception:
        mcc = float('nan')
    try:
        bal_acc = balanced_accuracy_score(true_y, preds)
    except Exception:
        bal_acc = float('nan')
    try:
        auc = roc_auc_score(true_y, probs) if len(set(true_y)) == 2 else float('nan')
    except Exception:
        auc = float('nan')
    best_mcc_thr, best_mcc_val = (0.5, mcc)
    for thr in np.linspace(0.05, 0.95, 91):
        p_thr = (probs >= thr).astype(int)
        try:
            m = matthews_corrcoef(true_y, p_thr)
            if m > best_mcc_val:
                best_mcc_val = m
                best_mcc_thr = float(thr)
        except Exception:
            pass
    acc = (preds == true_y).mean()
    return {'mcc': float(mcc), 'mcc_opt_thr': float(best_mcc_thr), 'mcc_opt': float(best_mcc_val), 'bal_acc': float(bal_acc), 'g_mean': float(g_mean), 'f1_macro': float(f1_macro), 'f1_Ben': float(f1_ben), 'f1_Mal': float(f1_mal), 'auc': float(auc), 'acc': float(acc), 'sensitivity': float(sensitivity), 'specificity': float(specificity), 'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn), 'confusion_matrix': cm.tolist()}

def find_optimal_threshold_f1(true_y: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    best_t, best_f1 = (0.5, 0.0)
    for thr in np.linspace(0.05, 0.95, 91):
        preds = (probs >= thr).astype(int)
        try:
            f1 = f1_score(true_y, preds, average='macro', zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(thr)
        except Exception:
            pass
    return (best_t, best_f1)

class EarlyStopping:

    def __init__(self, patience: int=10, mode: str='max'):
        self.patience = patience
        self.mode = mode
        self.best = -np.inf if mode == 'max' else np.inf
        self.counter = 0
        self.triggered = False

    def step(self, value: float) -> bool:
        improved = self.mode == 'max' and value > self.best or (self.mode == 'min' and value < self.best)
        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered

def run_one_experiment(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, loss_fn: nn.Module, device: torch.device, max_epochs: int, lr: float, warmup_epochs: int, patience: int, run_label: str='', verbose: bool=True) -> Tuple[Dict, List[Dict], List[Dict]]:
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-05)
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=max(warmup_epochs, 1))
    cosine = CosineAnnealingLR(optimizer, T_max=max(max_epochs - warmup_epochs, 1), eta_min=1e-07)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[max(warmup_epochs, 1)])
    es = EarlyStopping(patience=patience, mode='max')
    best_mcc = -np.inf
    best_epoch = 0
    best_state = None
    best_val_m = {}
    last_state = None
    last_val_m = {}
    train_history = []
    val_history = []
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        tp_, tl_, tpr_ = ([], [], [])
        for x, y in train_loader:
            x, y = (x.to(device), y.to(device))
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item()
            with torch.no_grad():
                tp_.extend(torch.argmax(logits, 1).cpu().numpy())
                tpr_.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy())
                tl_.extend(y.cpu().numpy())
        scheduler.step()
        tr_m = compute_metrics(tp_, tl_, tpr_)
        tr_m['loss'] = tr_loss / max(len(train_loader), 1)
        tr_m['epoch'] = epoch
        model.eval()
        vl_loss = 0.0
        vp_, vl__, vpr_ = ([], [], [])
        with torch.no_grad():
            for x, y in val_loader:
                x, y = (x.to(device), y.to(device))
                logits = model(x)
                vl_loss += loss_fn(logits, y).item()
                vp_.extend(torch.argmax(logits, 1).cpu().numpy())
                vpr_.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy())
                vl__.extend(y.cpu().numpy())
        val_m = compute_metrics(vp_, vl__, vpr_)
        val_m['loss'] = vl_loss / max(len(val_loader), 1)
        val_m['epoch'] = epoch
        elapsed = time.time() - t0
        lr_cur = optimizer.param_groups[0]['lr']
        auc_s = f"{val_m['auc']:.4f}" if not np.isnan(val_m['auc']) else 'N/A'
        mcc_s = f"{val_m['mcc']:.4f}" if not np.isnan(val_m['mcc']) else 'N/A'
        if verbose:
            pfx = f'[{run_label}] ' if run_label else ''
            print(f'\n{pfx}Epoch {epoch:3d}/{max_epochs} | {elapsed:.2f}s | LR={lr_cur:.2e}')
            print(f"  TRAIN → Loss:{tr_m['loss']:.4f}  F1:{tr_m['f1_macro']:.4f}  Acc:{tr_m['acc']:.4f}  MCC:{tr_m['mcc']:.4f}")
            print(f"  VAL   → Loss:{val_m['loss']:.4f}  F1:{val_m['f1_macro']:.4f}  AUC:{auc_s}  Acc:{val_m['acc']:.4f}")
            print(f"  VAL   → Sens:{val_m['sensitivity']:.3f}  Spec:{val_m['specificity']:.3f}  BenF1:{val_m['f1_Ben']:.3f}  MalF1:{val_m['f1_Mal']:.3f}")
            print(f"  VAL   → MCC:{mcc_s}  G-mean:{val_m['g_mean']:.4f}  BalAcc:{val_m['bal_acc']:.4f}")
        cur_mcc = val_m['mcc'] if not np.isnan(val_m['mcc']) else -1.0
        if cur_mcc > best_mcc:
            best_mcc = cur_mcc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_val_m = copy.deepcopy(val_m)
            if verbose:
                print(f"  🏆 Best MCC: {best_mcc:.4f}  (F1-macro:{val_m['f1_macro']:.4f}  AUC:{auc_s})")
        last_state = copy.deepcopy(model.state_dict())
        last_val_m = copy.deepcopy(val_m)
        train_history.append(tr_m)
        val_history.append(val_m)
        if es.step(cur_mcc):
            if verbose:
                print(f'\n  ⏹️  Early stopping at epoch {epoch} (best MCC {best_mcc:.4f} @ epoch {best_epoch})')
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    best_val_m['best_epoch'] = best_epoch
    last_val_m['last_epoch'] = epoch
    return (best_val_m, last_val_m, last_state, train_history, val_history)

def run_experiment(cfg: Dict, features_dir: str, output_dir: str, device: torch.device, batch_size: int, max_epochs: int, warmup_epochs: int, patience: int, seed: int, verbose: bool=True, pykan_max_epochs: int=0, pykan_grid: int=5) -> Dict:
    head_type = cfg['head']
    width = cfg['width']
    lr = cfg['lr']
    loss_type = cfg['loss']
    exp_label = cfg['label']
    eff_epochs = max_epochs
    if head_type == 'PyKAN' and pykan_max_epochs > 0:
        eff_epochs = pykan_max_epochs
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    X_train = torch.load(os.path.join(features_dir, 'train_x.pt'), weights_only=False).float()
    y_train = torch.load(os.path.join(features_dir, 'train_y.pt'), weights_only=False).long()
    X_val = torch.load(os.path.join(features_dir, 'val_x.pt'), weights_only=False).float()
    y_val = torch.load(os.path.join(features_dir, 'val_y.pt'), weights_only=False).long()
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train = torch.from_numpy(scaler.fit_transform(X_train.numpy())).float()
    X_val = torch.from_numpy(scaler.transform(X_val.numpy())).float()
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    model = build_head(head_type, width, device=str(device), seed=seed, pykan_grid=pykan_grid)
    loss_fn = build_loss(loss_type, y_train).to(device)
    n_params = sum((p.numel() for p in model.parameters()))
    safe_label = exp_label.replace(' ', '_').replace('/', '-').replace(',', '')
    ckpt_dir = os.path.join(output_dir, 'checkpoints', head_type, safe_label)
    os.makedirs(ckpt_dir, exist_ok=True)
    if verbose:
        print('\n' + '=' * 70)
        print(f'  {exp_label}')
        print(f'  Head:{head_type}  Width:{width}  LR:{lr:.1e}  Loss:{loss_type}')
        print(f'  Parámetros: {n_params:,}')
        print(f'  Checkpoint dir: {ckpt_dir}')
        print('=' * 70)
    best_val_m, last_val_m, last_state, train_hist, val_hist = run_one_experiment(model, train_loader, val_loader, loss_fn, device, eff_epochs, lr, warmup_epochs, patience, exp_label, verbose)
    ckpt_path = os.path.join(ckpt_dir, 'best_model.pt')
    torch.save({'model_state': model.state_dict(), 'config': {'head': head_type, 'width': width, 'lr': lr, 'loss': loss_type, 'n_params': n_params, 'label': exp_label}, 'best_epoch': best_val_m.get('best_epoch', -1), 'val_metrics': best_val_m}, ckpt_path)
    if verbose:
        print(f'  💾 Best model guardado → {ckpt_path}')
    last_ckpt_path = os.path.join(ckpt_dir, 'last_model.pt')
    torch.save({'model_state': last_state, 'config': {'head': head_type, 'width': width, 'lr': lr, 'loss': loss_type, 'n_params': n_params, 'label': exp_label}, 'last_epoch': last_val_m.get('last_epoch', -1), 'val_metrics': last_val_m}, last_ckpt_path)
    if verbose:
        print(f'  💾 Last model guardado → {last_ckpt_path}')
    hist_path = os.path.join(ckpt_dir, 'training_history.json')
    with open(hist_path, 'w') as f:
        json.dump({'train': train_hist, 'val': val_hist}, f, indent=2)
    result = {'label': exp_label, 'head': head_type, 'width': width, 'lr': lr, 'loss': loss_type, 'n_params': n_params, 'checkpoint': ckpt_path, **{f'val_{k}': v for k, v in best_val_m.items()}, 'train_history': train_hist, 'val_history': val_hist}
    return result

def run_cv_experiment(cfg: Dict, X: torch.Tensor, y: torch.Tensor, device: torch.device, batch_size: int, max_epochs: int, warmup_epochs: int, patience: int, n_folds: int, n_reps: int, seed: int, verbose: bool=False, pykan_grid: int=5) -> Dict:
    head_type = cfg['head']
    width = cfg['width']
    lr = cfg['lr']
    loss_type = cfg['loss']
    all_metrics = []
    for rep in range(n_reps):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed + rep)
        y_np = y.numpy().astype(int)
        for fold, (tr_idx, vl_idx) in enumerate(skf.split(X.numpy(), y_np)):
            fold_seed = seed + rep * 100 + fold
            torch.manual_seed(fold_seed)
            np.random.seed(fold_seed)
            X_tr = X[tr_idx]
            y_tr = y[tr_idx]
            X_vl = X[vl_idx]
            y_vl = y[vl_idx]
            from sklearn.preprocessing import StandardScaler
            _sc = StandardScaler()
            X_tr = torch.from_numpy(_sc.fit_transform(X_tr.numpy())).float()
            X_vl = torch.from_numpy(_sc.transform(X_vl.numpy())).float()
            tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True, drop_last=True)
            vl_loader = DataLoader(TensorDataset(X_vl, y_vl), batch_size=batch_size, shuffle=False)
            model = build_head(head_type, width, device=str(device), seed=fold_seed, pykan_grid=pykan_grid)
            loss_fn = build_loss(loss_type, y_tr).to(device)
            run_label = f"{cfg['label']} rep{rep + 1}/fold{fold + 1}"
            best_val_m, _, _, _, _ = run_one_experiment(model, tr_loader, vl_loader, loss_fn, device, max_epochs, lr, warmup_epochs, patience, run_label, verbose)
            all_metrics.append(best_val_m)
            print(f"  CV {run_label} → MCC:{best_val_m.get('mcc', 'nan'):.4f}  F1:{best_val_m.get('f1_macro', 'nan'):.4f}  AUC:{best_val_m.get('auc', 'nan'):.4f}  Sens:{best_val_m.get('sensitivity', 'nan'):.3f}  Spec:{best_val_m.get('specificity', 'nan'):.3f}")
    scalar_keys = ['mcc', 'f1_macro', 'f1_Ben', 'f1_Mal', 'auc', 'bal_acc', 'g_mean', 'sensitivity', 'specificity', 'acc']
    agg = {}
    for k in scalar_keys:
        vals = [m[k] for m in all_metrics if not np.isnan(m.get(k, np.nan))]
        if vals:
            agg[f'{k}_mean'] = float(np.mean(vals))
            agg[f'{k}_std'] = float(np.std(vals))
            agg[f'{k}_min'] = float(np.min(vals))
            agg[f'{k}_max'] = float(np.max(vals))
    return {'label': cfg['label'], 'head': head_type, 'width': width, 'lr': lr, 'loss': loss_type, 'n_folds': n_folds, 'n_reps': n_reps, 'n_runs': len(all_metrics), **agg, 'all_fold_metrics': all_metrics}

def _optuna_train_loop(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, loss_fn: nn.Module, device: torch.device, lr: float, max_epochs: int, warmup_epochs: int, patience: int, trial, weight_decay: float=1e-05) -> float:
    import optuna
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=max(warmup_epochs, 1))
    cosine = CosineAnnealingLR(optimizer, T_max=max(max_epochs - warmup_epochs, 1), eta_min=1e-07)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[max(warmup_epochs, 1)])
    es = EarlyStopping(patience=patience, mode='max')
    best_mcc = -np.inf
    for epoch in range(1, max_epochs + 1):
        model.train()
        for x_b, y_b in train_loader:
            x_b, y_b = (x_b.to(device), y_b.to(device))
            optimizer.zero_grad()
            loss = loss_fn(model(x_b), y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        model.eval()
        vp_, vl_, vpr_ = ([], [], [])
        with torch.no_grad():
            for x_b, y_b in val_loader:
                x_b, y_b = (x_b.to(device), y_b.to(device))
                logits = model(x_b)
                vp_.extend(torch.argmax(logits, 1).cpu().numpy())
                vpr_.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy())
                vl_.extend(y_b.cpu().numpy())
        val_mcc = float(matthews_corrcoef(np.array(vl_), np.array(vp_)))
        if np.isnan(val_mcc):
            val_mcc = -1.0
        best_mcc = max(best_mcc, val_mcc)
        trial.report(val_mcc, step=epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned(f'Pruned at epoch {epoch} (val_MCC={val_mcc:.4f})')
        if es.step(val_mcc):
            break
    return best_mcc

def make_optuna_objective(features_dir: str, batch_size: int=64, max_epochs: int=100, warmup_epochs: int=10, patience: int=25, seed: int=42, input_dim: int=INPUT_DIM, n_classes: int=N_CLASSES, search_space: str='both'):
    from sklearn.preprocessing import StandardScaler
    X_tr_raw = torch.load(os.path.join(features_dir, 'train_x.pt'), weights_only=False).float()
    y_tr = torch.load(os.path.join(features_dir, 'train_y.pt'), weights_only=False).long()
    X_vl_raw = torch.load(os.path.join(features_dir, 'val_x.pt'), weights_only=False).float()
    y_vl = torch.load(os.path.join(features_dir, 'val_y.pt'), weights_only=False).long()
    scaler = StandardScaler()
    X_tr = torch.from_numpy(scaler.fit_transform(X_tr_raw.numpy())).float()
    X_vl = torch.from_numpy(scaler.transform(X_vl_raw.numpy())).float()
    num_gpus = torch.cuda.device_count()

    def objective(trial) -> float:
        if num_gpus > 1:
            gpu_id = trial.number % num_gpus
            device = torch.device(f'cuda:{gpu_id}')
        else:
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        if search_space == 'both':
            model_type = trial.suggest_categorical('model_type', ['KAN', 'MLP'])
        else:
            model_type = search_space
        lr = trial.suggest_float('lr', 1e-05, 0.01, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-05, 0.01, log=True)
        if model_type == 'KAN':
            depth = trial.suggest_int('depth', 1, 3)
            neurons = trial.suggest_int('neurons', 3, 32)
            grid_size = trial.suggest_int('grid_size', 3, 10)
            spline_order = trial.suggest_categorical('spline_order', [2, 3])
            dropout_p = trial.suggest_float('dropout_p', 0.0, 0.5, step=0.05)
            width = [input_dim] + [neurons] * depth + [n_classes]
            model = DropKANHead(width=width, grid_size=grid_size, spline_order=spline_order, dropout_p=dropout_p).to(device)
        else:
            hidden_dim = trial.suggest_int('hidden_dim', 3, 32)
            dropout = trial.suggest_float('dropout', 0.0, 0.5, step=0.05)
            activation = trial.suggest_categorical('activation', ['relu', 'gelu'])
            layers = [nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.ReLU() if activation == 'relu' else nn.GELU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(hidden_dim, n_classes))
            model = nn.Sequential(*layers).to(device)
            for m in model.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        trial_seed = seed + trial.number
        torch.manual_seed(trial_seed)
        np.random.seed(trial_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(trial_seed)
        train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(trial_seed), pin_memory=True, num_workers=4)
        val_loader = DataLoader(TensorDataset(X_vl, y_vl), batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=4)
        loss_fn = build_loss('WeightedBCE', y_tr).to(device)
        best_val_mcc = _optuna_train_loop(model=model, train_loader=train_loader, val_loader=val_loader, loss_fn=loss_fn, device=device, lr=lr, max_epochs=max_epochs, warmup_epochs=warmup_epochs, patience=patience, trial=trial, weight_decay=weight_decay)
        trial.set_user_attr('model_type', model_type)
        trial.set_user_attr('n_params', sum((p.numel() for p in model.parameters())))
        trial.set_user_attr('gpu', str(device))
        return best_val_mcc
    return objective

def plot_training_curves(result: Dict, out_dir: str) -> None:
    if not HAS_PLOT:
        return
    label = result['label'].replace(' ', '_').replace('/', '-')
    th = result.get('val_history', [])
    vh = result.get('val_history', [])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    epochs = [m['epoch'] for m in vh]
    for ax, key, title in zip(axes, ['mcc', 'f1_macro', 'auc'], ['MCC', 'F1-macro', 'AUC']):
        tr_vals = [result['train_history'][i].get(key, 0) for i in range(len(result['train_history']))]
        vl_vals = [m.get(key, 0) for m in vh]
        ax.plot(epochs[:len(tr_vals)], tr_vals, label='Train', alpha=0.7)
        ax.plot(epochs[:len(vl_vals)], vl_vals, label='Val', alpha=0.9)
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.suptitle(result['label'], fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{label}_curves.png'), dpi=120, bbox_inches='tight')
    plt.close()

def plot_confusion_matrix(cm: List[List[int]], label: str, out_dir: str) -> None:
    if not HAS_PLOT:
        return
    fig, ax = plt.subplots(figsize=(5, 4))
    cm_arr = np.array(cm)
    sns.heatmap(cm_arr, annot=True, fmt='d', cmap='Blues', xticklabels=CLS_NAMES, yticklabels=CLS_NAMES, ax=ax)
    ax.set_title(f'Confusion Matrix\n{label}')
    ax.set_ylabel('True')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    safe = label.replace(' ', '_').replace('/', '-')
    plt.savefig(os.path.join(out_dir, f'{safe}_cm.png'), dpi=120, bbox_inches='tight')
    plt.close()

def plot_comparison_bar(results: List[Dict], metric: str, out_dir: str, use_cv: bool=False) -> None:
    if not HAS_PLOT or not results:
        return
    key = f'{metric}_mean' if use_cv else f'val_{metric}'
    labels = [r['label'] for r in results]
    values = [r.get(key, 0) for r in results]
    errs = [r.get(f'{metric}_std', 0) for r in results] if use_cv else None
    colors = ['#2196F3' if r['head'] == 'MLP' else '#4CAF50' if r['head'] == 'KAN_Propia' else '#FF9800' for r in results]
    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.8), 5))
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, alpha=0.85, yerr=errs, capsize=4 if errs else 0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel(metric.upper())
    ax.set_title(f'Comparativa {metric.upper()} — KAN vs MLP')
    ax.grid(axis='y', alpha=0.3)
    from matplotlib.patches import Patch
    handles = [Patch(color='#4CAF50', label='KAN Propia'), Patch(color='#FF9800', label='PyKAN'), Patch(color='#2196F3', label='MLP')]
    ax.legend(handles=handles, loc='lower right', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'comparison_{metric}.png'), dpi=120, bbox_inches='tight')
    plt.close()

def results_to_table(results: List[Dict], use_cv: bool=False) -> List[Dict]:
    rows = []
    pfx = '' if use_cv else 'val_'
    for r in results:
        row = {'Label': r['label'], 'Head': r['head'], 'Width': str(r['width']), 'LR': r['lr'], 'Loss': r['loss'], 'N_Params': r.get('n_params', 'N/A')}
        for k in ['mcc', 'f1_macro', 'f1_Ben', 'f1_Mal', 'auc', 'bal_acc', 'g_mean', 'sensitivity', 'specificity', 'acc']:
            if use_cv:
                row[k] = r.get(f'{k}_mean', float('nan'))
                row[f'{k}_std'] = r.get(f'{k}_std', float('nan'))
            else:
                row[k] = r.get(f'{pfx}{k}', float('nan'))
        if use_cv:
            row['n_runs'] = r.get('n_runs', 'N/A')
        rows.append(row)
    return rows

def save_table(rows: List[Dict], path: str) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f'  💾 Tabla guardada → {path}')
    csv_path = path.replace('.json', '.csv')
    if rows:
        keys = list(rows[0].keys())
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write(','.join((str(k) for k in keys)) + '\n')
            for row in rows:
                f.write(','.join((str(row.get(k, '')) for k in keys)) + '\n')
        print(f'  💾 CSV guardado   → {csv_path}')

def print_summary_table(rows: List[Dict], use_cv: bool=False) -> None:
    rows_sorted = sorted(rows, key=lambda r: r.get('mcc', -1), reverse=True)
    print('\n' + '=' * 120)
    hdr_std = '±std' if use_cv else '   '
    print(f"  {'Label':<35} {'Head':<12} {'Width':<22} {'LR':>7}  {'MCC':>7}{hdr_std}  {'F1-mac':>7}{hdr_std}  {'AUC':>7}  {'Sens':>6}  {'Spec':>6}  {'BenF1':>6}  {'MalF1':>6}")
    print('-' * 120)
    for row in rows_sorted:
        mcc_s = f"{row.get('mcc', float('nan')):6.4f}"
        f1_s = f"{row.get('f1_macro', float('nan')):6.4f}"
        auc_s = f"{row.get('auc', float('nan')):6.4f}"
        sens_s = f"{row.get('sensitivity', float('nan')):5.3f}"
        spec_s = f"{row.get('specificity', float('nan')):5.3f}"
        ben_s = f"{row.get('f1_Ben', float('nan')):5.3f}"
        mal_s = f"{row.get('f1_Mal', float('nan')):5.3f}"
        std_s = f"±{row.get('mcc_std', 0):4.3f}" if use_cv else '      '
        f1std = f"±{row.get('f1_macro_std', 0):4.3f}" if use_cv else '      '
        print(f"  {row.get('Label', ''):<35} {row.get('Head', ''):<12} {str(row.get('Width', '')):<22} {row.get('LR', 0):7.1e}  {mcc_s}{std_s}  {f1_s}{f1std}  {auc_s}  {sens_s}  {spec_s}  {ben_s}  {mal_s}")
    print('=' * 120)

def check_pykan() -> bool:
    try:
        from kan import KAN
        return True
    except ImportError:
        return False

def build_experiment_grid(head_types: List[str], architectures: List[List[int]], lr_grid: List[float], loss_types: List[str], has_pykan: bool) -> List[Dict]:
    grid = []
    exp_n = 1
    for head in head_types:
        if head == 'PyKAN' and (not has_pykan):
            print('  ⚠️  PyKAN no instalado — se omite de la comparativa.')
            continue
        for width in architectures:
            for lr in lr_grid:
                for loss in loss_types:
                    grid.append({'head': head, 'width': width, 'lr': lr, 'loss': loss, 'label': f"Exp{exp_n:02d}_{head}_{str(width).replace(', ', ',')}_lr{lr:.0e}"})
                    exp_n += 1
    return grid

def main():
    p = argparse.ArgumentParser(description='Benchmark KAN vs MLP (features pre-extraídas)')
    p.add_argument('--features-dir', required=True, help='Directorio con train_x.pt, train_y.pt, val_x.pt, val_y.pt')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--max-epochs', type=int, default=150)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--warmup-epochs', type=int, default=10)
    p.add_argument('--patience', type=int, default=20, help='Early stopping patience (monitor: MCC)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cv-folds', type=int, default=0, help='K para stratified CV (0 = sin CV)')
    p.add_argument('--cv-reps', type=int, default=3, help='Repeticiones de CV')
    p.add_argument('--heads', type=str, default='KAN_Propia,PyKAN,MLP', help='Cabezas a comparar: KAN_Propia,PyKAN,MLP')
    p.add_argument('--optuna-space', type=str, default='both', choices=['KAN', 'MLP', 'both'])
    p.add_argument('--lr-grid', type=str, default='1e-3,1e-4')
    p.add_argument('--loss', type=str, default='CE', help='CE | Focal | WeightedBCE | CE,Focal')
    p.add_argument('--arch', type=str, default='', help='Arquitectura específica p.ej. 772,64,2. Vacío=usar grid completo.')
    p.add_argument('--verbose', action='store_true', default=True)
    p.add_argument('--optuna', action='store_true', help='Ejecutar búsqueda Optuna en lugar del grid estático.')
    p.add_argument('--optuna-trials', type=int, default=50, help='Número de trials para Optuna (default 50).')
    p.add_argument('--optuna-db', type=str, default='', help='Ruta al archivo SQLite de persistencia. Vacío = <output_dir>/optuna_kan.db')
    p.add_argument('--optuna-study', type=str, default='kan_dropkan_search', help='Nombre del estudio Optuna (permite reanudarlo).')
    p.add_argument('--quiet', action='store_true')
    p.add_argument('--pykan-max-epochs', type=int, default=0, help='Épocas máximas para PyKAN. Default 0 = mismo que --max-epochs (early stopping se encarga de cortar antes si no mejora el MCC).')
    p.add_argument('--pykan-grid', type=int, default=5, help='Grid size de PyKAN (default 5). Reduce tiempo: grid=5 → ~3× más rápido que grid=10, misma capacidad representacional para datos tabulares.')
    args = p.parse_args()
    warnings.filterwarnings('ignore', message='.*epoch parameter in.*scheduler.step.*', category=UserWarning)
    verbose = args.verbose and (not args.quiet)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    plots_dir = os.path.join(out_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'\n🖥️  Dispositivo: {device}')
    has_pykan = check_pykan()
    head_types = [h.strip() for h in args.heads.split(',')]
    lr_grid = [float(x) for x in args.lr_grid.split(',')]
    loss_types = [x.strip() for x in args.loss.split(',')]
    if args.arch:
        architectures = [[int(x) for x in args.arch.split(',')]]
    else:
        architectures = ARCHITECTURES
    fdir = os.path.abspath(args.features_dir)
    if args.optuna:
        import optuna
        from optuna.samplers import TPESampler
        from optuna.pruners import MedianPruner
        db_path = args.optuna_db if args.optuna_db else os.path.join(out_dir, 'optuna_kan.db')
        storage = f'sqlite:///{os.path.abspath(db_path)}'
        print(f"\n🔬 Optuna v2 — estudio : '{args.optuna_study}'")
        print(f'   Storage  : {storage}')
        print(f'   Trials   : {args.optuna_trials}')
        print(f'   Espacio  : depth∈[1,3]  neurons∈[3,32]  grid∈[3,10]  spline∈{{2,3}}  p∈[0,.5]  lr∈[1e-5,1e-2]  wd∈[1e-5,1e-2]')
        sampler = TPESampler(seed=args.seed, n_startup_trials=15)
        pruner = MedianPruner(n_startup_trials=8, n_warmup_steps=20, interval_steps=2)
        study = optuna.create_study(study_name=args.optuna_study, direction='maximize', sampler=sampler, pruner=pruner, storage=storage, load_if_exists=True)
        objective_fn = make_optuna_objective(features_dir=fdir, batch_size=args.batch_size, max_epochs=args.max_epochs, warmup_epochs=args.warmup_epochs, patience=args.patience, seed=args.seed, search_space=args.optuna_space)
        study.optimize(objective_fn, n_trials=args.optuna_trials, n_jobs=2, timeout=None, catch=(RuntimeError, ValueError), show_progress_bar=True)
        best = study.best_trial
        print(f"\n{'=' * 70}")
        print(f'  🏆 MEJOR TRIAL — #{best.number}')
        print(f'  MCC validación : {best.value:.4f}')
        print(f"  Arquitectura   : {best.user_attrs.get('width', 'N/A')}")
        print(f"  N params       : {best.user_attrs.get('n_params', 'N/A'):,}")
        print(f'  Hiperparámetros:')
        for k, v in best.params.items():
            print(f'      {k:20s} = {v}')
        print(f"{'=' * 70}\n")
        completed = [t for t in study.trials if t.state.name == 'COMPLETE']
        pruned = [t for t in study.trials if t.state.name == 'PRUNED']
        summary = {'best_trial': best.number, 'best_mcc': best.value, 'best_params': best.params, 'best_attrs': best.user_attrs, 'n_trials_completed': len(completed), 'n_trials_pruned': len(pruned), 'pruning_rate': f'{100 * len(pruned) / max(len(study.trials), 1):.1f}%', 'top5': [{'trial': t.number, 'mcc': t.value, 'params': t.params, 'width': t.user_attrs.get('width')} for t in sorted(completed, key=lambda t: t.value, reverse=True)[:5]]}
        summary_path = os.path.join(out_dir, 'optuna_summary_v2.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f'  📄 Resumen → {summary_path}')
        if HAS_PLOT:
            try:
                from optuna.visualization.matplotlib import plot_param_importances, plot_optimization_history, plot_contour, plot_slice
                plt.figure(figsize=(9, 5))
                plot_param_importances(study)
                plt.title('Importancia de hiperparámetros (MCC val) — v2')
                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, 'optuna_param_importance_v2.png'), dpi=150, bbox_inches='tight')
                plt.close('all')
                plt.figure(figsize=(11, 4))
                plot_optimization_history(study)
                plt.title('Historial de optimización — v2')
                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, 'optuna_history_v2.png'), dpi=150, bbox_inches='tight')
                plt.close('all')
                for p1, p2 in [('neurons', 'dropout_p'), ('depth', 'neurons'), ('lr', 'weight_decay')]:
                    plt.figure(figsize=(7, 6))
                    plot_contour(study, params=[p1, p2])
                    plt.title(f'Contour: {p1} vs {p2}')
                    plt.tight_layout()
                    plt.savefig(os.path.join(plots_dir, f'optuna_contour_{p1}_{p2}_v2.png'), dpi=150, bbox_inches='tight')
                    plt.close('all')
                plot_slice(study)
                plt.savefig(os.path.join(plots_dir, 'optuna_slice_v2.png'), dpi=150, bbox_inches='tight')
                plt.close('all')
                print(f'  📊 Gráficas Optuna guardadas → {plots_dir}')
            except Exception as viz_err:
                warnings.warn(f'Visualización Optuna falló (no crítico): {viz_err}')
        return
    grid = build_experiment_grid(head_types, architectures, lr_grid, loss_types, has_pykan)
    print(f'\n📋 Grid de experimentos: {len(grid)} configuraciones')
    print(f'   Cabezas     : {head_types}')
    print(f'   Arquitecturas: {architectures}')
    print(f'   LR grid     : {lr_grid}')
    print(f'   Loss        : {loss_types}')
    print(f'   CV folds    : {args.cv_folds}  reps={args.cv_reps}')
    print(f'   Max épocas  : {args.max_epochs}  patience={args.patience}')
    fdir = os.path.abspath(args.features_dir)
    print(f'\n📦 Cargando features desde: {fdir}')
    X_train = torch.load(os.path.join(fdir, 'train_x.pt'), weights_only=False).float()
    y_train = torch.load(os.path.join(fdir, 'train_y.pt'), weights_only=False).long()
    X_val = torch.load(os.path.join(fdir, 'val_x.pt'), weights_only=False).float()
    y_val = torch.load(os.path.join(fdir, 'val_y.pt'), weights_only=False).long()
    print(f'   Train: {X_train.shape}  Ben:{(y_train == 0).sum()}  Mal:{(y_train == 1).sum()}')
    print(f'   Val  : {X_val.shape}    Ben:{(y_val == 0).sum()}    Mal:{(y_val == 1).sum()}')
    X_all = torch.cat([X_train, X_val], dim=0)
    y_all = torch.cat([y_train, y_val], dim=0)
    results_val = []
    results_cv = []
    use_cv = args.cv_folds > 0
    print(f'\n🚀 Iniciando {len(grid)} experimentos...\n')
    t_global = time.time()
    for i, cfg in enumerate(grid):
        print(f"\n{'─' * 70}")
        print(f"  Experimento {i + 1}/{len(grid)}: {cfg['label']}")
        try:
            pykan_ep = args.pykan_max_epochs if args.pykan_max_epochs > 0 else args.max_epochs
            result_v = run_experiment(cfg, fdir, out_dir, device, args.batch_size, args.max_epochs, args.warmup_epochs, args.patience, args.seed, verbose, pykan_max_epochs=pykan_ep, pykan_grid=args.pykan_grid)
            results_val.append(result_v)
            if verbose:
                plot_training_curves(result_v, plots_dir)
                cm = result_v.get('val_confusion_matrix')
                if cm:
                    plot_confusion_matrix(cm, result_v['label'], plots_dir)
        except Exception as e:
            print(f"  ❌ Error en {cfg['label']}: {e}")
            import traceback
            traceback.print_exc()
            continue
        if use_cv:
            print(f'\n  🔄 CV {args.cv_folds}-fold × {args.cv_reps} reps ...')
            try:
                result_cv = run_cv_experiment(cfg, X_all, y_all, device, args.batch_size, args.max_epochs, args.warmup_epochs, args.patience, args.cv_folds, args.cv_reps, args.seed, verbose=False, pykan_grid=args.pykan_grid)
                results_cv.append(result_cv)
                print(f"  CV MCC: {result_cv.get('mcc_mean', 0):.4f} ± {result_cv.get('mcc_std', 0):.4f}")
            except Exception as e:
                print(f"  ❌ Error en CV {cfg['label']}: {e}")
    elapsed_total = time.time() - t_global
    print(f"\n\n{'=' * 70}")
    print(f'  ✅ BENCHMARK COMPLETADO en {elapsed_total / 60:.1f} min')
    print(f"{'=' * 70}")
    table_val = results_to_table(results_val, use_cv=False)
    save_table(table_val, os.path.join(out_dir, 'comparison_val.json'))
    print_summary_table(table_val, use_cv=False)
    if results_cv:
        table_cv = results_to_table(results_cv, use_cv=True)
        save_table(table_cv, os.path.join(out_dir, 'comparison_cv.json'))
        print('\n📊 TABLA CV:')
        print_summary_table(table_cv, use_cv=True)
    for head in ['KAN_Propia', 'PyKAN', 'MLP']:
        sub = [r for r in table_val if r.get('Head') == head]
        if sub:
            save_table(sub, os.path.join(out_dir, f'table_{head}.json'))
    for metric in ['mcc', 'f1_macro', 'auc', 'sensitivity', 'specificity']:
        plot_comparison_bar(results_val, metric, plots_dir, use_cv=False)
        if results_cv:
            plot_comparison_bar(results_cv, metric, plots_dir, use_cv=True)
    top3 = sorted(results_val, key=lambda r: r.get('val_mcc', -1), reverse=True)[:3]
    print('\n🏆 TOP-3 CONFIGURACIONES (por MCC en validación):')
    for rank, r in enumerate(top3, 1):
        print(f"  {rank}. {r['label']}")
        print(f"     MCC:{r.get('val_mcc', 'N/A'):.4f}  F1:{r.get('val_f1_macro', 'N/A'):.4f}  AUC:{r.get('val_auc', 'N/A'):.4f}  Sens:{r.get('val_sensitivity', 'N/A'):.3f}  Spec:{r.get('val_specificity', 'N/A'):.3f}")
    print(f'\n  📁 Resultados en: {out_dir}')
    print(f'  📁 Gráficas en  : {plots_dir}')
if __name__ == '__main__':
    main()
