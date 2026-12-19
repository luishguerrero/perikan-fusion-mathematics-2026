import argparse
import json
import os
import random
import time
from contextlib import nullcontext
from typing import Dict
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, TensorDataset
from config_train import TrainConfig
from dataset import build_ddp_dataloaders
from model import DETECTION_MIN_VOXELS, count_parameters
from model_stage2 import build_stage2_model, CLS_NAMES, ChannelExcitation

def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0

def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1

def get_rank():
    return dist.get_rank() if dist.is_initialized() else 0

def setup_ddp():
    dist.init_process_group(backend='nccl')
    lr = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(lr)
    return lr

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()

def reduce_metric(val: float, device) -> float:
    if world_size() == 1:
        return val
    t = torch.tensor(val, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.AVG)
    return t.item()

def set_seed(seed, rank=0):
    s = seed + rank
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def autocast_ctx(precision, device):
    if device.type != 'cuda':
        return nullcontext()
    if precision == 'bf16':
        return torch.amp.autocast('cuda', dtype=torch.bfloat16)
    if precision == 'fp16':
        return torch.amp.autocast('cuda', dtype=torch.float16)
    return nullcontext()

def cls_accuracy(cls_logits, labels, pos_mask):
    if not pos_mask.any():
        return float('nan')
    lbl_safe = labels.clamp(min=0)
    pred = torch.argmax(cls_logits[pos_mask], dim=1)
    return (pred == lbl_safe[pos_mask]).float().mean().item()

def batch_detection_stats(seg_logits, has_nodule):
    pred = torch.argmax(seg_logits, dim=1)
    pred_vol = pred.reshape(pred.size(0), -1).sum(dim=1)
    detected = pred_vol > DETECTION_MIN_VOXELS
    gt_pos = has_nodule.bool()
    TP = (detected & gt_pos).sum().item()
    FP = (detected & ~gt_pos).sum().item()
    FN = (~detected & gt_pos).sum().item()
    TN = (~detected & ~gt_pos).sum().item()
    return (TP, FP, FN, TN)

def train_one_epoch(model, loader, sampler, optimizer, loss_fn, device, epoch, scaler, cfg) -> Dict:
    model.train()
    sampler.set_epoch(epoch)
    sums = dict(loss=0.0, acc=0.0, TP=0.0, FP=0.0, FN=0.0, TN=0.0, n_cls=0.0, n_detected=0.0)
    n = 0
    optimizer.zero_grad()
    ctx = autocast_ctx(cfg.precision, device)
    for bi, batch in enumerate(loader):
        images = batch['image'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        has_nodule = batch['has_nodule'].to(device, non_blocking=True)
        with ctx:
            seg_logits, cls_logits, shape_vec = model(images)
            l_cls, pos_mask = loss_fn(seg_logits, cls_logits, labels, has_nodule)
            loss = l_cls / cfg.grad_accum_steps
        if scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if (bi + 1) % cfg.grad_accum_steps == 0:
            if scaler:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
            optimizer.zero_grad()
        with torch.no_grad():
            acc = cls_accuracy(cls_logits, labels, pos_mask)
            TP, FP, FN, TN = batch_detection_stats(seg_logits, has_nodule)
        real_loss = l_cls.item()
        sums['loss'] += real_loss
        if not np.isnan(acc):
            sums['acc'] += acc
        sums['TP'] += TP
        sums['FP'] += FP
        sums['FN'] += FN
        sums['TN'] += TN
        sums['n_cls'] += pos_mask.sum().item()
        sums['n_detected'] += TP + FP
        n += 1
        if is_main() and (bi + 1) % 10 == 0:
            n_cls = int(pos_mask.sum().item())
            print(f'  Ep{epoch:3d} | B{bi + 1:3d}/{len(loader)} | ClsLoss:{real_loss:.4f} Acc:{acc:.3f} | Cls_samples:{n_cls} | TP:{TP:.0f} FP:{FP:.0f} FN:{FN:.0f} TN:{TN:.0f}')
    n = max(n, 1)
    m = {k: reduce_metric(sums[k] / n, device) for k in ['loss', 'acc']}
    for k in ['TP', 'FP', 'FN', 'TN', 'n_cls', 'n_detected']:
        m[k] = reduce_metric(sums[k], device)
    tp, fn = (m['TP'], m['FN'])
    fp, tn = (m['FP'], m['TN'])
    m['sensitivity'] = tp / max(tp + fn, 1)
    m['specificity'] = tn / max(fp + tn, 1)
    m['f1_detection'] = 2 * tp / max(2 * tp + fp + fn, 1)
    return m

@torch.no_grad()
def validate(model, loader, loss_fn, device, cfg) -> Dict:
    model.eval()
    sums = dict(loss=0.0, acc=0.0, TP=0.0, FP=0.0, FN=0.0, TN=0.0, n_cls=0.0)
    n_classes = len(CLS_NAMES)
    cls_correct = [0] * n_classes
    cls_total = [0] * n_classes
    cls_tp = [0] * n_classes
    cls_fp = [0] * n_classes
    cls_fn = [0] * n_classes
    all_probs = []
    all_labels = []
    n = 0
    ctx = autocast_ctx(cfg.precision, device)
    for batch in loader:
        images = batch['image'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        has_nodule = batch['has_nodule'].to(device, non_blocking=True)
        with ctx:
            seg_logits, cls_logits, shape_vec = model(images)
            l_cls, pos_mask = loss_fn(seg_logits, cls_logits, labels, has_nodule)
        acc = cls_accuracy(cls_logits, labels, pos_mask)
        TP, FP, FN, TN = batch_detection_stats(seg_logits, has_nodule)
        sums['loss'] += l_cls.item()
        if not np.isnan(acc):
            sums['acc'] += acc
        sums['TP'] += TP
        sums['FP'] += FP
        sums['FN'] += FN
        sums['TN'] += TN
        sums['n_cls'] += pos_mask.sum().item()
        n += 1
        if pos_mask.any():
            lbl_safe = labels.clamp(min=0)
            cls_preds = torch.argmax(cls_logits[pos_mask], dim=1)
            probs_mal = torch.softmax(cls_logits[pos_mask], dim=1)[:, 1]
            for pred_c, gt_c in zip(cls_preds.cpu().tolist(), lbl_safe[pos_mask].cpu().tolist()):
                if 0 <= gt_c < n_classes:
                    cls_total[gt_c] += 1
                    cls_correct[gt_c] += int(pred_c == gt_c)
                    if pred_c == gt_c:
                        cls_tp[gt_c] += 1
                    else:
                        cls_fn[gt_c] += 1
                        if pred_c < n_classes:
                            cls_fp[pred_c] += 1
            all_probs.extend(probs_mal.cpu().tolist())
            all_labels.extend(lbl_safe[pos_mask].cpu().tolist())
    n = max(n, 1)
    m = {k: reduce_metric(sums[k] / n, device) for k in ['loss', 'acc']}
    for k in ['TP', 'FP', 'FN', 'TN', 'n_cls']:
        m[k] = reduce_metric(sums[k], device)
    tp, fn = (m['TP'], m['FN'])
    fp, tn = (m['FP'], m['TN'])
    m['sensitivity'] = tp / max(tp + fn, 1)
    m['specificity'] = tn / max(fp + tn, 1)
    m['f1_detection'] = 2 * tp / max(2 * tp + fp + fn, 1)
    f1_per_class = []
    for i, g in enumerate(CLS_NAMES):
        recall_i = cls_tp[i] / max(cls_tp[i] + cls_fn[i], 1)
        prec_i = cls_tp[i] / max(cls_tp[i] + cls_fp[i], 1)
        f1_i = 2 * prec_i * recall_i / max(prec_i + recall_i, 1e-08)
        m[f'acc_{g}'] = reduce_metric(cls_correct[i] / max(cls_total[i], 1), device)
        m[f'recall_{g}'] = reduce_metric(recall_i, device)
        m[f'f1_{g}'] = reduce_metric(f1_i, device)
        f1_per_class.append(f1_i)
    m['f1_macro_cls'] = reduce_metric(float(np.mean(f1_per_class)), device)
    tp_cls = cls_tp[1]
    fn_cls = cls_fn[1]
    fp_cls = cls_fp[1]
    tn_cls = cls_tp[0]
    m['cls_sensitivity'] = reduce_metric(tp_cls / max(tp_cls + fn_cls, 1), device)
    m['cls_specificity'] = reduce_metric(tn_cls / max(tn_cls + fp_cls, 1), device)
    if all_labels and len(set(all_labels)) == 2:
        try:
            from sklearn.metrics import roc_auc_score
            m['auc'] = reduce_metric(roc_auc_score(all_labels, all_probs), device)
        except Exception:
            m['auc'] = float('nan')
    else:
        m['auc'] = float('nan')
    return m

def train(cfg: TrainConfig):
    local_rank = setup_ddp()
    ws = world_size()
    rank = get_rank()
    device = torch.device(f'cuda:{local_rank}')
    set_seed(cfg.seed, rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if is_main():
        print('=' * 60)
        print('ETAPA 2 – Clasificación BINARIA de malignidad')
        print('  Benigno (0) | Maligno (1)')
        print('  Clase 3 (indeterminado): DESCARTADA')
        print('  Ref: Causey et al. (2018), NoduleX, Sci. Reports 8:9286')
        print('  doi: 10.1038/s41598-018-27569-w')
        print('Encoder congelado | GAP(enc10) + shape features → cabeza')
        print('=' * 60)
        head = getattr(cfg, 'cls_head_type', 'mlp')
        print(f'  cls_head_type : {head.upper()}')
        print(f'  stage1_ckpt   : {cfg.stage1_checkpoint}')
        print(f'  output_dir    : {cfg.output_dir}')
        print(f'  max_epochs    : {cfg.max_epochs}')
        print(f'  mal_classes   : {cfg.mal_classes}  (binario: ben/mal)')
        print(f"  lr_stage2     : {getattr(cfg, 'lr_stage2', cfg.learning_rate * 0.1):.2e}")
        print('=' * 60)
        print(f'🖥️  {torch.cuda.get_device_name(local_rank)}')
    train_loader, val_loader, train_sampler = build_ddp_dataloaders(cfg, rank, ws)
    model, loss_fn = build_stage2_model(cfg)
    model = model.to(device)
    loss_fn = loss_fn.to(device)
    count_parameters(model)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if is_main():
        print(f'   Parámetros entrenables: {sum((p.numel() for p in trainable_params)):,}')
    lr_stage2 = getattr(cfg, 'lr_stage2', cfg.learning_rate * 0.1)
    optimizer = AdamW(trainable_params, lr=lr_stage2, weight_decay=cfg.weight_decay)
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=cfg.warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=cfg.max_epochs - cfg.warmup_epochs, eta_min=1e-07)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[cfg.warmup_epochs])
    use_scaler = cfg.precision == 'fp16'
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    history = {'train': [], 'val': []}
    best_f1_macro = 0.0
    best_epoch = 0
    if is_main():
        print(f'\n🚀 Entrenamiento Etapa 2 — {cfg.max_epochs} epochs')
        print(f'   LR cabeza: {lr_stage2:.2e}')
        print('=' * 60)
    for epoch in range(1, cfg.max_epochs + 1):
        t0 = time.time()
        train_m = train_one_epoch(model, train_loader, train_sampler, optimizer, loss_fn, device, epoch, scaler, cfg)
        scheduler.step()
        val_m = {}
        if epoch % cfg.val_interval == 0 or epoch == cfg.max_epochs:
            val_m = validate(model, val_loader, loss_fn, device, cfg)
            if is_main():
                lr_cur = optimizer.param_groups[0]['lr']
                vram = torch.cuda.max_memory_allocated() / 1000000000.0
                elapsed = time.time() - t0
                auc_str = f"{val_m['auc']:.4f}" if not np.isnan(val_m.get('auc', float('nan'))) else 'N/A'
                print(f'\nEpoch {epoch:3d}/{cfg.max_epochs} | {elapsed:.1f}s | LR={lr_cur:.2e} | VRAM={vram:.1f}GB')
                print(f"  VAL Cls  → Acc:{val_m['acc']:.4f}  F1-macro:{val_m['f1_macro_cls']:.4f}  AUC:{auc_str}  ClsLoss:{val_m['loss']:.4f}  n_cls:{val_m['n_cls']:.0f}")
                print(f"  VAL Cls  → Sens(mal):{val_m['cls_sensitivity']:.3f}  Spec(ben):{val_m['cls_specificity']:.3f}")
                print(f"  VAL Det  → Sens:{val_m['sensitivity']:.3f}  Spec:{val_m['specificity']:.3f}  F1:{val_m['f1_detection']:.3f}")
                cls_str = '  '.join((f"{g} Acc:{val_m.get(f'acc_{g}', 0):.3f} Rec:{val_m.get(f'recall_{g}', 0):.3f} F1:{val_m.get(f'f1_{g}', 0):.3f}" for g in CLS_NAMES))
                print(f'  VAL Cls  → Por clase: {cls_str}')
                torch.cuda.reset_peak_memory_stats(device)
                cur_f1 = val_m['f1_macro_cls']
                if cur_f1 > best_f1_macro:
                    best_f1_macro = cur_f1
                    best_epoch = epoch
                    torch.save({'epoch': epoch, 'model_state': model.module.state_dict(), 'optimizer': optimizer.state_dict(), 'val_f1_macro': best_f1_macro, 'val_metrics': val_m, 'cfg': cfg.__dict__, 'stage': 2, 'cls_names': CLS_NAMES, 'mal_classes': cfg.mal_classes}, cfg.best_model_path)
                    print(f'  🏆 Nuevo mejor F1-macro: {best_f1_macro:.4f}  (AUC:{auc_str})  → {cfg.best_model_path}')
                print('-' * 60)
        if is_main():
            history['train'].append({**train_m, 'epoch': epoch})
            if val_m:
                history['val'].append({**val_m, 'epoch': epoch})
            if epoch % cfg.save_every_n_epochs == 0:
                torch.save({'epoch': epoch, 'model_state': model.module.state_dict(), 'optimizer': optimizer.state_dict(), 'history': history, 'cfg': cfg.__dict__, 'stage': 2}, os.path.join(cfg.output_dir, f'ckpt_ep{epoch:03d}.pt'))
        if ws > 1:
            dist.barrier()
    if is_main():
        torch.save({'epoch': cfg.max_epochs, 'model_state': model.module.state_dict(), 'history': history, 'cfg': cfg.__dict__, 'stage': 2}, cfg.last_model_path)
        with open(os.path.join(cfg.output_dir, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)
        print('\n' + '=' * 60)
        print('✅ ETAPA 2 COMPLETADA — Clasificación BINARIA')
        print(f'   Best Val F1-macro : {best_f1_macro:.4f}  (epoch {best_epoch})')
        print(f'   Checkpoint        : {cfg.best_model_path}')
        print('=' * 60)
    cleanup_ddp()

def _compute_metrics_fast(preds, true_y, probs) -> dict:
    preds = np.array(preds)
    true_y = np.array(true_y)
    probs = np.array(probs)
    acc = float((preds == true_y).mean())
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(true_y, probs)) if len(set(true_y)) == 2 else float('nan')
    except Exception:
        auc = float('nan')
    tp_m = int(((preds == 1) & (true_y == 1)).sum())
    fp_m = int(((preds == 1) & (true_y == 0)).sum())
    fn_m = int(((preds == 0) & (true_y == 1)).sum())
    tn_m = int(((preds == 0) & (true_y == 0)).sum())
    rec_mal = tp_m / max(tp_m + fn_m, 1)
    prec_mal = tp_m / max(tp_m + fp_m, 1)
    f1_mal = 2 * prec_mal * rec_mal / max(prec_mal + rec_mal, 1e-08)
    rec_ben = tn_m / max(tn_m + fp_m, 1)
    prec_ben = tn_m / max(tn_m + fn_m, 1)
    f1_ben = 2 * prec_ben * rec_ben / max(prec_ben + rec_ben, 1e-08)
    return {'acc': acc, 'auc': auc, 'f1_macro_cls': float((f1_mal + f1_ben) / 2.0), 'f1_Ben': float(f1_ben), 'f1_Mal': float(f1_mal), 'recall_Ben': float(rec_ben), 'recall_Mal': float(rec_mal), 'cls_sensitivity': float(rec_mal), 'cls_specificity': float(rec_ben)}

def _build_cls_head(cls_head_type: str, width: list, grid_size: int=3, spline_order: int=2) -> nn.Module:
    in_dim = width[0]
    out_dim = width[-1]
    hiddens = width[1:-1]
    if cls_head_type == 'mlp':
        layers = []
        dims = [in_dim] + hiddens + [out_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.GELU())
                layers.append(nn.Dropout(0.3))
        return nn.Sequential(*layers)
    if cls_head_type == 'chebykan':
        try:
            from model_stage2 import ChebyKANLayer as KANLayer
        except ImportError as e:
            raise ImportError('ChebyKANLayer no encontrada en model_stage2') from e

        class _ChebyHead(nn.Module):

            def __init__(self):
                super().__init__()
                dims = [in_dim] + hiddens + [out_dim]
                self.layers = nn.ModuleList([KANLayer(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x
        return _ChebyHead()
    elif cls_head_type == 'bsplinekan':
        try:
            from model.BSplineKANLayer import BSplineKANLayer as _Layer
        except Exception:
            try:
                from model_stage2 import BSplineKANLayer as _Layer
            except Exception:
                from model import BSplineKANLayer as _Layer
        _gs = grid_size
        _so = spline_order

        class _BSplineHead(nn.Module):

            def __init__(self):
                super().__init__()
                dims = [in_dim] + hiddens + [out_dim]
                self.ln_in = nn.LayerNorm(dims[0])
                self.layers = nn.ModuleList([_Layer(dims[i], dims[i + 1], grid_size=_gs, spline_order=_so) for i in range(len(dims) - 1)])

            def forward(self, x):
                x = self.ln_in(x)
                for layer in self.layers:
                    x = layer(x)
                return x
        return _BSplineHead()
    else:
        raise ValueError(f'cls_head_type desconocido: {cls_head_type!r}')

def train_fast(cfg: TrainConfig, features_dir: str, width: list, use_se: bool=False, patience: int=50):
    features_dir = os.path.abspath(features_dir)
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    set_seed(cfg.seed)
    lr = getattr(cfg, 'lr_stage2', None)
    if lr is None:
        lr = getattr(cfg, 'learning_rate', 0.0001) * 0.1
    print('=' * 60)
    print('ETAPA 2 – Clasificación BINARIA (features pre-extraídas)')
    print('  Benigno (0) | Maligno (1)')
    print('  Ref: Causey et al. (2018), NoduleX, Sci. Reports 8:9286')
    print('=' * 60)
    print(f'  cls_head_type : {cfg.cls_head_type.upper()}')
    print(f'  Arquitectura  : {width}')
    print(f'  features_dir  : {features_dir}')
    print(f'  output_dir    : {cfg.output_dir}')
    print(f'  max_epochs    : {cfg.max_epochs}')
    print(f'  batch_size    : {cfg.batch_size}')
    print(f'  lr            : {lr:.2e}')
    print(f'  device        : {device}')
    if device.type == 'cuda':
        print(f'🖥️  {torch.cuda.get_device_name(0)}')
    print('=' * 60)
    print('\n📦 Cargando tensores...')
    X_train = torch.load(os.path.join(features_dir, 'train_x.pt'), weights_only=False)
    y_train = torch.load(os.path.join(features_dir, 'train_y.pt'), weights_only=False)
    X_val = torch.load(os.path.join(features_dir, 'val_x.pt'), weights_only=False)
    y_val = torch.load(os.path.join(features_dir, 'val_y.pt'), weights_only=False)
    print(f'   Train: {X_train.shape}  Ben:{(y_train == 0).sum()}  Mal:{(y_train == 1).sum()}')
    print(f'   Val  : {X_val.shape}    Ben:{(y_val == 0).sum()}    Mal:{(y_val == 1).sum()}')
    feat_dim = X_train.shape[1]
    if width[0] != feat_dim:
        raise ValueError(f'width[0]={width[0]} no coincide con feat_dim={feat_dim}. Usa un width acorde al tensor guardado.')
    if width[-1] != cfg.mal_classes:
        raise ValueError(f'width[-1]={width[-1]} debe ser igual a {cfg.mal_classes} para clasificación binaria.')
    bs = cfg.batch_size
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=bs, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=bs, shuffle=False, num_workers=0)
    _grid = getattr(cfg, 'kan_grid_size', 3)
    _k = getattr(cfg, 'kan_spline_order', 2)
    model = _build_cls_head(cfg.cls_head_type, width, grid_size=_grid, spline_order=_k).to(device)
    loss_fn = nn.CrossEntropyLoss()
    _N_SEM = 768
    se_module = None
    if use_se:
        se_module = ChannelExcitation(channels=_N_SEM, reduction=16).to(device)
        print(f'   SE activo: {_N_SEM}->{_N_SEM // 16}->{_N_SEM}  (Hu et al. 2018)')
    total = sum((p.numel() for p in model.parameters()))
    total += sum((p.numel() for p in se_module.parameters())) if se_module else 0
    print(f'\n🧠 Cabeza {cfg.cls_head_type.upper()}({width})  —  Parámetros: {total:,}')
    print(f'   grid_size={_grid}  spline_order={_k}  use_se={use_se}')
    all_params = list(model.parameters()) + (list(se_module.parameters()) if se_module else [])
    optimizer = AdamW(all_params, lr=lr, weight_decay=cfg.weight_decay)
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=cfg.warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=max(cfg.max_epochs - cfg.warmup_epochs, 1), eta_min=1e-07)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[cfg.warmup_epochs])
    history = {'train': [], 'val': []}
    best_f1_macro = 0.0
    best_epoch = 0
    best_model_path = cfg.best_model_path
    patience_counter = 0
    print(f'\n🚀 Entrenamiento — {cfg.max_epochs} épocas  LR={lr:.2e}  patience={patience}')
    print('=' * 60)
    for epoch in range(1, cfg.max_epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        tp_lst, tl_lst, tpr_lst = ([], [], [])
        for x, y in train_loader:
            x, y = (x.to(device), y.to(device))
            optimizer.zero_grad()
            if se_module is not None:
                x = torch.cat([se_module(x[:, :_N_SEM]), x[:, _N_SEM:]], dim=1)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(all_params, 1.0)
            optimizer.step()
            train_loss += loss.item()
            with torch.no_grad():
                tp_lst.extend(torch.argmax(logits, 1).cpu().numpy())
                tpr_lst.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy())
                tl_lst.extend(y.cpu().numpy())
        scheduler.step()
        train_m = _compute_metrics_fast(tp_lst, tl_lst, tpr_lst)
        train_m['loss'] = train_loss / max(len(train_loader), 1)
        train_m['epoch'] = epoch
        model.eval()
        val_loss = 0.0
        vp_lst, vl_lst, vpr_lst = ([], [], [])
        with torch.no_grad():
            for x, y in val_loader:
                x, y = (x.to(device), y.to(device))
                if se_module is not None:
                    x = torch.cat([se_module(x[:, :_N_SEM]), x[:, _N_SEM:]], dim=1)
                logits = model(x)
                val_loss += loss_fn(logits, y).item()
                vp_lst.extend(torch.argmax(logits, 1).cpu().numpy())
                vpr_lst.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy())
                vl_lst.extend(y.cpu().numpy())
        val_m = _compute_metrics_fast(vp_lst, vl_lst, vpr_lst)
        val_m['loss'] = val_loss / max(len(val_loader), 1)
        val_m['epoch'] = epoch
        elapsed = time.time() - t0
        auc_str = f"{val_m['auc']:.4f}" if not np.isnan(val_m['auc']) else 'N/A'
        lr_cur = optimizer.param_groups[0]['lr']
        print(f'\nEpoch {epoch:3d}/{cfg.max_epochs} | {elapsed:.2f}s | LR={lr_cur:.2e}')
        print(f"  TRAIN → Loss:{train_m['loss']:.4f}  F1:{train_m['f1_macro_cls']:.4f}  Acc:{train_m['acc']:.4f}")
        print(f"  VAL   → Loss:{val_m['loss']:.4f}  F1:{val_m['f1_macro_cls']:.4f}  AUC:{auc_str}  Acc:{val_m['acc']:.4f}")
        print(f"  VAL   → Sens:{val_m['cls_sensitivity']:.3f}  Spec:{val_m['cls_specificity']:.3f}  BenF1:{val_m['f1_Ben']:.3f}  MalF1:{val_m['f1_Mal']:.3f}")
        if val_m['f1_macro_cls'] > best_f1_macro:
            best_f1_macro = val_m['f1_macro_cls']
            best_epoch = epoch
            torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'val_f1_macro': best_f1_macro, 'val_metrics': val_m, 'width': width, 'cls_head': cfg.cls_head_type, 'cfg': cfg.__dict__, 'stage': 2, 'cls_names': CLS_NAMES, 'mal_classes': cfg.mal_classes}, best_model_path)
            if se_module is not None:
                torch.save(se_module.state_dict(), best_model_path.replace('.pt', '_se.pt'))
            print(f'  🏆 Nuevo mejor F1-macro: {best_f1_macro:.4f}  AUC:{auc_str}  → {best_model_path}')
            patience_counter = 0
        else:
            patience_counter += 1
            if patience > 0 and patience_counter >= patience:
                print(f'\n⏹️  Early stopping época {epoch} (sin mejora por {patience} épocas)')
                history['train'].append(train_m)
                history['val'].append(val_m)
                break
        history['train'].append(train_m)
        history['val'].append(val_m)
    with open(os.path.join(cfg.output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    print(f'\n✅ COMPLETADO — Best F1-macro: {best_f1_macro:.4f}  (época {best_epoch})')

def parse_args():
    p = argparse.ArgumentParser(description='Etapa 2 – Clasificación binaria malignidad (benigno/maligno)')
    p.add_argument('--stage1-ckpt', help='Ruta al best_model.pt de Etapa 1 (modo completo)')
    p.add_argument('--features-dir', help='Directorio con train_x.pt / train_y.pt / val_x.pt / val_y.pt')
    p.add_argument('--cls-head', type=str, default='mlp', choices=['mlp', 'chebykan', 'bsplinekan'])
    p.add_argument('--mlp-width', type=str, default=None, help='Arquitectura MLP como lista: 772,64,2')
    p.add_argument('--kan-width', type=str, default=None, help='Arquitectura KAN como lista: 772,64,2')
    p.add_argument('--kan-grid', type=int, default=10, help='Grilla para KAN')
    p.add_argument('--kan-k', type=int, default=3, help='Orden de la spline')
    p.add_argument('--hidden-dim', type=int, default=32, help='Dimensión oculta de la cabeza (default: 32)')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--max-epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--lr', type=float, help='Learning rate para la cabeza')
    p.add_argument('--lr-stage2', type=float, help='LR específico para la cabeza')
    p.add_argument('--data-root')
    p.add_argument('--seed', type=int)
    p.add_argument('--use-se', action='store_true', default=False, help='Activa Channel Excitation sobre los 768 features semanticos')
    p.add_argument('--patience', type=int, default=50, help='Early stopping: epocas sin mejora (0=desactivado)')
    return p.parse_args()
if __name__ == '__main__':
    args = parse_args()
    cfg = TrainConfig()
    cfg.max_epochs = args.max_epochs
    cfg.output_dir = args.output_dir
    cfg.cls_head_type = args.cls_head
    cfg.kan_hidden_dim = args.hidden_dim
    cfg.mal_classes = 2
    if args.data_root:
        cfg.data_root = args.data_root
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.seed:
        cfg.seed = args.seed
    if args.lr_stage2:
        cfg.lr_stage2 = args.lr_stage2
    elif args.lr:
        cfg.lr_stage2 = args.lr
    os.makedirs(cfg.output_dir, exist_ok=True)
    if args.features_dir:
        if args.kan_width:
            width = [int(x) for x in args.kan_width.split(',')]
        elif args.mlp_width:
            width = [int(x) for x in args.mlp_width.split(',')]
        else:
            x_tmp = torch.load(os.path.join(args.features_dir, 'train_x.pt'), weights_only=False)
            feat_dim = x_tmp.shape[1]
            width = [feat_dim, args.hidden_dim, cfg.mal_classes]
            print(f'[INFO] Sin --mlp-width/--kan-width. Usando width={width} inferido de train_x.pt.')
        with open(os.path.join(cfg.output_dir, 'config.json'), 'w') as f:
            json.dump({**cfg.__dict__, 'width': width, 'features_dir': args.features_dir, 'mode': 'fast'}, f, indent=2)
        cfg.kan_grid_size = getattr(args, 'kan_grid', 3)
        cfg.kan_spline_order = getattr(args, 'kan_k', 2)
        train_fast(cfg, args.features_dir, width, use_se=getattr(args, 'use_se', False), patience=getattr(args, 'patience', 50))
    else:
        if not args.stage1_ckpt:
            raise ValueError('Debes especificar --stage1-ckpt (modo completo) o --features-dir (modo rápido).')
        cfg.stage1_checkpoint = args.stage1_ckpt
        cfg.pretrained_weights = ''
        with open(os.path.join(cfg.output_dir, 'config.json'), 'w') as f:
            json.dump({**cfg.__dict__, 'mode': 'full'}, f, indent=2)
        train(cfg)
