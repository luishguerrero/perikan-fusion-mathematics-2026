import argparse
import json
import math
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
from config_train import TrainConfig
from dataset import build_ddp_dataloaders
from monai.metrics import HausdorffDistanceMetric
from model import build_model, count_parameters, DETECTION_MIN_VOXELS

def _set_nccl_env():
    os.environ.setdefault('NCCL_IB_DISABLE', '1')
    os.environ.setdefault('NCCL_P2P_LEVEL', '5')
    os.environ.setdefault('NCCL_SOCKET_IFNAME', 'lo')
    os.environ.setdefault('NCCL_BLOCKING_WAIT', '0')
    os.environ.setdefault('NCCL_ASYNC_ERROR_HANDLING', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0

def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1

def get_rank():
    return dist.get_rank() if dist.is_initialized() else 0

def setup_ddp():
    _set_nccl_env()
    dist.init_process_group(backend='nccl')
    lr = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(lr)
    return lr

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()

def reduce_metric(val, device):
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
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def autocast_ctx(precision, device):
    if device.type != 'cuda':
        return nullcontext()
    if precision == 'bf16':
        return torch.amp.autocast('cuda', dtype=torch.bfloat16)
    if precision == 'fp16':
        return torch.amp.autocast('cuda', dtype=torch.float16)
    return nullcontext()

def batch_dice(seg_logits: torch.Tensor, gt_masks: torch.Tensor) -> float:
    with torch.no_grad():
        pred = torch.argmax(seg_logits, dim=1).float()
        gt = gt_masks.squeeze(1).float()
        B = pred.shape[0]
        scores = []
        for i in range(B):
            p = pred[i].reshape(-1)
            g = gt[i].reshape(-1)
            gt_sum = g.sum().item()
            if gt_sum == 0:
                continue
            pred_sum = p.sum().item()
            inter = (p * g).sum().item()
            denom = pred_sum + gt_sum
            if denom < 1:
                scores.append(0.0)
            else:
                scores.append(2.0 * inter / denom)
        if not scores:
            return float('nan')
        return float(np.mean(scores))

def composite_score(dice: float, f1_det: float) -> float:
    if math.isnan(dice):
        return f1_det
    if dice < 0 or f1_det < 0:
        return 0.0
    return math.sqrt(dice * f1_det)

def batch_detection(seg_logits, has_nodule):
    pred = torch.argmax(seg_logits, dim=1)
    pred_vol = pred.reshape(pred.size(0), -1).sum(dim=1)
    detected = pred_vol > DETECTION_MIN_VOXELS
    gt_pos = has_nodule.bool()
    TP = (detected & gt_pos).sum().item()
    FP = (detected & ~gt_pos).sum().item()
    FN = (~detected & gt_pos).sum().item()
    TN = (~detected & ~gt_pos).sum().item()
    return (TP, FP, FN, TN)

def cls_accuracy(cls_logits, labels, has_nodule):
    pos = has_nodule.bool()
    if not pos.any():
        return float('nan')
    pred = torch.argmax(cls_logits[pos], dim=1)
    return (pred == labels[pos]).float().mean().item()

def train_one_epoch(model, loader, sampler, optimizer, loss_fn, device, epoch, scaler, cfg) -> Dict:
    model.train()
    sampler.set_epoch(epoch)
    sums = dict(loss=0.0, seg=0.0, hd=0.0, cls=0.0, dice_sum=0.0, dice_count=0, acc=0.0, acc_count=0, TP=0.0, FP=0.0, FN=0.0, TN=0.0)
    n = 0
    optimizer.zero_grad()
    ctx = autocast_ctx(cfg.precision, device)
    for bi, batch in enumerate(loader):
        images = batch['image'].to(device, non_blocking=True)
        masks = batch['mask'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        has_nodule = batch['has_nodule'].to(device, non_blocking=True)
        with ctx:
            seg_logits, cls_logits = model(images)
            loss, l_seg, l_hd, l_cls = loss_fn(seg_logits, cls_logits, masks, labels, has_nodule)
            loss = loss / cfg.grad_accum_steps
        if scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if (bi + 1) % cfg.grad_accum_steps == 0:
            if scaler:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad()
        with torch.no_grad():
            dice = batch_dice(seg_logits, masks)
            acc = cls_accuracy(cls_logits, labels, has_nodule)
            TP, FP, FN, TN = batch_detection(seg_logits, has_nodule)
        real_loss = loss.item() * cfg.grad_accum_steps
        sums['loss'] += real_loss
        sums['seg'] += l_seg.item()
        sums['hd'] += l_hd.item() if l_hd.item() > 0 else 0
        sums['cls'] += l_cls.item() if l_cls.item() > 0 else 0
        if not np.isnan(dice):
            sums['dice_sum'] += dice
            sums['dice_count'] += 1
        if not np.isnan(acc):
            sums['acc'] += acc
            sums['acc_count'] += 1
        sums['TP'] += TP
        sums['FP'] += FP
        sums['FN'] += FN
        sums['TN'] += TN
        n += 1
        if is_main() and (bi + 1) % 10 == 0:
            dice_str = f'{dice:.4f}' if not np.isnan(dice) else 'N/A'
            acc_str = f'{acc:.3f}' if not np.isnan(acc) else 'N/A'
            print(f'  Ep{epoch:3d} | B{bi + 1:3d}/{len(loader)} | Loss:{real_loss:.4f} DSC:{dice_str} Acc:{acc_str} | TP:{TP:.0f} FP:{FP:.0f} FN:{FN:.0f} TN:{TN:.0f}')
    n = max(n, 1)
    m = {k: reduce_metric(sums[k] / n, device) for k in ['loss', 'seg', 'hd', 'cls']}
    dc = reduce_metric(float(sums['dice_count']), device)
    ds = reduce_metric(sums['dice_sum'], device)
    ac = reduce_metric(float(sums['acc_count']), device)
    as_ = reduce_metric(sums['acc'], device)
    m['dice'] = ds / max(dc, 1)
    m['acc'] = as_ / max(ac, 1)
    for k in ['TP', 'FP', 'FN', 'TN']:
        m[k] = reduce_metric(sums[k], device)
    tp, fn, fp, tn = (m['TP'], m['FN'], m['FP'], m['TN'])
    m['sensitivity'] = tp / max(tp + fn, 1)
    m['specificity'] = tn / max(fp + tn, 1)
    m['precision'] = tp / max(tp + fp, 1)
    m['f1_detection'] = 2 * tp / max(2 * tp + fp + fn, 1)
    m['composite'] = composite_score(m['dice'], m['f1_detection'])
    return m

@torch.no_grad()
def validate(model, loader, loss_fn, device, cfg) -> Dict:
    model.eval()
    sums = dict(loss=0.0, seg=0.0, hd=0.0, cls=0.0, dice_sum=0.0, dice_count=0, acc=0.0, acc_count=0, TP=0.0, FP=0.0, FN=0.0, TN=0.0)
    hd95_metric = HausdorffDistanceMetric(include_background=True, percentile=95, reduction='mean', get_not_nans=False)
    n = 0
    ctx = autocast_ctx(cfg.precision, device)
    for batch in loader:
        images = batch['image'].to(device, non_blocking=True)
        masks = batch['mask'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        has_nodule = batch['has_nodule'].to(device, non_blocking=True)
        with ctx:
            seg_logits, cls_logits = model(images)
            loss, l_seg, l_hd, l_cls = loss_fn(seg_logits, cls_logits, masks, labels, has_nodule)
        dice = batch_dice(seg_logits, masks)
        acc = cls_accuracy(cls_logits, labels, has_nodule)
        TP, FP, FN, TN = batch_detection(seg_logits, has_nodule)
        sums['loss'] += loss.item()
        sums['seg'] += l_seg.item()
        sums['hd'] += l_hd.item() if l_hd.item() > 0 else 0
        sums['cls'] += l_cls.item() if l_cls.item() > 0 else 0
        if not np.isnan(dice):
            sums['dice_sum'] += dice
            sums['dice_count'] += 1
        if not np.isnan(acc):
            sums['acc'] += acc
            sums['acc_count'] += 1
        sums['TP'] += TP
        sums['FP'] += FP
        sums['FN'] += FN
        sums['TN'] += TN
        n += 1
        pos = has_nodule.bool()
        if pos.any():
            pred_bin = (seg_logits[pos].argmax(dim=1, keepdim=True) == 1).float().cpu()
            gt_bin = (masks[pos] > 0).float().cpu()
            has_fg = gt_bin.reshape(gt_bin.size(0), -1).any(dim=1)
            if has_fg.any():
                hd95_metric(pred_bin[has_fg], gt_bin[has_fg])
    n = max(n, 1)
    m = {k: reduce_metric(sums[k] / n, device) for k in ['loss', 'seg', 'hd', 'cls']}
    dc = reduce_metric(float(sums['dice_count']), device)
    ds = reduce_metric(sums['dice_sum'], device)
    ac = reduce_metric(float(sums['acc_count']), device)
    as_ = reduce_metric(sums['acc'], device)
    m['dice'] = ds / max(dc, 1)
    m['acc'] = as_ / max(ac, 1)
    for k in ['TP', 'FP', 'FN', 'TN']:
        m[k] = reduce_metric(sums[k], device)
    tp, fn, fp, tn = (m['TP'], m['FN'], m['FP'], m['TN'])
    m['sensitivity'] = tp / max(tp + fn, 1)
    m['specificity'] = tn / max(fp + tn, 1)
    m['precision'] = tp / max(tp + fp, 1)
    m['f1_detection'] = 2 * tp / max(2 * tp + fp + fn, 1)
    m['composite'] = composite_score(m['dice'], m['f1_detection'])
    try:
        hd95_val = hd95_metric.aggregate()
        hd95_scalar = hd95_val.item() if torch.is_tensor(hd95_val) else float(hd95_val)
        hd95_scalar = 0.0 if hd95_scalar != hd95_scalar else hd95_scalar
    except Exception:
        hd95_scalar = 0.0
    m['hd95'] = reduce_metric(hd95_scalar, device)
    hd95_metric.reset()
    return m

def _unwrap(model):
    m = model.module if hasattr(model, 'module') else model
    return m._orig_mod if hasattr(m, '_orig_mod') else m

def train(cfg: TrainConfig):
    local_rank = setup_ddp()
    ws = world_size()
    rank = get_rank()
    device = torch.device(f'cuda:{local_rank}')
    set_seed(cfg.seed, rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if is_main():
        print(cfg.summary(ws))
        print(f'🖥️  {torch.cuda.get_device_name(local_rank)}')
    train_loader, val_loader, train_sampler = build_ddp_dataloaders(cfg, rank, ws)
    model, loss_fn = build_model(cfg)
    model = model.to(device)
    loss_fn = loss_fn.to(device)
    count_parameters(model)
    use_compile = getattr(cfg, 'use_compile', False)
    if use_compile:
        try:
            model = torch.compile(model, mode='reduce-overhead')
            if is_main():
                print('✅ torch.compile activado')
        except Exception as e:
            if is_main():
                print(f'⚠️  torch.compile no disponible: {e}')
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    use_scaler = cfg.precision == 'fp16'
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=cfg.warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=max(cfg.max_epochs - cfg.warmup_epochs, 1), eta_min=1e-06)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[cfg.warmup_epochs])
    history = {'train': [], 'val': []}
    best_score = 0.0
    best_epoch = 0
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
                print(f'\nEpoch {epoch:3d}/{cfg.max_epochs} | {elapsed:.1f}s | LR={lr_cur:.2e} | VRAM={vram:.1f}GB')
                dice_str = f"{val_m['dice']:.4f}" if not math.isnan(val_m['dice']) else 'N/A'
                print(f"  TRAIN → DSC:{train_m['dice']:.4f}  Acc:{train_m['acc']:.3f}  Loss:{train_m['loss']:.4f}")
                print(f"  VAL   → DSC:{dice_str}  HD95:{val_m.get('hd95', 0):.2f}mm  Acc:{val_m['acc']:.3f}  [solo GT>0, P1/P3.1 corregido]")
                print(f"  VAL Det → Sens:{val_m['sensitivity']:.3f}  Spec:{val_m['specificity']:.3f}  F1_det:{val_m['f1_detection']:.3f}")
                cs = val_m['composite']
                print(f'  Composite: sqrt(DSC × F1_det) = {cs:.4f}  ← criterio de guardado')
                torch.cuda.reset_peak_memory_stats(device)
                if cs > best_score:
                    best_score = cs
                    best_epoch = epoch
                    torch.save({'epoch': epoch, 'model_state': _unwrap(model).state_dict(), 'optimizer': optimizer.state_dict(), 'val_dice': val_m['dice'], 'val_f1_det': val_m['f1_detection'], 'val_composite': cs, 'val_metrics': val_m, 'cfg': cfg.__dict__}, cfg.best_model_path)
                    print(f"  🏆 Nuevo mejor composite: {cs:.4f}  (DSC:{val_m['dice']:.4f} / F1_det:{val_m['f1_detection']:.4f})  → {cfg.best_model_path}")
                print('-' * 60)
        if is_main():
            history['train'].append({**train_m, 'epoch': epoch})
            if val_m:
                history['val'].append({**val_m, 'epoch': epoch})
            if epoch % cfg.save_every_n_epochs == 0:
                torch.save({'epoch': epoch, 'model_state': _unwrap(model).state_dict(), 'history': history, 'cfg': cfg.__dict__}, os.path.join(cfg.output_dir, f'ckpt_ep{epoch:03d}.pt'))
        if ws > 1:
            dist.barrier()
    if is_main():
        torch.save({'epoch': cfg.max_epochs, 'model_state': _unwrap(model).state_dict(), 'history': history, 'cfg': cfg.__dict__}, cfg.last_model_path)
        with open(os.path.join(cfg.output_dir, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)
        print(f'\n✅ Best composite: {best_score:.4f} (epoch {best_epoch})')
    cleanup_ddp()

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root')
    p.add_argument('--output-dir')
    p.add_argument('--cls-head', choices=['mlp', 'chebykan', 'bsplinekan'])
    p.add_argument('--max-epochs', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--seed', type=int)
    p.add_argument('--no-compile', action='store_true')
    return p.parse_args()
if __name__ == '__main__':
    args = parse_args()
    cfg = TrainConfig()
    if args.data_root:
        cfg.data_root = args.data_root
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.cls_head:
        cfg.cls_head_type = args.cls_head
    if args.max_epochs:
        cfg.max_epochs = args.max_epochs
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.lr:
        cfg.learning_rate = args.lr
    if args.seed:
        cfg.seed = args.seed
    cfg.use_compile = not args.no_compile
    os.makedirs(cfg.output_dir, exist_ok=True)
    if is_main():
        with open(os.path.join(cfg.output_dir, 'config.json'), 'w') as f:
            json.dump(cfg.__dict__, f, indent=2)
    train(cfg)
