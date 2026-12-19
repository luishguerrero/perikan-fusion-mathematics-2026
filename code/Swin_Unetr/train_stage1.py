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
from monai.losses import DiceCELoss, HausdorffDTLoss
from monai.metrics import HausdorffDistanceMetric
from monai.networks.nets import SwinUNETR
from model import DETECTION_MIN_VOXELS, load_pretrained_weights, count_parameters

class SwinUNETR_SegOnly(nn.Module):

    def __init__(self, img_size=(96, 96, 96), in_channels=1, seg_classes=2, feature_size=48):
        super().__init__()
        self.swin_unetr = SwinUNETR(img_size=img_size, in_channels=in_channels, out_channels=seg_classes, feature_size=feature_size, use_checkpoint=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.swin_unetr(x)

class Stage1Loss(nn.Module):

    def __init__(self, lambda_seg: float=1.0, lambda_hd: float=0.1):
        super().__init__()
        self.seg_loss = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False)
        self.hd_loss = HausdorffDTLoss(softmax=True, include_background=False, to_onehot_y=True, reduction='mean')
        self.lambda_seg = lambda_seg
        self.lambda_hd = lambda_hd

    def forward(self, seg_pred, seg_gt, has_nodule):
        l_seg = self.seg_loss(seg_pred, seg_gt)
        pos_mask = has_nodule.bool()
        if pos_mask.any():
            sp = seg_pred[pos_mask]
            sg = seg_gt[pos_mask]
            has_fg = sg.reshape(sg.size(0), -1).any(dim=1)
            if has_fg.any():
                l_hd = self.hd_loss(sp[has_fg], sg[has_fg])
            else:
                l_hd = torch.tensor(0.0, device=seg_pred.device)
        else:
            l_hd = torch.tensor(0.0, device=seg_pred.device)
        total = self.lambda_seg * l_seg + self.lambda_hd * l_hd
        return (total, l_seg, l_hd)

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

def train_one_epoch(model, loader, sampler, optimizer, loss_fn, device, epoch, scaler, cfg) -> Dict:
    model.train()
    sampler.set_epoch(epoch)
    sums = dict(loss=0.0, seg=0.0, hd=0.0, dice=0.0, dice_count=0, TP=0.0, FP=0.0, FN=0.0, TN=0.0)
    n = 0
    optimizer.zero_grad()
    ctx = autocast_ctx(cfg.precision, device)
    for bi, batch in enumerate(loader):
        images = batch['image'].to(device, non_blocking=True)
        masks = batch['mask'].to(device, non_blocking=True)
        has_nodule = batch['has_nodule_seg'].to(device, non_blocking=True)
        with ctx:
            seg_logits = model(images)
            loss, l_seg, l_hd = loss_fn(seg_logits, masks, has_nodule)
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
            TP, FP, FN, TN = batch_detection(seg_logits, has_nodule)
        real_loss = loss.item() * cfg.grad_accum_steps
        sums['loss'] += real_loss
        sums['seg'] += l_seg.item()
        sums['hd'] += l_hd.item() if l_hd.item() > 0 else 0
        if not np.isnan(dice):
            sums['dice'] += dice
            sums['dice_count'] += 1
        sums['TP'] += TP
        sums['FP'] += FP
        sums['FN'] += FN
        sums['TN'] += TN
        n += 1
        if is_main() and (bi + 1) % 10 == 0:
            dice_str = f'{dice:.4f}' if not np.isnan(dice) else 'N/A'
            print(f'  Ep{epoch:3d} | B{bi + 1:3d}/{len(loader)} | Loss:{real_loss:.4f} DSC:{dice_str} | TP:{TP:.0f} FP:{FP:.0f} FN:{FN:.0f} TN:{TN:.0f}')
    n = max(n, 1)
    m = {k: reduce_metric(sums[k] / n, device) for k in ['loss', 'seg', 'hd']}
    dc = max(sums['dice_count'], 1)
    m['dice'] = reduce_metric(sums['dice'] / dc, device)
    for k in ['TP', 'FP', 'FN', 'TN']:
        m[k] = reduce_metric(sums[k], device)
    tp, fn = (m['TP'], m['FN'])
    fp, tn = (m['FP'], m['TN'])
    m['sensitivity'] = tp / max(tp + fn, 1)
    m['specificity'] = tn / max(fp + tn, 1)
    m['precision'] = tp / max(tp + fp, 1)
    m['f1_detection'] = 2 * tp / max(2 * tp + fp + fn, 1)
    return m

@torch.no_grad()
def validate(model, loader, loss_fn, device, cfg) -> Dict:
    model.eval()
    sums = dict(loss=0.0, seg=0.0, hd=0.0, dice=0.0, dice_count=0, TP=0.0, FP=0.0, FN=0.0, TN=0.0)
    hd95_metric = HausdorffDistanceMetric(include_background=True, percentile=95, reduction='mean', get_not_nans=False)
    n = 0
    ctx = autocast_ctx(cfg.precision, device)
    for batch in loader:
        images = batch['image'].to(device, non_blocking=True)
        masks = batch['mask'].to(device, non_blocking=True)
        has_nodule = batch['has_nodule_seg'].to(device, non_blocking=True)
        with ctx:
            seg_logits = model(images)
            loss, l_seg, l_hd = loss_fn(seg_logits, masks, has_nodule)
        dice = batch_dice(seg_logits, masks)
        TP, FP, FN, TN = batch_detection(seg_logits, has_nodule)
        sums['loss'] += loss.item()
        sums['seg'] += l_seg.item()
        sums['hd'] += l_hd.item() if l_hd.item() > 0 else 0
        if not np.isnan(dice):
            sums['dice'] += dice
            sums['dice_count'] += 1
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
    m = {k: reduce_metric(sums[k] / n, device) for k in ['loss', 'seg', 'hd']}
    dc = max(sums['dice_count'], 1)
    m['dice'] = reduce_metric(sums['dice'] / dc, device)
    for k in ['TP', 'FP', 'FN', 'TN']:
        m[k] = reduce_metric(sums[k], device)
    tp, fn = (m['TP'], m['FN'])
    fp, tn = (m['FP'], m['TN'])
    m['sensitivity'] = tp / max(tp + fn, 1)
    m['specificity'] = tn / max(fp + tn, 1)
    m['precision'] = tp / max(tp + fp, 1)
    m['f1_detection'] = 2 * tp / max(2 * tp + fp + fn, 1)
    try:
        hd95_val = hd95_metric.aggregate()
        hd95_scalar = hd95_val.item() if torch.is_tensor(hd95_val) else float(hd95_val)
        hd95_scalar = 0.0 if hd95_scalar != hd95_scalar else hd95_scalar
    except Exception:
        hd95_scalar = 0.0
    m['hd95'] = reduce_metric(hd95_scalar, device)
    hd95_metric.reset()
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
        print('ETAPA 1 – Segmentación + Detección binaria')
        print('Sin cabeza de clasificación')
        print('Pérdida: DiceCELoss + HausdorffDTLoss')
        print('Métricas: DSC (seg) + F1_detection (det) separadas')
        print('  → Reinke et al., Nature Methods 2024')
        print('=' * 60)
        print(f'  output_dir  : {cfg.output_dir}')
        print(f'  max_epochs  : {cfg.max_epochs}')
        print(f'  lr          : {cfg.learning_rate}')
        print(f"  λ_seg / λ_hd: {cfg.lambda_seg} / {getattr(cfg, 'lambda_hd', 0.1)}")
        print(f'  precision   : {cfg.precision}')
        print('=' * 60)
        print(f'🖥️  {torch.cuda.get_device_name(local_rank)}')
    train_loader, val_loader, train_sampler = build_ddp_dataloaders(cfg, rank, ws)
    model = SwinUNETR_SegOnly(img_size=cfg.img_size, in_channels=cfg.in_channels, seg_classes=cfg.seg_classes, feature_size=cfg.feature_size).to(device)
    if cfg.pretrained_weights and cfg.pretrained_weights != '':
        _load_btcv_weights(model, cfg.pretrained_weights)
    count_parameters(model)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    loss_fn = Stage1Loss(lambda_seg=cfg.lambda_seg, lambda_hd=getattr(cfg, 'lambda_hd', 0.1)).to(device)
    use_scaler = cfg.precision == 'fp16'
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=cfg.warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=cfg.max_epochs - cfg.warmup_epochs, eta_min=1e-06)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[cfg.warmup_epochs])
    history = {'train': [], 'val': []}
    best_epoch = 0
    start_epoch = 1
    no_improve = 0
    resume_ckpt = getattr(cfg, 'resume_checkpoint', None)
    if resume_ckpt and os.path.exists(resume_ckpt):
        if is_main():
            print(f'\n🔄 Resumiendo desde: {resume_ckpt}')
        ckpt_r = torch.load(resume_ckpt, map_location=device, weights_only=False)
        sd = ckpt_r.get('model_state', ckpt_r.get('model_state_dict', {}))
        sd = {k.replace('module.', ''): v for k, v in sd.items()}
        model.module.load_state_dict(sd, strict=True)
        if 'optimizer' in ckpt_r:
            optimizer.load_state_dict(ckpt_r['optimizer'])
        start_epoch = ckpt_r.get('epoch', 0) + 1
        best_dice = ckpt_r.get('val_dice', 0.0)
        best_hd95 = ckpt_r.get('val_hd95', float('inf'))
        best_epoch = ckpt_r.get('epoch', 0)
        for _ in range(start_epoch - 1):
            scheduler.step()
        hist_path = os.path.join(cfg.output_dir, 'training_history.json')
        if os.path.exists(hist_path):
            with open(hist_path) as f:
                history = json.load(f)
        if is_main():
            print(f'   ✅ Reanudando desde época {start_epoch}  (best_dice={best_dice:.4f}  best_hd95={best_hd95:.2f}mm  época {best_epoch})')
    elif resume_ckpt:
        if is_main():
            print(f'   ⚠️  Checkpoint no encontrado: {resume_ckpt} — arrancando desde cero')
    early_stop_patience = getattr(cfg, 'early_stop_patience', 20)
    if not (resume_ckpt and os.path.exists(resume_ckpt)):
        best_dice = 0.0
        best_hd95 = float('inf')
    if is_main():
        print(f'\n🚀 Entrenamiento Etapa 1 — épocas {start_epoch} a {cfg.max_epochs}')
        print(f'   Early stopping: patience={early_stop_patience} validaciones consecutivas')
        print(f'   Criterio: DSC (primaria) + HD95 (bordes, margen 0.1)')
        print(f'   doi: 10.1038/s41592-023-02151-z')
        print('=' * 60)
    stop_signal = torch.zeros(1, dtype=torch.int32, device=device)
    for epoch in range(start_epoch, cfg.max_epochs + 1):
        t0 = time.time()
        train_m = train_one_epoch(model, train_loader, train_sampler, optimizer, loss_fn, device, epoch, scaler, cfg)
        scheduler.step()
        val_m = {}
        if epoch % cfg.val_interval == 0 or epoch == cfg.max_epochs:
            val_m = validate(model, val_loader, loss_fn, device, cfg)
            if is_main():
                lr = optimizer.param_groups[0]['lr']
                vram = torch.cuda.max_memory_allocated() / 1000000000.0
                elapsed = time.time() - t0
                print(f'\nEpoch {epoch:3d}/{cfg.max_epochs} | {elapsed:.1f}s | LR={lr:.2e} | VRAM={vram:.1f}GB')
                dice_str = f"{val_m['dice']:.4f}" if not math.isnan(val_m['dice']) else 'N/A'
                print(f"  VAL Seg  → DSC:{dice_str}  HD95:{val_m.get('hd95', float('nan')):.2f}mm  [solo GT>0, P1/P3.1 corregido]")
                print(f"  VAL Det  → Sens:{val_m['sensitivity']:.3f}  Spec:{val_m['specificity']:.3f}  Prec:{val_m['precision']:.3f}  F1_det:{val_m['f1_detection']:.3f}")
                print(f"  VAL Det  → TP:{val_m['TP']:.0f}  FP:{val_m['FP']:.0f}  FN:{val_m['FN']:.0f}  TN:{val_m['TN']:.0f}")
                dice_val = val_m['dice'] if not math.isnan(val_m.get('dice', float('nan'))) else 0.0
                hd95_val = val_m.get('hd95', float('inf'))
                dsc_improved = dice_val > best_dice + 0.0001
                hd95_improved = hd95_val < best_hd95 - 0.05
                dice_dentro_del_margen = dice_val > best_dice - 0.01
                if dsc_improved or (hd95_improved and dice_dentro_del_margen):
                    if dsc_improved:
                        best_dice = dice_val
                        best_epoch = epoch
                    if hd95_improved:
                        best_hd95 = hd95_val
                        if not dsc_improved:
                            best_epoch = epoch
                    no_improve = 0
                    torch.save({'epoch': epoch, 'model_state': model.module.state_dict(), 'optimizer': optimizer.state_dict(), 'val_dice': dice_val, 'val_hd95': hd95_val, 'val_f1_det': val_m['f1_detection'], 'val_metrics': val_m, 'cfg': cfg.__dict__, 'stage': 1}, cfg.best_model_path)
                    motivo = 'DICE' if dsc_improved else 'HD95 (bordes)'
                    print(f'  🏆 Nuevo mejor modelo por {motivo}: DSC={dice_val:.4f}  HD95={hd95_val:.2f}mm  → {cfg.best_model_path}')
                else:
                    no_improve += 1
                    print(f'  ⏳ Sin mejora: {no_improve}/{early_stop_patience}  (mejor DSC={best_dice:.4f}  HD95={best_hd95:.2f}mm  época {best_epoch})')
                    if no_improve >= early_stop_patience:
                        print(f'\n🛑 Early stopping activado.')
                        print(f'   {early_stop_patience} validaciones sin mejora en DSC ni HD95.')
                        print(f'   Criterio: Maier-Hein et al., Nat. Methods 2024')
                        print(f'   doi: 10.1038/s41592-023-02151-z')
                        print(f'   Mejor modelo: época {best_epoch}  DSC={best_dice:.4f}  HD95={best_hd95:.2f}mm')
                        stop_signal.fill_(1)
                        torch.save({'epoch': epoch, 'model_state': model.module.state_dict(), 'history': history, 'cfg': cfg.__dict__, 'stage': 1}, cfg.last_model_path)
                print('-' * 60)
                history['train'].append({**train_m, 'epoch': epoch})
                if val_m:
                    history['val'].append({**val_m, 'epoch': epoch})
                if epoch % cfg.save_every_n_epochs == 0:
                    torch.save({'epoch': epoch, 'model_state': model.module.state_dict(), 'optimizer': optimizer.state_dict(), 'history': history, 'cfg': cfg.__dict__, 'stage': 1}, os.path.join(cfg.output_dir, f'ckpt_ep{epoch:03d}.pt'))
        if ws > 1:
            dist.broadcast(stop_signal, src=0)
        if stop_signal.item() == 1:
            if is_main():
                with open(os.path.join(cfg.output_dir, 'training_history.json'), 'w') as f:
                    json.dump(history, f, indent=2)
            cleanup_ddp()
            return
        if ws > 1:
            dist.barrier()
    if is_main():
        torch.save({'epoch': cfg.max_epochs, 'model_state': model.module.state_dict(), 'history': history, 'cfg': cfg.__dict__, 'stage': 1}, cfg.last_model_path)
        with open(os.path.join(cfg.output_dir, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)
        print('\n' + '=' * 60)
        print('✅ ETAPA 1 COMPLETADA')
        print(f'   Best DSC  : {best_dice:.4f}  HD95: {best_hd95:.2f}mm  (epoch {best_epoch})')
        print(f'   Checkpoint: {cfg.best_model_path}')
        print('=' * 60)
        print('\n▶️  Siguiente paso:')
        print(f'   torchrun --nproc_per_node=2 train_stage2.py \\')
        print(f'       --stage1-ckpt {cfg.best_model_path} \\')
        print(f'       --output-dir runs/stage2_mlp_gap \\')
        print(f'       --cls-head mlp')
    cleanup_ddp()

def _load_btcv_weights(model: SwinUNETR_SegOnly, checkpoint_path: str):
    print(f'\n📦 Cargando pesos BTCV desde: {checkpoint_path}')
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if 'state_dict' in ckpt:
        sd = ckpt['state_dict']
    elif 'model' in ckpt:
        sd = ckpt['model']
    else:
        sd = ckpt
    new_sd = {}
    for k, v in sd.items():
        k = k.replace('module.', '')
        if 'out.conv.conv.weight' in k or 'out.conv.conv.bias' in k:
            continue
        nk = f'swin_unetr.{k}' if not k.startswith('swin_unetr.') else k
        new_sd[nk] = v
    result = model.load_state_dict(new_sd, strict=False)
    enc_keys = [k for k in new_sd if 'swinViT' in k or 'encoder' in k]
    print(f'   ✅ Encoder cargado ({len(enc_keys)} capas)\n')
    if not enc_keys:
        raise RuntimeError('❌ El encoder BTCV no se cargó.')

def parse_args():
    p = argparse.ArgumentParser(description='Etapa 1 – Segmentación + Detección')
    p.add_argument('--data-root')
    p.add_argument('--output-dir')
    p.add_argument('--pretrained-weights')
    p.add_argument('--max-epochs', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--seed', type=int)
    p.add_argument('--resume', type=str, default=None, help='Ruta al checkpoint para reanudar')
    p.add_argument('--early-stop-patience', type=int, default=20, help='Validaciones sin mejora antes de parar (default: 20)')
    return p.parse_args()
if __name__ == '__main__':
    args = parse_args()
    cfg = TrainConfig()
    if args.data_root:
        cfg.data_root = args.data_root
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.pretrained_weights:
        cfg.pretrained_weights = args.pretrained_weights
    if args.max_epochs:
        cfg.max_epochs = args.max_epochs
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.lr:
        cfg.learning_rate = args.lr
    if args.seed:
        cfg.seed = args.seed
    cfg.resume_checkpoint = args.resume
    cfg.early_stop_patience = args.early_stop_patience
    os.makedirs(cfg.output_dir, exist_ok=True)
    if is_main():
        with open(os.path.join(cfg.output_dir, 'config.json'), 'w') as f:
            json.dump(cfg.__dict__, f, indent=2)
    train(cfg)
