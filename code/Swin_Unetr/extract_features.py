import argparse
import os
import torch
from tqdm import tqdm
from monai.networks.nets import SwinUNETR
import torch.nn as nn
from config_train import TrainConfig
from dataset import LIDCNoduleDataset, get_val_transforms
from model_stage2 import compute_geometric_features, load_stage1_weights

class SwinUNETR_Encoder(nn.Module):

    def __init__(self, img_size=(96, 96, 96), in_channels=1, seg_classes=2, feature_size=48):
        super().__init__()
        try:
            self.swin_unetr = SwinUNETR(in_channels=in_channels, out_channels=seg_classes, feature_size=feature_size, use_checkpoint=False)
        except TypeError:
            self.swin_unetr = SwinUNETR(img_size=img_size, in_channels=in_channels, out_channels=seg_classes, feature_size=feature_size, use_checkpoint=False)

    def forward(self, x):
        captured = {}
        enc10 = getattr(self.swin_unetr, 'encoder10', None)
        if enc10 is not None:

            def _hook(m, i, o):
                captured['enc10'] = o
            h = enc10.register_forward_hook(_hook)
        seg_logits = self.swin_unetr(x)
        if enc10 is not None:
            h.remove()
        if 'enc10' not in captured:
            raise RuntimeError('No se capturó encoder10.')
        feat_bn = captured['enc10'].mean(dim=[2, 3, 4])
        feat_vec = feat_bn
        geo_feats = compute_geometric_features(seg_logits)
        x_cls = torch.cat([feat_vec, geo_feats], dim=1)
        return (x_cls, seg_logits)

@torch.no_grad()
def extract_split(model, manifest_path, data_root, cfg, device, split_name, output_dir):
    ds = LIDCNoduleDataset(manifest_path=manifest_path, data_root=data_root, transforms=get_val_transforms(cfg))
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True, persistent_workers=cfg.num_workers > 0)
    all_features = []
    all_labels = []
    all_patient_ids = []
    skipped = 0
    print(f'\n🔄 Extrayendo {split_name.upper()} ({len(ds)} parches)...')
    for batch in tqdm(loader, desc=split_name):
        has_nodule = batch['has_nodule'].to(device)
        labels = batch['label'].to(device)
        pos_mask = has_nodule.bool().cpu()
        if not pos_mask.any():
            skipped += (~pos_mask).sum().item()
            continue
        images = batch['image'][pos_mask].to(device)
        labels_pos = labels[pos_mask].clamp(min=0).to(device)
        pids_pos = [batch['patient_id'][i] for i in pos_mask.nonzero(as_tuple=True)[0].tolist()]
        x_cls, _ = model(images)
        all_features.append(x_cls.cpu())
        all_labels.append(labels_pos.cpu())
        all_patient_ids.extend(pids_pos)
        skipped += (~pos_mask).sum().item()
    features_tensor = torch.cat(all_features, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)
    x_path = os.path.join(output_dir, f'{split_name}_x.pt')
    y_path = os.path.join(output_dir, f'{split_name}_y.pt')
    pid_path = os.path.join(output_dir, f'{split_name}_pid.npy')
    torch.save(features_tensor, x_path)
    torch.save(labels_tensor, y_path)
    import numpy as np
    np.save(pid_path, np.array(all_patient_ids, dtype=str))
    n_ben = (labels_tensor == 0).sum().item()
    n_mal = (labels_tensor == 1).sum().item()
    print(f'   ✅ {split_name.upper()} guardado:')
    print(f'      X: {features_tensor.shape}  Y: {labels_tensor.shape}')
    print(f'      PIDs: {pid_path}  ({len(all_patient_ids)} únicos: {len(set(all_patient_ids))})')
    print(f'      Benigno: {n_ben}  Maligno: {n_mal}')
    print(f'      Saltados (neg/C3): {skipped}')
    return features_tensor.shape[0]

def main():
    p = argparse.ArgumentParser(description='Extraer características 772-dim del encoder SwinUNETR')
    p.add_argument('--stage1-ckpt', required=True, help='Ruta al best_model.pt de Stage 1')
    p.add_argument('--output-dir', default='runs/extracted_features', help='Directorio donde guardar los tensores .pt')
    p.add_argument('--train-manifest', type=str, default='', help='Override manifest for train split. Empty = use cfg.train_manifest (includes augmentations).')
    p.add_argument('--batch-size', type=int, default=8, help='Batch size para extracción (default: 8)')
    p.add_argument('--num-workers', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    cfg = TrainConfig()
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    cfg.mal_classes = 2
    print('=' * 60)
    print('EXTRACCIÓN DE CARACTERÍSTICAS — Stage 1 encoder')
    print(f'  stage1_ckpt : {os.path.abspath(args.stage1_ckpt)}')
    print(f'  output_dir  : {os.path.abspath(args.output_dir)}')
    print(f'  device      : {device}')
    print('=' * 60)
    model = SwinUNETR_Encoder(img_size=cfg.img_size, in_channels=cfg.in_channels, seg_classes=cfg.seg_classes, feature_size=cfg.feature_size).to(device)
    print(f'\n📦 Cargando pesos Stage 1...')
    ckpt = torch.load(args.stage1_ckpt, map_location='cpu', weights_only=False)
    sd = ckpt.get('model_state', ckpt.get('model_state_dict', ckpt))
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    new_sd = {}
    for k, v in sd.items():
        if k.startswith('swin_unetr.'):
            new_sd[k] = v
        else:
            new_sd[f'swin_unetr.{k}'] = v
    result = model.load_state_dict(new_sd, strict=False)
    print(f'   ✅ Cargados: {len(new_sd) - len(result.missing_keys)} parámetros')
    print(f'   ⚠️  Missing: {len(result.missing_keys)}')
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    train_manifest = args.train_manifest if args.train_manifest else cfg.train_manifest
    print(f'\n🔄 Extrayendo TRAIN...')
    print(f'   Manifest: {train_manifest}')
    n_train = extract_split(model, train_manifest, cfg.train_root, cfg, device, 'train', args.output_dir)
    print(f'\n🔄 Extrayendo VAL...')
    n_val = extract_split(model, cfg.val_manifest, cfg.val_root, cfg, device, 'val', args.output_dir)
    print(f"\n{'=' * 60}")
    print(f'✅ EXTRACCIÓN COMPLETADA')
    print(f'   Train: {n_train} muestras → {args.output_dir}/train_x.pt')
    print(f'   Val  : {n_val}   muestras → {args.output_dir}/val_x.pt')
    print(f'\n▶️  Siguiente paso:')
    print(f'   python benchmark_heads.py --features-dir {args.output_dir}')
    print(f"{'=' * 60}")
if __name__ == '__main__':
    main()
