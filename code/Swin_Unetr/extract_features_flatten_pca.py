import argparse
import os
import pickle
import numpy as np
import torch
import torch.multiprocessing
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from monai.networks.nets import SwinUNETR
torch.multiprocessing.set_sharing_strategy('file_system')
from config_train import TrainConfig
from dataset import LIDCNoduleDataset, get_val_transforms
from model_stage2 import compute_geometric_features, load_stage1_weights
PCA_COMPONENTS = 768

class SwinUNETR_BottleneckEncoder(nn.Module):

    def __init__(self, img_size=(96, 96, 96), in_channels=1, seg_classes=2, feature_size=48):
        super().__init__()
        try:
            self.swin_unetr = SwinUNETR(in_channels=in_channels, out_channels=seg_classes, feature_size=feature_size, use_checkpoint=False)
        except TypeError:
            self.swin_unetr = SwinUNETR(img_size=img_size, in_channels=in_channels, out_channels=seg_classes, feature_size=feature_size, use_checkpoint=False)

    @torch.no_grad()
    def forward(self, x):
        captured = {}
        enc10 = getattr(self.swin_unetr, 'encoder10', None)
        if enc10 is None:
            raise RuntimeError('encoder10 no encontrado en SwinUNETR.')

        def _hook(m, inp, out):
            captured['bn'] = out
        h = enc10.register_forward_hook(_hook)
        seg_logits = self.swin_unetr(x)
        h.remove()
        bn = captured['bn']
        flatten_bn = bn.flatten(start_dim=1).float()
        geo_feats = compute_geometric_features(seg_logits)
        return (flatten_bn.cpu(), geo_feats.cpu(), seg_logits)

@torch.no_grad()
def collect_raw(model, manifest_path, data_root, cfg, device, split_name):
    ds = LIDCNoduleDataset(manifest_path=manifest_path, data_root=data_root, transforms=get_val_transforms(cfg))
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True, persistent_workers=cfg.num_workers > 0)
    all_flats = []
    all_geos = []
    all_labels = []
    all_pids = []
    skipped = 0
    print(f'\n  Recolectando {split_name.upper()} ({len(ds)} parches)...')
    for batch in tqdm(loader, desc=split_name):
        has_nodule = batch['has_nodule']
        pos_mask = has_nodule.bool().cpu()
        if not pos_mask.any():
            skipped += (~pos_mask).sum().item()
            continue
        images = batch['image'][pos_mask].to(device)
        labels_pos = batch['label'][pos_mask].clamp(min=0).cpu()
        pids_pos = [batch['patient_id'][i] for i in pos_mask.nonzero(as_tuple=True)[0].tolist()]
        flat_bn, geo, _ = model(images)
        all_flats.append(flat_bn.numpy())
        all_geos.append(geo.numpy())
        all_labels.append(labels_pos.numpy())
        all_pids.extend(pids_pos)
        skipped += (~pos_mask).sum().item()
    print(f'    {split_name.upper()}: {len(all_pids)} positivos  |  {skipped} saltados')
    return (np.concatenate(all_flats, axis=0).astype(np.float32), np.concatenate(all_geos, axis=0).astype(np.float32), np.concatenate(all_labels, axis=0).astype(np.int64), np.array(all_pids, dtype=str))

def main():
    p = argparse.ArgumentParser(description='Extracción Flatten+PCA del bottleneck SwinUNETR (772 dims)')
    p.add_argument('--stage1-ckpt', required=True, help='Ruta al best_model.pt de Stage 1')
    p.add_argument('--output-dir', required=True, help='Directorio donde guardar los tensores .pt y el modelo PCA')
    p.add_argument('--train-manifest', type=str, default='', help='Override manifest para train split')
    p.add_argument('--pca-components', type=int, default=PCA_COMPONENTS, help=f'Componentes PCA (default: {PCA_COMPONENTS})')
    p.add_argument('--batch-size', type=int, default=4, help='Batch size (default: 4 — reducido por flatten 20736d)')
    p.add_argument('--num-workers', type=int, default=4)
    args = p.parse_args()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    cfg = TrainConfig()
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    cfg.mal_classes = 2
    print('=' * 64)
    print('EXTRACCIÓN FLATTEN + PCA — Bottleneck SwinUNETR')
    print(f'  dims entrada  : 768×3×3×3 = 20 736  (flatten bottleneck)')
    print(f'  dims salida   : PCA({args.pca_components}) + geo(4) = {args.pca_components + 4}')
    print(f'  stage1_ckpt  : {os.path.abspath(args.stage1_ckpt)}')
    print(f'  output_dir   : {os.path.abspath(args.output_dir)}')
    print(f'  device       : {device}')
    print('=' * 64)
    print('\n[1] Cargando encoder Stage 1 ...')
    model = SwinUNETR_BottleneckEncoder(img_size=cfg.img_size, in_channels=cfg.in_channels, seg_classes=cfg.seg_classes, feature_size=cfg.feature_size).to(device)
    ckpt = torch.load(args.stage1_ckpt, map_location='cpu', weights_only=False)
    sd = ckpt.get('model_state', ckpt.get('model_state_dict', ckpt))
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    new_sd = {}
    for k, v in sd.items():
        new_sd[k if k.startswith('swin_unetr.') else f'swin_unetr.{k}'] = v
    miss = model.load_state_dict(new_sd, strict=False).missing_keys
    print(f'   Pesos cargados  |  missing: {len(miss)}')
    for p_ in model.parameters():
        p_.requires_grad = False
    model.eval()
    print('\n[2] Recolectando features raw (sin PCA) ...')
    train_manifest = args.train_manifest or cfg.train_manifest
    flat_train, geo_train, y_train, pid_train = collect_raw(model, train_manifest, cfg.train_root, cfg, device, 'train')
    flat_val, geo_val, y_val, pid_val = collect_raw(model, cfg.val_manifest, cfg.val_root, cfg, device, 'val')
    print(f'\n   Train raw shape : {flat_train.shape}  (Ben={(y_train == 0).sum()}  Mal={(y_train == 1).sum()})')
    print(f'   Val   raw shape : {flat_val.shape}  (Ben={(y_val == 0).sum()}  Mal={(y_val == 1).sum()})')
    print(f'\n[3] Ajustando StandardScaler en train ({flat_train.shape}) ...')
    scaler = StandardScaler()
    flat_train_sc = scaler.fit_transform(flat_train)
    print(f'   Scaler ajustado.')
    print(f'[4] Ajustando PCA({args.pca_components}) en train ...')
    pca = PCA(n_components=args.pca_components, random_state=42)
    X_train_pca = pca.fit_transform(flat_train_sc)
    var_50pc = pca.explained_variance_ratio_[:50].sum() * 100
    var_all = pca.explained_variance_ratio_.sum() * 100
    print(f'   PCA ajustado.')
    print(f'   Varianza explicada — 50 PCs: {var_50pc:.1f}%  |  {args.pca_components} PCs: {var_all:.1f}%')
    print(f'\n[5] Aplicando PCA a val ...')
    X_val_pca = pca.transform(scaler.transform(flat_val))
    X_train = np.concatenate([X_train_pca, geo_train], axis=1)
    X_val = np.concatenate([X_val_pca, geo_val], axis=1)
    print(f'\n   X_train final: {X_train.shape}')
    print(f'   X_val   final: {X_val.shape}')
    print(f'\n[6] Guardando en {args.output_dir} ...')
    torch.save(torch.from_numpy(X_train).float(), os.path.join(args.output_dir, 'train_x.pt'))
    torch.save(torch.from_numpy(y_train).long(), os.path.join(args.output_dir, 'train_y.pt'))
    np.save(os.path.join(args.output_dir, 'train_pid.npy'), pid_train)
    torch.save(torch.from_numpy(X_val).float(), os.path.join(args.output_dir, 'val_x.pt'))
    torch.save(torch.from_numpy(y_val).long(), os.path.join(args.output_dir, 'val_y.pt'))
    np.save(os.path.join(args.output_dir, 'val_pid.npy'), pid_val)
    scaler_path = os.path.join(args.output_dir, 'pca_scaler.pkl')
    pca_path = os.path.join(args.output_dir, 'pca_model.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    with open(pca_path, 'wb') as f:
        pickle.dump(pca, f)
    print(f'   train_x.pt  train_y.pt  train_pid.npy  ✅')
    print(f'   val_x.pt    val_y.pt    val_pid.npy    ✅')
    print(f'   pca_scaler.pkl  pca_model.pkl          ✅')
    print(f"\n{'=' * 64}")
    print(f'  EXTRACCIÓN FLATTEN+PCA COMPLETADA')
    print(f"{'=' * 64}")
    print(f'  Dims salida        : {X_train.shape[1]}  (PCA {args.pca_components}d + geo 4d)')
    print(f'  Varianza PCA       : {var_all:.1f}%  (50 PCs = {var_50pc:.1f}%)')
    print(f'  Train: {X_train.shape[0]} muestras  (Ben={(y_train == 0).sum()}  Mal={(y_train == 1).sum()})')
    print(f'  Val  : {X_val.shape[0]} muestras  (Ben={(y_val == 0).sum()}  Mal={(y_val == 1).sum()})')
    print(f'  PIDs únicos train  : {len(set(pid_train.tolist()))}')
    print(f'  PIDs únicos val    : {len(set(pid_val.tolist()))}')
    print(f'\n  Siguiente paso:')
    print(f'    python generate_aug_knn_validated.py \\')
    print(f'        --orig-features {os.path.abspath(args.output_dir)} \\')
    print(f'        --knn-k 7 --knn-threshold 0.86 --max-attempts 40')
    print(f"{'=' * 64}")
if __name__ == '__main__':
    main()
