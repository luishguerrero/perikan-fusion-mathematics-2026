import argparse
import os
import pickle
import random
import shutil
import sys
import time
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchio as tio
from monai.networks.nets import SwinUNETR
from monai.transforms import Compose, EnsureChannelFirstd, LoadImaged, ScaleIntensityRanged, ToTensord
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_stage2 import compute_geometric_features
PATCH_SIZE = (96, 96, 96)
HU_MIN = -1000.0
HU_MAX = 400.0
CLASS_NAMES = {1: 'C1-Benigno', 2: 'C2-Benigno', 3: 'C3-Indeterminado', 4: 'C4-Maligno', 5: 'C5-Maligno'}

def get_pipeline_soft():
    return tio.Compose([tio.RandomNoise(mean=0.0, std=(0.01, 0.04), p=0.6), tio.RandomGamma(log_gamma=(-0.2, 0.2), p=0.5), tio.RandomBlur(std=(0.3, 0.8), p=0.4)])

def get_pipeline_medium():
    return tio.Compose([tio.RandomElasticDeformation(num_control_points=7, max_displacement=4.0, locked_borders=2, p=0.5), tio.RandomBlur(std=(0.3, 1.0), p=0.4), tio.RandomNoise(mean=0.0, std=(0.01, 0.06), p=0.5), tio.RandomGamma(log_gamma=(-0.25, 0.25), p=0.4)])

def get_pipeline_full():
    return tio.Compose([tio.RandomElasticDeformation(num_control_points=7, max_displacement=7.5, locked_borders=2, p=0.6), tio.RandomAnisotropy(axes=(0, 1, 2), downsampling=(1.5, 4.0), p=0.3), tio.RandomBlur(std=(0.5, 1.5), p=0.4), tio.RandomNoise(mean=0.0, std=(0.01, 0.08), p=0.5), tio.RandomGamma(log_gamma=(-0.3, 0.3), p=0.4)])
PIPELINES = [get_pipeline_soft, get_pipeline_medium, get_pipeline_full]

class SwinUNETR_Encoder(nn.Module):

    def __init__(self, img_size=(96, 96, 96), in_channels=1, seg_classes=2, feature_size=48):
        super().__init__()
        self.swin_unetr = SwinUNETR(img_size=img_size, in_channels=in_channels, out_channels=seg_classes, feature_size=feature_size, use_checkpoint=False)

    def _run_encoder(self, x):
        captured = {}
        enc10 = getattr(self.swin_unetr, 'encoder10', None)
        if enc10 is None:
            raise RuntimeError('encoder10 no encontrado en SwinUNETR.')
        handle = enc10.register_forward_hook(lambda m, i, o: captured.update({'enc10': o}))
        seg_logits = self.swin_unetr(x)
        handle.remove()
        return (captured['enc10'], seg_logits)

    @torch.no_grad()
    def forward(self, x):
        enc10_out, seg_logits = self._run_encoder(x)
        feat_vec = enc10_out.mean(dim=[2, 3, 4])
        geo_feats = compute_geometric_features(seg_logits)
        return torch.cat([feat_vec, geo_feats], dim=1)

    @torch.no_grad()
    def forward_pca(self, x):
        enc10_out, seg_logits = self._run_encoder(x)
        flat_np = enc10_out.flatten(start_dim=1).cpu().numpy()
        geo_feats = compute_geometric_features(seg_logits)
        geo_np = geo_feats.cpu().numpy()
        return (flat_np, geo_np)

def load_encoder(ckpt_path, device):
    model = SwinUNETR_Encoder(img_size=(96, 96, 96), in_channels=1, seg_classes=2, feature_size=48).to(device)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt.get('model_state', ckpt.get('model_state_dict', ckpt))
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    new_sd = {}
    for k, v in sd.items():
        if k.startswith('swin_unetr.'):
            new_sd[k] = v
        else:
            new_sd[f'swin_unetr.{k}'] = v
    result = model.load_state_dict(new_sd, strict=False)
    print(f'   Encoder cargado: {len(new_sd) - len(result.missing_keys)} params OK  | missing: {len(result.missing_keys)}')
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return model

def get_patch_transforms():
    return Compose([LoadImaged(keys=['image', 'mask']), EnsureChannelFirstd(keys=['image', 'mask']), ScaleIntensityRanged(keys=['image'], a_min=HU_MIN, a_max=HU_MAX, b_min=0.0, b_max=1.0, clip=True), ToTensord(keys=['image', 'mask'])])

def build_knn(X_orig, y_orig, k, metric, scaler=None, pid_orig=None):
    X = scaler.transform(X_orig) if scaler else X_orig
    n_query = min(len(X_orig), k * 10)
    knn = NearestNeighbors(n_neighbors=n_query, metric=metric, n_jobs=-1)
    knn.fit(X)
    return (knn, y_orig)

def knn_vote(feat_np, knn, y_orig, k, threshold, scaler=None, pid_orig=None, query_pid=None):
    X = scaler.transform(feat_np) if scaler else feat_np
    _, indices = knn.kneighbors(X)
    idx_flat = indices[0]
    if pid_orig is not None and query_pid is not None:
        mask = pid_orig[idx_flat] != query_pid
        idx_flat = idx_flat[mask]
    idx_k = idx_flat[:k]
    if len(idx_k) == 0:
        return (-1, 0.0)
    neighbor_labels = y_orig[idx_k]
    counts = np.bincount(neighbor_labels, minlength=2)
    pred = int(np.argmax(counts))
    conf = counts[pred] / len(idx_k)
    return (pred, conf)

def load_nifti(path):
    nii = nib.load(path)
    return (np.asarray(nii.dataobj), nii.affine)

def save_nifti(data, affine, path, dtype=None):
    if dtype is not None:
        data = data.astype(dtype)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), path)

def augment_and_extract(img_path, msk_path, pipeline, transforms, encoder, device, pca_scaler=None, pca_model=None):
    try:
        img_np, affine = load_nifti(img_path)
        msk_np, _ = load_nifti(msk_path)
        subject = tio.Subject(image=tio.ScalarImage(tensor=torch.from_numpy(img_np[None].astype(np.float32))), mask=tio.LabelMap(tensor=torch.from_numpy(msk_np[None].astype(np.float32))))
        aug = pipeline(subject)
        img_aug = aug['image'].data.squeeze().numpy().astype(np.float32)
        msk_aug = (aug['mask'].data.squeeze().numpy() > 0.5).astype(np.uint8)
        img_norm = np.clip(img_aug, HU_MIN, HU_MAX)
        img_norm = (img_norm - HU_MIN) / (HU_MAX - HU_MIN)
        img_t = torch.from_numpy(img_norm[None, None]).float().to(device)
        if pca_scaler is not None and pca_model is not None:
            flat_np, geo_np = encoder.forward_pca(img_t)
            flat_scaled = pca_scaler.transform(flat_np)
            pca_feat = pca_model.transform(flat_scaled)
            feat_np = np.concatenate([pca_feat, geo_np], axis=1)
        else:
            feat = encoder(img_t)
            feat_np = feat.cpu().numpy()
        return (img_aug, msk_aug, affine, feat_np)
    except Exception as e:
        print(f'      [WARN] augment_and_extract error: {e}')
        return None

def main():
    parser = argparse.ArgumentParser(description='Genera aumentaciones validadas con KNN inline (Estrategia S5)')
    parser.add_argument('--data-root', required=True, help='Raiz del dataset LIDC_processed')
    parser.add_argument('--stage1-ckpt', required=True, help='best_model.pt de Stage 1')
    parser.add_argument('--orig-features', required=True, help='Dir con train_x.pt, train_y.pt de originales')
    parser.add_argument('--target-per-class', type=int, default=800, help='Target muestras por clase C1,C2,C4,C5 (default:800)')
    parser.add_argument('--target-c3', type=int, default=1600, help='Target para C3 indeterminado (default:1600)')
    parser.add_argument('--max-attempts', type=int, default=40, help='Intentos max de aumentación por muestra (default:40 — subido de 15 para compensar umbral 6/7)')
    parser.add_argument('--knn-k', type=int, default=7, help='Vecinos KNN paciente-disjuntos a usar (default:7)')
    parser.add_argument('--knn-threshold', type=float, default=0.86, help='Fraccion minima vecinos de acuerdo — 0.86≈6/7 (default:0.86)')
    parser.add_argument('--knn-metric', default='euclidean', choices=['euclidean', 'cosine', 'manhattan'])
    parser.add_argument('--validate-benign', action='store_true', help='Validar benignos tambien con KNN (default: NO)')
    parser.add_argument('--only-classes', type=int, nargs='+', default=None, help='Procesar solo estas clases (ej: --only-classes 4 5). Si no se especifica, procesa todas.')
    parser.add_argument('--clear-classes', type=int, nargs='+', default=None, help='Eliminar augmentaciones existentes de estas clases del manifest y disco ANTES de generar. Hace backup del manifest. Ej: --clear-classes 4 5')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out-report-dir', default=None, help='Dir para reporte CSV/txt (default: output/aug_knn_validated)')
    args = parser.parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    BASE = os.path.dirname(os.path.abspath(__file__))
    split_dir = os.path.join(args.data_root, 'train')
    manifest_p = os.path.join(split_dir, 'manifests', 'patch_manifest.csv')
    out_img_dir = os.path.join(split_dir, 'augmentations', 'nodule_patches')
    out_msk_dir = os.path.join(split_dir, 'augmentations', 'nodule_patch_masks')
    report_dir = args.out_report_dir or os.path.join(BASE, 'output', 'aug_knn_validated')
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_msk_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    pca_scaler_path = os.path.join(args.orig_features, 'pca_scaler.pkl')
    pca_model_path = os.path.join(args.orig_features, 'pca_model.pkl')
    use_pca_mode = os.path.exists(pca_scaler_path) and os.path.exists(pca_model_path)
    pca_scaler = None
    pca_model = None
    if use_pca_mode:
        with open(pca_scaler_path, 'rb') as f:
            pca_scaler = pickle.load(f)
        with open(pca_model_path, 'rb') as f:
            pca_model = pickle.load(f)
    feature_mode = 'PCA+Flatten (20736d → 768d + 4geo = 772d)' if use_pca_mode else 'GAP (768d + 4geo = 772d)'
    print('\n' + '=' * 68)
    print('  GENERATE AUG — KNN VALIDATED (Estrategia S5)')
    print('=' * 68)
    print(f'  stage1_ckpt      : {args.stage1_ckpt}')
    print(f'  orig_features    : {args.orig_features}')
    print(f'  feature_mode     : {feature_mode}')
    print(f'  target/class     : {args.target_per_class}')
    print(f'  max_attempts     : {args.max_attempts}')
    print(f'  KNN k            : {args.knn_k}  threshold: {args.knn_threshold}')
    print(f'  validate_benign  : {args.validate_benign}')
    print(f'  clear_classes    : {args.clear_classes}')
    print(f'  device           : {device}')
    print('=' * 68 + '\n')
    print('[1] Cargando encoder Stage1 ...')
    encoder = load_encoder(args.stage1_ckpt, device)
    print('[2] Cargando features originales para KNN ...')
    X_orig = torch.load(os.path.join(args.orig_features, 'train_x.pt'), weights_only=False).float().numpy()
    y_orig = torch.load(os.path.join(args.orig_features, 'train_y.pt'), weights_only=False).long().numpy().ravel()
    pid_path = os.path.join(args.orig_features, 'train_pid.npy')
    if os.path.exists(pid_path):
        pid_orig = np.load(pid_path, allow_pickle=True).astype(str)
        print(f'    PIDs cargados: {len(pid_orig)}  pacientes únicos: {len(set(pid_orig))}')
        print(f'    KNN PACIENTE-DISJUNTO activado')
    else:
        pid_orig = None
        print(f'    AVISO: train_pid.npy no encontrado en {args.orig_features}')
        print(f'           Re-extrae features con extract_features.py para activar')
        print(f'           el KNN paciente-disjunto. Usando KNN estándar.')
    print(f'    X_orig: {X_orig.shape}  Ben:{(y_orig == 0).sum()}  Mal:{(y_orig == 1).sum()}')
    scaler = StandardScaler().fit(X_orig)
    knn, y_knn = build_knn(X_orig, y_orig, args.knn_k, args.knn_metric, scaler, pid_orig)
    print(f'    KNN construido: k={args.knn_k}  metric={args.knn_metric}')
    print(f'[3] Cargando manifest: {manifest_p} ...')
    if not os.path.exists(manifest_p):
        print(f'    ERROR: no encontrado')
        sys.exit(1)
    df = pd.read_csv(manifest_p)
    print(f'    Total patches: {len(df)}')
    if args.clear_classes:
        print(f'\n[3b] Limpiando aumentaciones de clases {args.clear_classes} ...')
        bk_path = manifest_p.replace('.csv', '_backup_pre_pca_regen.csv')
        df.to_csv(bk_path, index=False)
        print(f'    Backup guardado: {bk_path}')
        aug_mask = df['is_augmented'].fillna(False).astype(bool) & df['malignancy_label'].isin(args.clear_classes)
        aug_to_remove = df[aug_mask]
        print(f'    Augmentaciones a eliminar: {len(aug_to_remove)}')
        for cls in args.clear_classes:
            cnt = (aug_to_remove['malignancy_label'] == cls).sum()
            print(f'      C{cls}: {cnt}')
        deleted_files = 0
        for _, row in aug_to_remove.iterrows():
            for col in ['image_path', 'label_path']:
                fpath = os.path.join(split_dir, row[col])
                if os.path.exists(fpath):
                    os.remove(fpath)
                    deleted_files += 1
        print(f'    Archivos eliminados del disco: {deleted_files}')
        df = df[~aug_mask].reset_index(drop=True)
        df.to_csv(manifest_p, index=False)
        print(f'    Manifest actualizado: {len(df)} filas')
    if 'is_augmented' in df.columns:
        orig_df = df[df['is_augmented'].fillna(False) == False].copy()
    else:
        orig_df = df.copy()
    pos_df = orig_df[orig_df['malignancy_label'] > 0].copy()
    print(f'    Originales positivos: {len(pos_df)}')
    target_map = {1: args.target_per_class, 2: args.target_per_class, 3: args.target_c3, 4: args.target_per_class, 5: args.target_per_class}
    for c in [1, 2, 3, 4, 5]:
        cnt = (pos_df['malignancy_label'] == c).sum()
        print(f'      C{c}: {cnt}  →  necesita {max(0, target_map[c] - cnt)} aug')

    def cls_to_label(c):
        if c in (1, 2):
            return 0
        elif c in (4, 5):
            return 1
        return -1
    new_records = []
    report_rows = []
    transforms = get_patch_transforms()
    classes_to_run = args.only_classes if args.only_classes else [1, 2, 3, 4, 5]
    for clase in classes_to_run:
        clase_df = pos_df[pos_df['malignancy_label'] == clase].reset_index(drop=True)
        n_actual = len(clase_df)
        n_needed = max(0, target_map[clase] - n_actual)
        target_label = cls_to_label(clase)
        is_malignant = clase in [4, 5]
        do_validate = is_malignant or (args.validate_benign and clase in [1, 2])
        if n_needed == 0:
            print(f'\n[C{clase}] Ya tiene {n_actual} >= {target_map[clase]} — saltar')
            continue
        print(f"\n[C{clase} {CLASS_NAMES[clase]}] {n_actual} → necesita {n_needed}  validacion_KNN={('SI' if do_validate else 'NO')}")
        aug_idx = 0
        saved = 0
        total_att = 0
        total_rej = 0
        t0 = time.time()
        while saved < n_needed:
            row = clase_df.iloc[rng.randint(0, len(clase_df) - 1)]
            img_path = os.path.join(split_dir, row['image_path'])
            msk_path = os.path.join(split_dir, row['label_path'])
            if not (os.path.exists(img_path) and os.path.exists(msk_path)):
                continue
            if do_validate:
                pipeline_fn = get_pipeline_soft
            else:
                pipeline_fn = PIPELINES[total_att % len(PIPELINES)]
            pipeline = pipeline_fn()
            result = augment_and_extract(img_path, msk_path, pipeline, transforms, encoder, device, pca_scaler=pca_scaler, pca_model=pca_model)
            total_att += 1
            if result is None:
                continue
            img_aug, msk_aug, affine, feat_np = result
            if do_validate:
                pred_label, conf = knn_vote(feat_np, knn, y_knn, args.knn_k, args.knn_threshold, scaler, pid_orig=pid_orig, query_pid=str(row['patient_id']))
                passed = pred_label == target_label and conf >= args.knn_threshold
            else:
                pred_label = target_label
                conf = 1.0
                passed = True
            report_rows.append({'clase': clase, 'patient_id': str(row['patient_id']), 'nodule_id': str(row['nodule_id']), 'aug_idx': aug_idx, 'attempt_global': total_att, 'label_assigned': target_label, 'knn_pred': pred_label, 'knn_conf': round(conf, 4), 'validated': do_validate, 'passed': passed})
            if not passed:
                total_rej += 1
                if total_rej % 50 == 0:
                    print(f'    ... {total_rej} rechazados, {saved}/{n_needed} guardados  ({total_att} intentos)')
                if total_att > n_needed * args.max_attempts:
                    print(f'  AVISO: max_attempts*n_needed alcanzado para C{clase}. Guardados: {saved}/{n_needed}. Considera bajar knn_threshold o subir max_attempts.')
                    break
                continue
            fname = f"{row['patient_id']}_nodule_{row['nodule_id']}_knnval{aug_idx:04d}.nii.gz"
            img_rel = os.path.join('augmentations', 'nodule_patches', fname)
            msk_rel = os.path.join('augmentations', 'nodule_patch_masks', fname)
            save_nifti(img_aug, affine, os.path.join(out_img_dir, fname), np.float32)
            save_nifti(msk_aug, affine, os.path.join(out_msk_dir, fname), np.uint8)
            new_records.append({'patient_id': str(row['patient_id']), 'nodule_id': f"{row['nodule_id']}_knnval{aug_idx:04d}", 'image_path': img_rel, 'label_path': msk_rel, 'malignancy_label': int(clase), 'diameter_mm': 0.0, 'patch_size_voxels': str(list(PATCH_SIZE)), 'voxel_spacing_mm': '[]', 'centroid_in_patch': '[]', 'bbox_in_patch': '[]', 'num_radiologists': 0, 'volume_mm3': 0.0, 'is_augmented': True, 'is_negative': False, 'knn_validated': True, 'knn_conf': round(conf, 4)})
            aug_idx += 1
            saved += 1
            if saved % 50 == 0 or saved == n_needed:
                elapsed = time.time() - t0
                rate = saved / elapsed if elapsed > 0 else 0
                print(f'    [{saved}/{n_needed}]  intentos: {total_att}  rechazados: {total_rej}  tasa_exito: {saved / max(total_att, 1) * 100:.1f}%  vel: {rate:.1f} aug/s')
        elapsed = time.time() - t0
        print(f'  C{clase} DONE: {saved} guardados | {total_att} intentos | {total_rej} rechazados | {elapsed / 60:.1f} min')
    print(f'\n[5] Actualizando manifest ...')
    df_new = pd.DataFrame(new_records)
    for col in ['is_augmented', 'is_negative', 'knn_validated', 'knn_conf']:
        if col not in df.columns:
            df[col] = False if col != 'knn_conf' else 0.0
    df_combined = pd.concat([df, df_new], ignore_index=True)
    df_combined.to_csv(manifest_p, index=False)
    print(f'    Manifest actualizado: {len(df_combined)} total patches')
    print(f'[6] Guardando reporte ...')
    df_report = pd.DataFrame(report_rows)
    csv_path = os.path.join(report_dir, 'generation_report.csv')
    df_report.to_csv(csv_path, index=False)
    print(f'    CSV: {csv_path}')
    lines = []
    lines.append('=' * 68)
    lines.append('  RESUMEN — GENERATE AUG KNN VALIDATED (S5)')
    lines.append('=' * 68)
    lines.append(f'  feature_mode       : {feature_mode}')
    lines.append(f'  KNN k              : {args.knn_k}')
    lines.append(f'  KNN threshold      : {args.knn_threshold}')
    lines.append(f"  KNN paciente-disjunto: {('SI' if pid_orig is not None else 'NO (sin train_pid.npy)')}")
    lines.append(f'  max_attempts       : {args.max_attempts}')
    lines.append(f'  validate_benign    : {args.validate_benign}')
    lines.append('')
    lines.append(f'  Aumentados generados y guardados: {len(new_records)}')
    lines.append('')
    for clase in [1, 2, 3, 4, 5]:
        sub = df_report[df_report['clase'] == clase]
        if len(sub) == 0:
            continue
        guardados = sub['passed'].sum()
        rechazados = (~sub['passed']).sum()
        intentos = len(sub)
        conf_mean = sub[sub['passed']]['knn_conf'].mean() if guardados > 0 else 0
        lines.append(f'  C{clase} {CLASS_NAMES[clase]}:')
        lines.append(f'    Guardados   : {guardados}')
        lines.append(f'    Rechazados  : {rechazados}')
        lines.append(f'    Intentos    : {intentos}')
        lines.append(f'    Tasa exito  : {guardados / max(intentos, 1) * 100:.1f}%')
        lines.append(f'    Conf media  : {conf_mean:.3f}')
    lines.append('')
    lines.append('  Distribucion final en manifest:')
    pos_final = df_combined[df_combined['malignancy_label'] > 0]
    for c in [1, 2, 3, 4, 5]:
        cnt = (pos_final['malignancy_label'] == c).sum()
        lines.append(f'    C{c}: {cnt}')
    ben = pos_final['malignancy_label'].isin([1, 2]).sum()
    ind = (pos_final['malignancy_label'] == 3).sum()
    mal = pos_final['malignancy_label'].isin([4, 5]).sum()
    lines.append(f'  Agrupado → Benigno:{ben}  Indeterminado:{ind}  Maligno:{mal}')
    lines.append('=' * 68)
    summary = '\n'.join(lines)
    print('\n' + summary)
    txt_path = os.path.join(report_dir, 'generation_summary.txt')
    with open(txt_path, 'w') as f:
        f.write(summary + '\n')
    print(f'\n Siguiente paso:')
    print(f'   python extract_features.py \\')
    print(f'       --stage1-ckpt {args.stage1_ckpt} \\')
    print(f'       --output-dir runs/extracted_features_knnval')
    print(f'\n   (usar el manifest actualizado que ya incluye los aumentados validados)')
if __name__ == '__main__':
    main()
