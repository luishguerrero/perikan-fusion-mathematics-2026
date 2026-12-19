import argparse
import os
import random
import sys
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torchio as tio
PATCH_SIZE = (96, 96, 96)

def get_augmentation_pipeline(seed: int=None) -> tio.Compose:
    return tio.Compose([tio.RandomElasticDeformation(num_control_points=7, max_displacement=7.5, locked_borders=2, p=0.4), tio.RandomAnisotropy(axes=(0, 1, 2), downsampling=(1.5, 4.0), p=0.3), tio.RandomBlur(std=(0.5, 1.5), p=0.4), tio.RandomNoise(mean=0.0, std=(0.01, 0.08), p=0.5), tio.RandomGamma(log_gamma=(-0.3, 0.3), p=0.4)])

def load_nifti(path: str):
    nii = nib.load(path)
    return (np.asarray(nii.dataobj), nii.affine)

def save_nifti(data: np.ndarray, affine: np.ndarray, path: str, dtype=None):
    if dtype is not None:
        data = data.astype(dtype)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), path)

def augment_positive_patch(img_path, msk_path, affine, patient_id, nodule_id, malignancy, aug_idx, out_img_dir, out_msk_dir, pipeline) -> dict:
    img_np, affine = load_nifti(img_path)
    msk_np, _ = load_nifti(msk_path)
    subject = tio.Subject(image=tio.ScalarImage(tensor=torch.from_numpy(img_np[None].astype(np.float32))), mask=tio.LabelMap(tensor=torch.from_numpy(msk_np[None].astype(np.float32))))
    aug_subject = pipeline(subject)
    img_aug = aug_subject['image'].data.squeeze().numpy().astype(np.float32)
    msk_aug = (aug_subject['mask'].data.squeeze().numpy() > 0.5).astype(np.uint8)
    fname = f'{patient_id}_nodule_{nodule_id}_aug{aug_idx:04d}.nii.gz'
    img_rel = os.path.join('augmentations', 'nodule_patches', fname)
    msk_rel = os.path.join('augmentations', 'nodule_patch_masks', fname)
    save_nifti(img_aug, affine, os.path.join(out_img_dir, fname), dtype=np.float32)
    save_nifti(msk_aug, affine, os.path.join(out_msk_dir, fname), dtype=np.uint8)
    return {'patient_id': patient_id, 'nodule_id': f'{nodule_id}_aug{aug_idx:04d}', 'image_path': img_rel, 'label_path': msk_rel, 'malignancy_label': malignancy, 'diameter_mm': 0.0, 'patch_size_voxels': str(list(PATCH_SIZE)), 'voxel_spacing_mm': '[]', 'centroid_in_patch': '[]', 'bbox_in_patch': '[]', 'num_radiologists': 0, 'volume_mm3': 0.0, 'is_augmented': True, 'is_negative': False}

def generate_negative_augmentations(split_dir, n_needed, out_img_dir, out_msk_dir, pipeline, rng, existing_neg_df) -> list:
    records = []
    neg_rows = existing_neg_df.sample(min(n_needed * 3, len(existing_neg_df)), random_state=42, replace=True).reset_index(drop=True)
    aug_idx = 0
    attempts = 0
    saved = 0
    while saved < n_needed and attempts < n_needed * 5:
        attempts += 1
        row = neg_rows.iloc[attempts % len(neg_rows)]
        img_path = os.path.join(split_dir, row['image_path'])
        msk_path = os.path.join(split_dir, row['label_path'])
        if not (os.path.exists(img_path) and os.path.exists(msk_path)):
            continue
        try:
            img_np, affine = load_nifti(img_path)
            msk_np, _ = load_nifti(msk_path)
        except Exception:
            continue
        subject = tio.Subject(image=tio.ScalarImage(tensor=torch.from_numpy(img_np[None].astype(np.float32))), mask=tio.LabelMap(tensor=torch.from_numpy(msk_np[None].astype(np.float32))))
        aug_subject = pipeline(subject)
        img_aug = aug_subject['image'].data.squeeze().numpy().astype(np.float32)
        msk_aug = (aug_subject['mask'].data.squeeze().numpy() > 0.5).astype(np.uint8)
        if msk_aug.sum() > 0:
            continue
        pid = str(row['patient_id'])
        nid = str(row['nodule_id'])
        fname = f'{pid}_{nid}_negaug{aug_idx:04d}.nii.gz'
        img_rel = os.path.join('augmentations', 'nodule_patches', fname)
        msk_rel = os.path.join('augmentations', 'nodule_patch_masks', fname)
        save_nifti(img_aug, affine, os.path.join(out_img_dir, fname), dtype=np.float32)
        save_nifti(msk_aug, affine, os.path.join(out_msk_dir, fname), dtype=np.uint8)
        records.append({'patient_id': pid, 'nodule_id': f'{nid}_negaug{aug_idx:04d}', 'image_path': img_rel, 'label_path': msk_rel, 'malignancy_label': 0, 'diameter_mm': 0.0, 'patch_size_voxels': str(list(PATCH_SIZE)), 'voxel_spacing_mm': '[]', 'centroid_in_patch': '[]', 'bbox_in_patch': '[]', 'num_radiologists': 0, 'volume_mm3': 0.0, 'is_augmented': True, 'is_negative': True})
        aug_idx += 1
        saved += 1
        if saved % 100 == 0:
            print(f'    Negativos generados: {saved}/{n_needed}')
    return records

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--target-per-class', type=int, default=800, help='Target para C1, C2, C4, C5 (default: 800)')
    parser.add_argument('--target-c3', type=int, default=1600, help='Target para C3 — debe igualar C1+C2 y C4+C5 para balancear las 3 clases agrupadas (default: 1600)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    target_map = {1: args.target_per_class, 2: args.target_per_class, 3: args.target_c3, 4: args.target_per_class, 5: args.target_per_class}
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    split_dir = os.path.join(args.data_root, 'train')
    manifest_p = os.path.join(split_dir, 'manifests', 'patch_manifest.csv')
    if not os.path.exists(manifest_p):
        print(f'❌ No se encontró: {manifest_p}')
        sys.exit(1)
    df = pd.read_csv(manifest_p)
    print(f'\n📋 Manifest actual: {len(df)} patches')
    orig_df = df[df.get('is_augmented', pd.Series([False] * len(df))).fillna(False) == False].copy()
    pos_df = orig_df[orig_df['malignancy_label'] > 0].copy()
    neg_df = df[df['malignancy_label'] == 0].copy()
    print(f'   Originales — positivos: {len(pos_df)}  negativos: {len(neg_df)}')
    print(f'\n   Targets por clase (3 clases agrupadas balanceadas):')
    print(f'   Benigno (C1+C2): {target_map[1]}+{target_map[2]} = {target_map[1] + target_map[2]}')
    print(f'   Indeter. (C3)  : {target_map[3]}')
    print(f'   Maligno (C4+C5): {target_map[4]}+{target_map[5]} = {target_map[4] + target_map[5]}')
    for c in range(1, 6):
        cnt = (pos_df['malignancy_label'] == c).sum()
        needed = max(0, target_map[c] - cnt)
        print(f'   C{c}: {cnt} actuales → necesita {needed} aumentaciones (target={target_map[c]})')
    out_img_dir = os.path.join(split_dir, 'augmentations', 'nodule_patches')
    out_msk_dir = os.path.join(split_dir, 'augmentations', 'nodule_patch_masks')
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_msk_dir, exist_ok=True)
    new_records = []
    pipeline = get_augmentation_pipeline(args.seed)
    print(f'\n🔄 Generando aumentaciones positivas...')
    for clase in range(1, 6):
        clase_df = df[df['malignancy_label'] == clase].reset_index(drop=True)
        n_actual = len(clase_df)
        n_needed = max(0, target_map[clase] - n_actual)
        if n_needed == 0:
            print(f'   C{clase}: ya tiene {n_actual} >= {target_map[clase]} — sin aumentar')
            continue
        print(f'\n   C{clase}: {n_actual} → generando {n_needed} aumentaciones (target={target_map[clase]})...')
        aug_idx = 0
        for i in range(n_needed):
            row = clase_df.iloc[rng.randint(0, len(clase_df) - 1)]
            img_path = os.path.join(split_dir, row['image_path'])
            msk_path = os.path.join(split_dir, row['label_path'])
            if not (os.path.exists(img_path) and os.path.exists(msk_path)):
                continue
            try:
                _, affine = load_nifti(img_path)
                record = augment_positive_patch(img_path=img_path, msk_path=msk_path, affine=affine, patient_id=str(row['patient_id']), nodule_id=str(row['nodule_id']), malignancy=int(clase), aug_idx=aug_idx, out_img_dir=out_img_dir, out_msk_dir=out_msk_dir, pipeline=pipeline)
                new_records.append(record)
                aug_idx += 1
            except Exception as e:
                print(f"     ⚠️  Error en {row['patient_id']}/{row['nodule_id']}: {e}")
                continue
            if (i + 1) % 100 == 0:
                print(f'     [{i + 1}/{n_needed}] C{clase} generados')
        print(f'   ✅ C{clase}: {aug_idx} aumentaciones guardadas')
    total_pos_final = sum(target_map.values())
    total_neg_final = total_pos_final
    n_neg_needed = max(0, total_neg_final - len(neg_df))
    print(f'\n🔄 Generando {n_neg_needed} parches negativos aumentados...')
    print(f'   (positivos finales={total_pos_final}, negativos actuales={len(neg_df)}, objetivo={total_neg_final})')
    neg_records = generate_negative_augmentations(split_dir=split_dir, n_needed=n_neg_needed, out_img_dir=out_img_dir, out_msk_dir=out_msk_dir, pipeline=pipeline, rng=rng, existing_neg_df=neg_df)
    new_records.extend(neg_records)
    print(f'   ✅ {len(neg_records)} negativos aumentados guardados')
    df_new = pd.DataFrame(new_records)
    for col in ['is_augmented', 'is_negative']:
        if col not in df.columns:
            df[col] = False
    df_combined = pd.concat([df, df_new], ignore_index=True)
    df_combined.to_csv(manifest_p, index=False)
    print(f"\n{'=' * 60}")
    print(f'✅ AUMENTACIÓN COMPLETADA')
    print(f"{'=' * 60}")
    pos_final = df_combined[df_combined['malignancy_label'] > 0]
    neg_final = df_combined[df_combined['malignancy_label'] == 0]
    print(f'\n   Total patches: {len(df_combined)}')
    print(f'   Positivos: {len(pos_final)}')
    for c in range(1, 6):
        cnt = (pos_final['malignancy_label'] == c).sum()
        print(f'     C{c}: {cnt}')
    ben = pos_final['malignancy_label'].isin([1, 2]).sum()
    ind = (pos_final['malignancy_label'] == 3).sum()
    mal = pos_final['malignancy_label'].isin([4, 5]).sum()
    print(f'   Agrupadas → Benigno:{ben}  Indeterminado:{ind}  Maligno:{mal}')
    print(f'   Negativos: {len(neg_final)}')
    print(f'   Ratio pos/neg: {len(pos_final) / max(len(neg_final), 1):.2f}')
    print(f"{'=' * 60}")
if __name__ == '__main__':
    main()
