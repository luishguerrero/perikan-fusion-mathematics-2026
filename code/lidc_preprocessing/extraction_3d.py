import os
from typing import Dict, List, Tuple
import numpy as np
from .io_utils import build_affine, save_nifti

def save_patient_volume_and_mask(volume: np.ndarray, combined_mask: np.ndarray, spacing: Tuple[float, float, float], patient_id: str, output_dir: str, scan=None) -> Tuple[str, str]:
    affine = build_affine(spacing, scan=scan)
    vol_rel = os.path.join('volumes', f'{patient_id}.nii.gz')
    msk_rel = os.path.join('masks_3d', f'{patient_id}.nii.gz')
    save_nifti(volume, affine, os.path.join(output_dir, vol_rel), dtype=np.float32)
    save_nifti(combined_mask, affine, os.path.join(output_dir, msk_rel), dtype=np.uint8)
    return (vol_rel, msk_rel)

def _clamp(val: int, lo: int, hi: int) -> int:
    return max(lo, min(val, hi))

def extract_nodule_patch(volume: np.ndarray, nodule_mask_full: np.ndarray, centroid_voxel: Tuple[int, int, int], patch_size: Tuple[int, int, int]=(96, 96, 96)) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]:
    D, H, W = volume.shape
    pD, pH, pW = patch_size
    cz, cy, cx = centroid_voxel
    z0 = cz - pD // 2
    y0 = cy - pH // 2
    x0 = cx - pW // 2
    z0 = _clamp(z0, 0, max(D - pD, 0))
    y0 = _clamp(y0, 0, max(H - pH, 0))
    x0 = _clamp(x0, 0, max(W - pW, 0))
    z1 = z0 + pD
    y1 = y0 + pH
    x1 = x0 + pW
    patch_img = np.zeros(patch_size, dtype=np.float32)
    patch_msk = np.zeros(patch_size, dtype=np.uint8)
    az1 = min(z1, D)
    ay1 = min(y1, H)
    ax1 = min(x1, W)
    pd = az1 - z0
    ph = ay1 - y0
    pw = ax1 - x0
    patch_img[:pd, :ph, :pw] = volume[z0:az1, y0:ay1, x0:ax1]
    patch_msk[:pd, :ph, :pw] = nodule_mask_full[z0:az1, y0:ay1, x0:ax1]
    return (patch_img, patch_msk, (z0, y0, x0))

def save_nodule_patches(volume: np.ndarray, nodules_data: List[dict], spacing: Tuple[float, float, float], patient_id: str, output_dir: str, patch_size: Tuple[int, int, int]=(96, 96, 96), scan=None) -> List[dict]:
    affine = build_affine(spacing, scan=scan)
    patch_records: List[dict] = []
    for nd in nodules_data:
        nid = nd['nodule_id']
        fname = f'{patient_id}_nodule_{nid}.nii.gz'
        img_rel = os.path.join('nodule_patches', fname)
        msk_rel = os.path.join('nodule_patch_masks', fname)
        mask_dhw = nd['mask_full_dhw']
        centroid = nd['centroid_voxel']
        patch_img, patch_msk, origin = extract_nodule_patch(volume, mask_dhw, centroid, patch_size)
        save_nifti(patch_img, affine, os.path.join(output_dir, img_rel), dtype=np.float32)
        save_nifti(patch_msk, affine, os.path.join(output_dir, msk_rel), dtype=np.uint8)
        cz_p = centroid[0] - origin[0]
        cy_p = centroid[1] - origin[1]
        cx_p = centroid[2] - origin[2]
        nz, ny, nx = np.where(patch_msk > 0)
        if len(nz) > 0:
            bbox_in_patch = [int(nz.min()), int(ny.min()), int(nx.min()), int(nz.max()), int(ny.max()), int(nx.max())]
        else:
            bbox_in_patch = [0, 0, 0, 0, 0, 0]
        patch_records.append({'patient_id': patient_id, 'nodule_id': nid, 'image_path': img_rel, 'label_path': msk_rel, 'malignancy_label': nd['label'], 'diameter_mm': nd.get('diameter_mm', 0.0), 'patch_size_voxels': str(list(patch_size)), 'voxel_spacing_mm': str([round(s, 4) for s in spacing]), 'centroid_in_patch': str([cz_p, cy_p, cx_p]), 'bbox_in_patch': str(bbox_in_patch), 'num_radiologists': nd['num_annotations'], 'volume_mm3': nd.get('volume_mm3', 0.0)})
    return patch_records
