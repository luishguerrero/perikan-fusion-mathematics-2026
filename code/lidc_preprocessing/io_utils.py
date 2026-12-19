import os
from typing import Tuple
import nibabel as nib
import numpy as np
from PIL import Image

def normalize_hu_for_png(img_hu: np.ndarray, window: Tuple[int, int]=(-1000, 400)) -> np.ndarray:
    lo, hi = window
    clipped = np.clip(img_hu, lo, hi).astype(np.float32)
    normed = (clipped - lo) / (hi - lo)
    return (normed * 255.0).astype(np.uint8)

def save_slice_png(arr_hu: np.ndarray, path: str, hu_window: Tuple[int, int]=(-1000, 400)) -> None:
    img_uint8 = normalize_hu_for_png(arr_hu, hu_window)
    Image.fromarray(img_uint8, mode='L').save(path)

def save_slice_npy(arr: np.ndarray, path: str) -> None:
    np.save(path, arr)

def save_mask_png(mask: np.ndarray, path: str) -> None:
    img = mask.astype(np.uint8) * 255
    Image.fromarray(img, mode='L').save(path)

def build_affine(spacing: Tuple[float, float, float], scan=None) -> np.ndarray:
    sz, sy, sx = spacing
    if scan is not None:
        try:
            iop = np.array(scan.image_orientation_patient, dtype=np.float64)
            row_cos = iop[:3]
            col_cos = iop[3:]
            normal = np.cross(row_cos, col_cos)
            affine = np.eye(4, dtype=np.float64)
            affine[:3, 0] = normal * sz
            affine[:3, 1] = col_cos * sy
            affine[:3, 2] = row_cos * sx
            ipp = np.array(scan.image_position_patient, dtype=np.float64)
            affine[:3, 3] = ipp
            return affine
        except Exception:
            pass
    aff = np.eye(4, dtype=np.float64)
    aff[0, 0] = -sx
    aff[1, 1] = -sy
    aff[2, 2] = sz
    return aff

def save_nifti(data: np.ndarray, affine: np.ndarray, path: str, dtype=None) -> None:
    if dtype is not None:
        data = data.astype(dtype)
    nii = nib.Nifti1Image(data, affine)
    nib.save(nii, path)

def load_nifti(path: str) -> Tuple[np.ndarray, np.ndarray]:
    nii = nib.load(path)
    return (np.asarray(nii.dataobj), nii.affine)

def verify_nifti_vs_pylidc(nifti_path: str, scan, slice_idx: int=50) -> bool:
    nii = nib.load(nifti_path)
    vol_nifti = np.asarray(nii.dataobj).astype(np.float32)
    vol_pylidc = np.transpose(scan.to_volume(), (2, 0, 1)).astype(np.float32)
    slice_idx = int(np.clip(slice_idx, 0, min(vol_nifti.shape[0], vol_pylidc.shape[0]) - 1))
    s_nifti = vol_nifti[slice_idx]
    s_pylidc = vol_pylidc[slice_idx]
    match = np.allclose(s_nifti, s_pylidc, atol=1.0)
    max_diff = float(np.abs(s_nifti - s_pylidc).max())
    print(f'verify_nifti_vs_pylidc | slice={slice_idx} | coincide={match} | max_diff={max_diff:.2f} HU')
    if not match:
        print(f'  NIfTI shape={vol_nifti.shape}  pylidc shape={vol_pylidc.shape}')
        s_flipped = vol_nifti[vol_nifti.shape[0] - 1 - slice_idx]
        match_flipped = np.allclose(s_flipped, s_pylidc, atol=1.0)
        print(f'  ¿Coincide con Z invertido (slice {vol_nifti.shape[0] - 1 - slice_idx})? {match_flipped}')
    return match
