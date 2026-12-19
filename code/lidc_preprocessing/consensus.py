from typing import Dict, List, Optional, Tuple
import numpy as np
from pylidc.utils import consensus as _pylidc_consensus

def generate_consensus_mask(annotations, clevel: float=0.5) -> Tuple[Optional[np.ndarray], Optional[tuple], Optional[list]]:
    try:
        mask_prob, cbbox, masks_individual = _pylidc_consensus(annotations, clevel=clevel, pad=None)
    except Exception:
        return (None, None, None)
    mask_binary = (mask_prob >= 0.5).astype(np.uint8)
    if np.sum(mask_binary) == 0:
        return (None, cbbox, masks_individual)
    return (mask_binary, cbbox, masks_individual)

def mask_volume_mm3(mask_binary: np.ndarray, spacing: Tuple[float, float, float]) -> float:
    voxel_vol = float(np.prod(spacing))
    return float(np.sum(mask_binary)) * voxel_vol

def diameter_from_mask(mask_binary: np.ndarray, spacing: Tuple[float, float, float]) -> float:
    vol_mm3 = mask_volume_mm3(mask_binary, spacing)
    if vol_mm3 <= 0:
        return 0.0
    return float(2.0 * (3.0 * vol_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0))

def insert_mask_into_volume(mask_binary: np.ndarray, cbbox: tuple, volume_shape: Tuple[int, int, int]) -> np.ndarray:
    full = np.zeros(volume_shape, dtype=np.uint8)
    full[cbbox] = np.maximum(full[cbbox], mask_binary)
    return full

def combine_masks_or(masks: List[np.ndarray]) -> np.ndarray:
    if not masks:
        raise ValueError('No masks to combine.')
    combined = masks[0].copy()
    for m in masks[1:]:
        combined = np.maximum(combined, m)
    return combined
