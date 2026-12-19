import os
from typing import List
import pandas as pd
try:
    from .utils import setup_logger
except ImportError:
    from utils import setup_logger
logger = setup_logger()

def save_slice_manifest(records: List[dict], output_path: str) -> None:
    if not records:
        logger.warning('Sin slice records — omitiendo %s', output_path)
        return
    df = pd.DataFrame(records)
    expected_cols = ['patient_id', 'slice_index', 'image_path', 'mask_binary_path', 'mask_instance_path', 'mask_malignancy_path', 'nodule_count', 'instance_ids', 'malignancy_labels', 'max_malignancy', 'min_malignancy', 'malignancy_class_1', 'malignancy_class_2', 'malignancy_class_3', 'malignancy_class_4', 'malignancy_class_5']
    for c in expected_cols:
        if c not in df.columns:
            df[c] = ''
    df = df[expected_cols]
    df.to_csv(output_path, index=False)
    logger.info('slice_manifest.csv guardado: %d filas → %s', len(df), output_path)

def save_nodule_manifest(records: List[dict], output_path: str) -> None:
    if not records:
        logger.warning('Sin nodule records — omitiendo %s', output_path)
        return
    df = pd.DataFrame(records)
    expected_cols = ['patient_id', 'split', 'instance_id', 'nodule_id', 'malignancy_label', 'label_source', 'consensus_method', 'has_majority', 'scores', 'num_annotations', 'diameter_mm', 'volume_mm3', 'centroid_voxel', 'bbox_voxels', 'slice_indices', 'n_slices', 'has_3d_patch']
    for c in expected_cols:
        if c not in df.columns:
            df[c] = ''
    df = df[expected_cols]
    df.to_csv(output_path, index=False)
    logger.info('nodule_manifest.csv guardado: %d filas → %s', len(df), output_path)

def save_patch_manifest(records: List[dict], output_path: str) -> None:
    if not records:
        logger.warning('Sin patch records — omitiendo %s', output_path)
        return
    df = pd.DataFrame(records)
    expected_cols = ['patient_id', 'nodule_id', 'image_path', 'label_path', 'malignancy_label', 'patch_size_voxels', 'voxel_spacing_mm', 'centroid_in_patch', 'bbox_in_patch', 'num_radiologists', 'volume_mm3', 'diameter_mm']
    for c in expected_cols:
        if c not in df.columns:
            df[c] = ''
    df = df[expected_cols]
    df.to_csv(output_path, index=False)
    logger.info('patch_manifest.csv guardado: %d filas → %s', len(df), output_path)
