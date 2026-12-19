import os
from typing import Dict, List, Tuple
import numpy as np
from .io_utils import save_mask_png, save_slice_npy, save_slice_png
from .utils import setup_logger
logger = setup_logger()

def extract_and_save_2d(volume: np.ndarray, patient_id: str, nodule_instances: List, output_dir: str, hu_window: Tuple[int, int]=(-1000, 400), save_instance_masks: bool=True, save_malignancy_masks: bool=True) -> List[dict]:
    D, H, W = volume.shape
    img_dir = os.path.join(output_dir, 'axial_slices')
    msk_binary_dir = os.path.join(output_dir, 'nodule_masks_binary')
    os.makedirs(msk_binary_dir, exist_ok=True)
    if save_instance_masks:
        msk_instance_dir = os.path.join(output_dir, 'nodule_masks_instance')
        os.makedirs(msk_instance_dir, exist_ok=True)
    if save_malignancy_masks:
        msk_malignancy_dir = os.path.join(output_dir, 'nodule_masks_malignancy')
        os.makedirs(msk_malignancy_dir, exist_ok=True)
    binary_3d = np.zeros((D, H, W), dtype=np.uint8)
    for inst in nodule_instances:
        binary_3d = np.maximum(binary_3d, inst.mask_full)
    instance_3d = np.zeros((D, H, W), dtype=np.uint16)
    malignancy_3d = np.zeros((D, H, W), dtype=np.uint8)
    for inst in nodule_instances:
        mask_coords = np.where(inst.mask_full > 0)
        for z, y, x in zip(*mask_coords):
            if malignancy_3d[z, y, x] < inst.malignancy_label:
                instance_3d[z, y, x] = inst.instance_id
                malignancy_3d[z, y, x] = inst.malignancy_label
    slice_nodule_map: Dict[int, List] = {z: [] for z in range(D)}
    for inst in nodule_instances:
        for z in inst.slice_indices:
            if 0 <= z < D:
                slice_nodule_map[z].append(inst)
    slice_records: List[dict] = []
    for z in range(D):
        basename = f'{patient_id}_slice_{z:04d}'
        img_slice = volume[z]
        save_slice_png(img_slice, os.path.join(img_dir, basename + '.png'), hu_window)
        save_slice_npy(img_slice.astype(np.float32), os.path.join(img_dir, basename + '.npy'))
        mask_binary = binary_3d[z]
        save_mask_png(mask_binary, os.path.join(msk_binary_dir, basename + '.png'))
        save_slice_npy(mask_binary, os.path.join(msk_binary_dir, basename + '.npy'))
        if save_instance_masks:
            mask_instance = instance_3d[z]
            if mask_instance.max() > 0:
                mask_vis = (mask_instance.astype(float) / mask_instance.max() * 255).astype(np.uint8)
            else:
                mask_vis = mask_instance.astype(np.uint8)
            save_mask_png(mask_vis, os.path.join(msk_instance_dir, basename + '.png'))
            save_slice_npy(mask_instance, os.path.join(msk_instance_dir, basename + '.npy'))
        if save_malignancy_masks:
            mask_malignancy = malignancy_3d[z]
            mask_vis = (mask_malignancy.astype(float) / 5.0 * 255).astype(np.uint8)
            save_mask_png(mask_vis, os.path.join(msk_malignancy_dir, basename + '.png'))
            save_slice_npy(mask_malignancy, os.path.join(msk_malignancy_dir, basename + '.npy'))
        insts_here = slice_nodule_map[z]
        inst_ids = [inst.instance_id for inst in insts_here]
        malignancy_labels = [inst.malignancy_label for inst in insts_here]
        has_nodule = len(insts_here) > 0
        max_malignancy = max(malignancy_labels) if malignancy_labels else 0
        min_malignancy = min(malignancy_labels) if malignancy_labels else 0
        mal_counts = {i: malignancy_labels.count(i) for i in range(1, 6)}
        slice_records.append({'patient_id': patient_id, 'slice_index': z, 'image_path': os.path.join('axial_slices', basename + '.npy'), 'mask_binary_path': os.path.join('nodule_masks_binary', basename + '.npy'), 'mask_instance_path': os.path.join('nodule_masks_instance', basename + '.npy') if save_instance_masks else '', 'mask_malignancy_path': os.path.join('nodule_masks_malignancy', basename + '.npy') if save_malignancy_masks else '', 'nodule_count': len(insts_here), 'instance_ids': str(inst_ids), 'malignancy_labels': str(malignancy_labels), 'max_malignancy': max_malignancy, 'min_malignancy': min_malignancy, 'malignancy_class_1': mal_counts.get(1, 0), 'malignancy_class_2': mal_counts.get(2, 0), 'malignancy_class_3': mal_counts.get(3, 0), 'malignancy_class_4': mal_counts.get(4, 0), 'malignancy_class_5': mal_counts.get(5, 0)})
    logger.debug(f'Saved {D} slices for patient {patient_id} with {len(nodule_instances)} nodule instances')
    return slice_records
