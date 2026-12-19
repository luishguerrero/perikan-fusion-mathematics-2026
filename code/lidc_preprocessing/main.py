import gc
import os
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from .config import parse_args
from .data_loading import ensure_pylidc_config, get_all_patient_ids, load_patient_scan, get_scan_volume, get_scan_spacing
from .instance_management import NoduleInstance, create_nodule_instances_from_csv
from .extraction_2d import extract_and_save_2d
from .extraction_3d import save_patient_volume_and_mask, save_nodule_patches
from .manifests import save_slice_manifest, save_nodule_manifest, save_patch_manifest
from .splitting import assign_patients_to_splits
from .utils import setup_logger, save_checkpoint, load_checkpoint
from .validation import generate_dataset_summary
from .visualization import generate_all_splits_visualizations
logger = setup_logger()
_CLUSTER_TOL = 5.0

def load_nodule_labels(csv_path: str) -> Dict[str, List[dict]]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'CSV de etiquetas no encontrado: {csv_path}\nEjecuta generate_correct_gaussian_parameters.py primero.')
    df = pd.read_csv(csv_path)
    df['malignancy_label'] = df['malignancy_label'].astype(int)
    labels_by_patient: Dict[str, List[dict]] = {}
    for _, row in df.iterrows():
        pid = row['patient_id']
        labels_by_patient.setdefault(pid, []).append({'cluster_idx': int(row['cluster_idx']), 'malignancy_label': int(row['malignancy_label']), 'label_source': str(row['label_source']), 'diameter_mm': float(row['diameter_mm']), 'scores': str(row['scores']), 'consensus_method': str(row['consensus_method'])})
    logger.info('CSV cargado: %d pacientes con nódulos, %d nódulos totales', len(labels_by_patient), len(df))
    return labels_by_patient

def process_patient_with_nodules(patient_id: str, split: str, output_root: str, cfg, nodule_labels: Dict[str, List[dict]]) -> Optional[Dict]:
    try:
        scan = load_patient_scan(patient_id)
    except Exception as e:
        logger.warning('%s: error al cargar scan — %s', patient_id, e)
        return None
    if scan is None:
        return None
    volume = get_scan_volume(scan)
    spacing = get_scan_spacing(scan)
    clusters = scan.cluster_annotations(tol=_CLUSTER_TOL, verbose=False)
    instances, excl = create_nodule_instances_from_csv(annotations_clusters=clusters, patient_labels=nodule_labels[patient_id], volume_shape=volume.shape, spacing=spacing, clevel=cfg.clevel)
    if not instances:
        logger.warning('%s: ninguna instancia válida (excl=%s)', patient_id, excl)
        return None
    logger.info('%s [%s]: %d nódulos — clases=%s excl=%s', patient_id, split, len(instances), sorted({i.malignancy_label for i in instances}), excl)
    output_dir = os.path.join(output_root, split)
    slice_records: List[dict] = []
    if cfg.save_2d:
        slice_records = extract_and_save_2d(volume=volume, patient_id=patient_id, nodule_instances=instances, output_dir=output_dir, hu_window=cfg.hu_window, save_instance_masks=True, save_malignancy_masks=True)
    patch_records: List[dict] = []
    if cfg.save_3d:
        combined_mask = np.zeros(volume.shape, dtype=np.uint8)
        for inst in instances:
            combined_mask = np.maximum(combined_mask, inst.mask_full)
        save_patient_volume_and_mask(volume, combined_mask, spacing, patient_id, output_dir, scan=scan)
        nodules_data = [{'nodule_id': f'{inst.instance_id:03d}', 'mask_full_dhw': inst.mask_full, 'centroid_voxel': inst.centroid_voxel, 'label': inst.malignancy_label, 'avg_malignancy': None, 'num_annotations': inst.label_info.get('num_annotations', 0), 'volume_mm3': inst.volume_mm3, 'diameter_mm': inst.diameter_mm} for inst in instances]
        patch_records = save_nodule_patches(volume, nodules_data, spacing, patient_id, output_dir, cfg.patch_size, scan=scan)
    nodule_records = []
    for inst in instances:
        rec = inst.to_dict()
        rec['patient_id'] = patient_id
        rec['split'] = split
        rec['has_3d_patch'] = cfg.save_3d
        nodule_records.append(rec)
    gc.collect()
    return {'slice_records': slice_records, 'nodule_records': nodule_records, 'patch_records': patch_records}

def process_patient_negative(patient_id: str, split: str, output_root: str, cfg) -> Optional[Dict]:
    try:
        scan = load_patient_scan(patient_id)
    except Exception as e:
        logger.warning('%s (neg): error al cargar scan — %s', patient_id, e)
        return None
    if scan is None:
        return None
    volume = get_scan_volume(scan)
    spacing = get_scan_spacing(scan)
    output_dir = os.path.join(output_root, split)
    logger.info('%s [%s]: paciente negativo — %d slices', patient_id, split, volume.shape[0])
    slice_records: List[dict] = []
    if cfg.save_2d:
        slice_records = extract_and_save_2d(volume=volume, patient_id=patient_id, nodule_instances=[], output_dir=output_dir, hu_window=cfg.hu_window, save_instance_masks=True, save_malignancy_masks=True)
    if cfg.save_3d:
        empty_mask = np.zeros(volume.shape, dtype=np.uint8)
        save_patient_volume_and_mask(volume, empty_mask, spacing, patient_id, output_dir)
    gc.collect()
    return {'slice_records': slice_records, 'nodule_records': [], 'patch_records': []}

def main():
    cfg = parse_args()
    ensure_pylidc_config(cfg.input_root)
    cfg.ensure_output_dirs()
    logger.info('Cargando etiquetas desde: %s', cfg.nodule_labels_csv)
    nodule_labels = load_nodule_labels(cfg.nodule_labels_csv)
    patients_with_nodules = set(nodule_labels.keys())
    all_patient_ids = get_all_patient_ids()
    if cfg.max_patients > 0:
        all_patient_ids = all_patient_ids[:cfg.max_patients]
    patients_without_nodules = [pid for pid in all_patient_ids if pid not in patients_with_nodules]
    logger.info('Pacientes totales: %d  (con nódulos: %d  |  sin nódulos: %d)', len(all_patient_ids), len(patients_with_nodules & set(all_patient_ids)), len(patients_without_nodules))
    patient_nodule_data = {}
    for pid in all_patient_ids:
        if pid in patients_with_nodules:
            patient_nodule_data[pid] = [{'label': n['malignancy_label']} for n in nodule_labels[pid]]
        else:
            patient_nodule_data[pid] = [{'label': 0}]
    splits = assign_patients_to_splits(patient_nodule_data, seed=cfg.seed, stratify_by=cfg.stratify_by)
    for split_name, pids in splits.items():
        n_pos = sum((1 for p in pids if p in patients_with_nodules))
        n_neg = len(pids) - n_pos
        logger.info('  [%s] %d pacientes — con nódulos: %d  |  sin nódulos: %d', split_name, len(pids), n_pos, n_neg)
    processed = load_checkpoint(cfg.checkpoint_file) if cfg.resume else set()
    all_results = {s: {'slice_records': [], 'nodule_records': [], 'patch_records': []} for s in ['train', 'val', 'test']}
    for split_name in ['train', 'val', 'test']:
        pids = splits[split_name]
        logger.info('──── %s (%d pacientes) ────────────────────────────', split_name.upper(), len(pids))
        for i, pid in enumerate(pids, 1):
            if pid in processed:
                continue
            logger.info('  [%d/%d] %s', i, len(pids), pid)
            if pid in patients_with_nodules:
                result = process_patient_with_nodules(pid, split_name, cfg.output_root, cfg, nodule_labels)
            else:
                result = process_patient_negative(pid, split_name, cfg.output_root, cfg)
            if result is None:
                continue
            all_results[split_name]['slice_records'].extend(result['slice_records'])
            all_results[split_name]['nodule_records'].extend(result['nodule_records'])
            all_results[split_name]['patch_records'].extend(result['patch_records'])
            processed.add(pid)
            if i % 10 == 0:
                save_checkpoint(processed, cfg.checkpoint_file)
    logger.info('Guardando manifests...')
    for split_name in ['train', 'val', 'test']:
        mdir = os.path.join(cfg.output_root, split_name, 'manifests')
        os.makedirs(mdir, exist_ok=True)
        save_slice_manifest(all_results[split_name]['slice_records'], os.path.join(mdir, 'slice_manifest.csv'))
        save_nodule_manifest(all_results[split_name]['nodule_records'], os.path.join(mdir, 'nodule_manifest.csv'))
        save_patch_manifest(all_results[split_name]['patch_records'], os.path.join(mdir, 'patch_manifest.csv'))
    all_nodule = sum((all_results[s]['nodule_records'] for s in ['train', 'val', 'test']), [])
    all_patches = sum((all_results[s]['patch_records'] for s in ['train', 'val', 'test']), [])
    generate_dataset_summary(output_root=cfg.output_root, all_nodule_records=all_nodule, all_patch_records=all_patches, splits=splits, exclusions={}, total_patients=len(all_patient_ids), total_scans=len(all_patient_ids))
    logger.info('Generando visualizaciones de QA...')
    generate_all_splits_visualizations(output_root=cfg.output_root, n_per_class=10, n_no_nodule=10, seed=cfg.seed, hu_window=cfg.hu_window)
    logger.info('=' * 60)
    logger.info('PIPELINE COMPLETADO')
    for s in ['train', 'val', 'test']:
        n_nod = len(all_results[s]['nodule_records'])
        n_slc = len(all_results[s]['slice_records'])
        logger.info('  %-5s: %d nódulos  |  %d slices totales', s, n_nod, n_slc)
    logger.info('=' * 60)
if __name__ == '__main__':
    main()
