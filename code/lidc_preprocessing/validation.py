import json
import os
from collections import defaultdict
from typing import Dict, List
import nibabel as nib
import numpy as np
import pandas as pd
from .utils import setup_logger
logger = setup_logger()

def validate_split(output_root: str, split: str) -> Dict[str, list]:
    issues: Dict[str, list] = defaultdict(list)
    split_dir = os.path.join(output_root, split)
    sm_path = os.path.join(split_dir, 'manifests', 'slice_manifest.csv')
    if os.path.exists(sm_path):
        sm = pd.read_csv(sm_path)
        for _, row in sm.iterrows():
            img_p = os.path.join(split_dir, row['image_path'])
            msk_p = os.path.join(split_dir, row['mask_path'])
            if not os.path.exists(img_p):
                issues['missing_images'].append(img_p)
                continue
            if not os.path.exists(msk_p):
                issues['missing_masks'].append(msk_p)
                continue
            if img_p.endswith('.npy') and msk_p.endswith('.npy'):
                img = np.load(img_p)
                msk = np.load(msk_p)
                if img.shape != msk.shape:
                    issues['dimension_mismatches'].append(f"{row['patient_id']}_slice_{row['slice_index']}: img={img.shape} mask={msk.shape}")
    vol_dir = os.path.join(split_dir, 'volumes')
    m3d_dir = os.path.join(split_dir, 'masks_3d')
    if os.path.isdir(vol_dir):
        for fname in sorted(os.listdir(vol_dir)):
            if not fname.endswith('.nii.gz'):
                continue
            vp = os.path.join(vol_dir, fname)
            mp = os.path.join(m3d_dir, fname)
            if not os.path.exists(mp):
                issues['missing_3d_masks'].append(fname)
                continue
            try:
                v_nii = nib.load(vp)
                m_nii = nib.load(mp)
                if v_nii.shape != m_nii.shape:
                    issues['3d_shape_mismatch'].append(f'{fname}: vol={v_nii.shape} mask={m_nii.shape}')
                if not np.allclose(v_nii.affine, m_nii.affine, atol=0.0001):
                    issues['3d_affine_mismatch'].append(fname)
            except Exception as exc:
                issues['3d_load_error'].append(f'{fname}: {exc}')
    pm_path = os.path.join(split_dir, 'manifests', 'patch_manifest.csv')
    if os.path.exists(pm_path):
        pm = pd.read_csv(pm_path)
        for _, row in pm.iterrows():
            ip = os.path.join(split_dir, row['image_path'])
            lp = os.path.join(split_dir, row['label_path'])
            if not os.path.exists(ip):
                issues['missing_patch_images'].append(ip)
            if not os.path.exists(lp):
                issues['missing_patch_masks'].append(lp)
            if row['malignancy_label'] not in (1, 2, 3, 4, 5):
                issues['invalid_labels'].append(f"{row['nodule_id']}: label={row['malignancy_label']} (should be 1-5)")
    return dict(issues)

def validate_dataset(output_root: str) -> Dict[str, Dict[str, list]]:
    report: Dict[str, Dict[str, list]] = {}
    for split in ('train', 'val', 'test'):
        if os.path.isdir(os.path.join(output_root, split)):
            report[split] = validate_split(output_root, split)
    return report

def print_validation_report(report: Dict[str, Dict[str, list]]) -> bool:
    all_ok = True
    for split, issues in report.items():
        total = sum((len(v) for v in issues.values()))
        if total == 0:
            logger.info('✅ %s: all checks passed.', split)
        else:
            all_ok = False
            logger.warning('⚠️  %s: %d issues found.', split, total)
            for category, items in issues.items():
                if items:
                    logger.warning('   %s (%d):', category, len(items))
                    for item in items[:5]:
                        logger.warning('      %s', item)
                    if len(items) > 5:
                        logger.warning('      … and %d more', len(items) - 5)
    return all_ok

def generate_dataset_summary(output_root: str, all_nodule_records: List[dict], all_patch_records: List[dict], splits: Dict[str, List[str]], exclusions: Dict[str, int], total_patients: int, total_scans: int) -> dict:
    split_stats = {}
    for sname in ('train', 'val', 'test'):
        pids = set(splits.get(sname, []))
        nods = [r for r in all_nodule_records if r['patient_id'] in pids]
        sm_path = os.path.join(output_root, sname, 'manifests', 'slice_manifest.csv')
        n_slices_nodule = 0
        n_slices_total = 0
        if os.path.exists(sm_path):
            sm = pd.read_csv(sm_path)
            n_slices_total = len(sm)
            n_slices_nodule = int((sm['nodule_count'] > 0).sum())
        split_stats[sname] = {'patients': len(pids), 'nodules': len(nods), 'slices_with_nodules': n_slices_nodule, 'total_slices': n_slices_total}
    label_dist = {'total': {f'class_{i}': 0 for i in range(1, 6)}}
    for sname in ('train', 'val', 'test'):
        pids = set(splits.get(sname, []))
        label_counts = {i: 0 for i in range(1, 6)}
        for r in all_nodule_records:
            if r['patient_id'] in pids:
                mal = r.get('malignancy_label')
                if mal and 1 <= mal <= 5:
                    label_counts[mal] += 1
                    label_dist['total'][f'class_{mal}'] += 1
        label_dist[sname] = {f'class_{i}': label_counts[i] for i in range(1, 6)}
    diameters = [r['diameter_mm'] for r in all_nodule_records if r.get('diameter_mm')]
    volumes = [r['volume_mm3'] for r in all_nodule_records if r.get('volume_mm3')]
    n_ann = [r['num_annotations'] for r in all_nodule_records if r.get('num_annotations')]

    def _stats(arr):
        if not arr:
            return {}
        a = np.array(arr, dtype=float)
        return {'min': round(float(a.min()), 2), 'mean': round(float(a.mean()), 2), 'median': round(float(np.median(a)), 2), 'max': round(float(a.max()), 2), 'std': round(float(a.std()), 2)}
    summary = {'processing_date': pd.Timestamp.now().strftime('%Y-%m-%d'), 'total_patients': total_patients, 'total_scans': total_scans, 'total_nodules_raw': exclusions.get('total_raw', 0), 'total_nodules_filtered': len(all_nodule_records), 'exclusions': {k: v for k, v in exclusions.items() if k != 'total_raw'}, 'splits': split_stats, 'label_distribution': label_dist, 'nodule_statistics': {'diameter_mm': _stats(diameters), 'volume_mm3': _stats(volumes)}, 'annotations_per_nodule': _stats(n_ann)}
    out_path = os.path.join(output_root, 'dataset_summary.json')
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info('Dataset summary saved → %s', out_path)
    return summary
