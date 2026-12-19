from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
try:
    from pylidc.utils import consensus as pylidc_consensus
    _PYLIDC_OK = True
except ImportError:
    _PYLIDC_OK = False

@dataclass
class NoduleInstance:
    instance_id: int
    malignancy_label: int
    mask_full: np.ndarray
    centroid_voxel: Tuple[int, int, int]
    volume_mm3: float
    diameter_mm: float
    label_info: Dict = field(default_factory=dict)

    @property
    def slice_indices(self) -> List[int]:
        return [z for z in range(self.mask_full.shape[0]) if self.mask_full[z].any()]

    def to_dict(self) -> Dict:
        slices = self.slice_indices
        coords = np.argwhere(self.mask_full > 0)
        bbox = [int(coords[:, i].min()) for i in range(3)] + [int(coords[:, i].max()) for i in range(3)] if len(coords) else [0, 0, 0, 0, 0, 0]
        return {'instance_id': self.instance_id, 'nodule_id': f'{self.instance_id:03d}', 'malignancy_label': self.malignancy_label, 'diameter_mm': round(self.diameter_mm, 4), 'volume_mm3': round(self.volume_mm3, 4), 'centroid_voxel': str(list(self.centroid_voxel)), 'bbox_voxels': str(bbox), 'slice_indices': str(slices), 'n_slices': len(slices), 'num_annotations': self.label_info.get('num_annotations', 0), 'scores': self.label_info.get('scores', ''), 'label_source': self.label_info.get('label_source', ''), 'consensus_method': self.label_info.get('consensus_method', ''), 'has_majority': str(self.label_info.get('label_source', '') == 'majority')}

def _build_consensus_mask(annotations, volume_shape: Tuple[int, int, int], clevel: float=0.5) -> Optional[np.ndarray]:
    if not _PYLIDC_OK:
        return None
    try:
        mask, cbbox, _ = pylidc_consensus(annotations, clevel=clevel, pad=None)
        if mask is None or mask.sum() == 0:
            return None
        mask_dhw = (mask >= 0.5).astype(np.uint8).transpose(2, 0, 1)
        d_slc = slice(cbbox[2].start, min(cbbox[2].stop, volume_shape[0]))
        h_slc = slice(cbbox[0].start, min(cbbox[0].stop, volume_shape[1]))
        w_slc = slice(cbbox[1].start, min(cbbox[1].stop, volume_shape[2]))
        nd = d_slc.stop - d_slc.start
        nh = h_slc.stop - h_slc.start
        nw = w_slc.stop - w_slc.start
        full = np.zeros(volume_shape, dtype=np.uint8)
        full[d_slc, h_slc, w_slc] = mask_dhw[:nd, :nh, :nw]
        return full
    except Exception:
        return None

def _build_union_mask(annotations, volume_shape: Tuple[int, int, int]) -> Optional[np.ndarray]:
    full = np.zeros(volume_shape, dtype=np.uint8)
    ok = False
    for ann in annotations:
        try:
            local_mask = ann.boolean_mask()
            bbox = ann.bbox()
            sh, sw, sd = (bbox[0], bbox[1], bbox[2])
            local_dhw = local_mask.transpose(2, 0, 1).astype(np.uint8)
            d0, d1 = (sd.start, sd.stop)
            h0, h1 = (sh.start, sh.stop)
            w0, w1 = (sw.start, sw.stop)
            d1 = min(d1, volume_shape[0])
            h1 = min(h1, volume_shape[1])
            w1 = min(w1, volume_shape[2])
            if d1 > d0 and h1 > h0 and (w1 > w0):
                pd = d1 - d0
                ph = h1 - h0
                pw = w1 - w0
                full[d0:d1, h0:h1, w0:w1] = np.maximum(full[d0:d1, h0:h1, w0:w1], local_dhw[:pd, :ph, :pw])
                ok = True
        except Exception:
            continue
    return full if ok and full.sum() > 0 else None

def _compute_geometry(mask: np.ndarray, spacing: Tuple[float, float, float]) -> Tuple[float, Tuple[int, int, int]]:
    voxel_vol = float(np.prod(spacing))
    vol_mm3 = float(mask.sum()) * voxel_vol
    coords = np.argwhere(mask > 0)
    centroid = tuple((int(c) for c in coords.mean(axis=0))) if len(coords) else (0, 0, 0)
    return (vol_mm3, centroid)

def create_nodule_instances_from_csv(annotations_clusters: List, patient_labels: List[Dict], volume_shape: Tuple[int, int, int], spacing: Tuple[float, float, float], clevel: float=0.5, min_diameter_mm: float=3.0) -> Tuple[List[NoduleInstance], Dict]:
    labels_by_idx = {int(r['cluster_idx']): r for r in patient_labels}
    instances: List[NoduleInstance] = []
    exclusions: Dict[str, int] = {'no_label': 0, 'no_mask': 0, 'too_small': 0}
    instance_id = 1
    for cidx, cluster in enumerate(annotations_clusters):
        if cidx not in labels_by_idx:
            exclusions['no_label'] += 1
            continue
        row = labels_by_idx[cidx]
        malignancy_label = int(row['malignancy_label'])
        diameter_csv = float(row['diameter_mm'])
        mask = _build_consensus_mask(cluster, volume_shape, clevel)
        if mask is None:
            mask = _build_union_mask(cluster, volume_shape)
        if mask is None:
            exclusions['no_mask'] += 1
            continue
        vol_mm3, centroid = _compute_geometry(mask, spacing)
        diameter = diameter_csv if diameter_csv >= min_diameter_mm else 2.0 * (3.0 * vol_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0) if vol_mm3 > 0 else 0.0
        if diameter < min_diameter_mm:
            exclusions['too_small'] += 1
            continue
        inst = NoduleInstance(instance_id=instance_id, malignancy_label=malignancy_label, mask_full=mask, centroid_voxel=centroid, volume_mm3=vol_mm3, diameter_mm=diameter, label_info={'cluster_idx': cidx, 'num_annotations': len(cluster), 'scores': str(row.get('scores', '')), 'label_source': str(row.get('label_source', '')), 'consensus_method': str(row.get('consensus_method', ''))})
        instances.append(inst)
        instance_id += 1
    return (instances, exclusions)

def create_instance_mask_volume(instances: List[NoduleInstance], volume_shape: Tuple[int, int, int]) -> np.ndarray:
    inst_vol = np.zeros(volume_shape, dtype=np.uint16)
    mal_ref = np.zeros(volume_shape, dtype=np.uint8)
    for inst in instances:
        pixels = inst.mask_full > 0
        better = pixels & (inst.malignancy_label > mal_ref)
        inst_vol[better] = inst.instance_id
        mal_ref[better] = inst.malignancy_label
    return inst_vol.astype(np.uint8)

def create_malignancy_mask_volume(instances: List[NoduleInstance], volume_shape: Tuple[int, int, int]) -> np.ndarray:
    mal_vol = np.zeros(volume_shape, dtype=np.uint8)
    for inst in instances:
        pixels = inst.mask_full > 0
        better = pixels & (inst.malignancy_label > mal_vol)
        mal_vol[better] = inst.malignancy_label
    return mal_vol
