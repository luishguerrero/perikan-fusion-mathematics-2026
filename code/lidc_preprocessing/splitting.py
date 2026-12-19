from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.model_selection import train_test_split
try:
    from .utils import setup_logger
except ImportError:
    from utils import setup_logger
logger = setup_logger()

def assign_patients_to_splits(patient_nodule_data: Dict[str, List[dict]], seed: int=42, stratify_by: str='malignancy', train_frac: float=0.7, val_frac: float=0.15) -> Dict[str, List[str]]:
    patient_ids = sorted(patient_nodule_data.keys())
    test_frac = round(1.0 - train_frac - val_frac, 10)
    if len(patient_ids) < 10:
        stratify_by = 'none'
        logger.warning("Muy pocos pacientes — stratify_by forzado a 'none'")
    strat_labels: Optional[List] = None
    if stratify_by == 'malignancy':
        strat_labels = []
        for pid in patient_ids:
            nods = patient_nodule_data[pid]
            if nods:
                max_cls = max((n.get('label', 0) for n in nods))
            else:
                max_cls = 0
            strat_labels.append(max_cls)
        from collections import Counter
        counts = Counter(strat_labels)
        logger.info('Distribución de pacientes por clase máxima: %s', dict(sorted(counts.items())))
        if min(counts.values()) < 3:
            logger.warning('Algunas clases tienen < 3 pacientes. Agrupando en negativo (0) / benigno-indet (1-3) / maligno (4-5).')
            strat_labels = [0 if c == 0 else 1 if c <= 3 else 2 for c in strat_labels]
    elif stratify_by == 'nodule_count':
        strat_labels = []
        for pid in patient_ids:
            cnt = len(patient_nodule_data[pid])
            strat_labels.append(min(cnt, 3))
    temp_frac = 1.0 - train_frac
    try:
        train_ids, temp_ids, train_lbl, temp_lbl = train_test_split(patient_ids, strat_labels, test_size=temp_frac, random_state=seed, stratify=strat_labels)
    except (ValueError, TypeError) as e:
        logger.warning('Split estratificado falló (%s) — usando split simple.', e)
        train_ids, temp_ids = train_test_split(patient_ids, test_size=temp_frac, random_state=seed)
        temp_lbl = None
    try:
        val_ids, test_ids = train_test_split(temp_ids, test_size=0.5, random_state=seed, stratify=temp_lbl)
    except (ValueError, TypeError):
        val_ids, test_ids = train_test_split(temp_ids, test_size=0.5, random_state=seed)
    splits = {'train': list(train_ids), 'val': list(val_ids), 'test': list(test_ids)}
    total = len(patient_ids)
    logger.info('Split pacientes → train=%d (%.1f%%)  val=%d (%.1f%%)  test=%d (%.1f%%)', len(splits['train']), 100 * len(splits['train']) / total, len(splits['val']), 100 * len(splits['val']) / total, len(splits['test']), 100 * len(splits['test']) / total)
    for split_name, pids in splits.items():
        nodule_counts = [len(patient_nodule_data.get(p, [])) for p in pids]
        total_nodules = sum(nodule_counts)
        if patient_nodule_data:
            from collections import Counter
            class_counts: Counter = Counter()
            for pid in pids:
                for n in patient_nodule_data.get(pid, []):
                    class_counts[n.get('label', 0)] += 1
            logger.info('  [%s] %d nódulos — clases: %s', split_name, total_nodules, dict(sorted(class_counts.items())))
    return splits

def get_patient_split(patient_id: str, splits: Dict[str, List[str]]) -> str:
    for name, ids in splits.items():
        if patient_id in ids:
            return name
    raise KeyError(f'Paciente {patient_id} no asignado a ningún split.')
