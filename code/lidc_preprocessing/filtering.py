from typing import Tuple
import numpy as np
from .labeling import calculate_malignancy_label

def validate_nodule(annotations, consensus_mask: np.ndarray=None) -> Tuple[bool, str, dict]:
    if not annotations or len(annotations) == 0:
        return (False, 'no_annotations', {})
    label_info = calculate_malignancy_label(annotations)
    if label_info['malignancy_label'] is None:
        return (False, 'missing_malignancy', label_info)
    if label_info['num_valid_scores'] < len(annotations):
        return (False, f"missing_malignancy_partial ({label_info['num_valid_scores']}/{len(annotations)})", label_info)
    if consensus_mask is not None and np.sum(consensus_mask) == 0:
        return (False, 'empty_consensus_mask', label_info)
    return (True, 'valid', label_info)
