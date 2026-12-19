from typing import Dict, List, Optional
import numpy as np
from collections import Counter
import os
GAUSSIAN_PARAMS_PATH = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/gaussian_densities_corrected/gaussian_parameters_CORRECTED.csv'

def calculate_malignancy_label(annotations, diameter_mm: Optional[float]=None) -> Dict:
    scores = []
    for ann in annotations:
        m = ann.malignancy
        if m is not None:
            scores.append(int(m))
    result: Dict = {'malignancy_label': None, 'scores': scores, 'num_annotations': len(annotations), 'num_valid_scores': len(scores), 'has_majority': False, 'vote_counts': {}, 'consensus_method': None, 'tied_classes': None, 'likelihoods': None, 'median_value': None}
    if len(scores) == 0:
        return result
    vote_counts = Counter(scores)
    result['vote_counts'] = dict(vote_counts)
    result['median_value'] = round(float(np.median(scores)), 4)
    sorted_counts = sorted(vote_counts.items(), key=lambda x: x[1], reverse=True)
    best_class, best_count = sorted_counts[0]
    has_unique_winner = len(sorted_counts) == 1 or best_count > sorted_counts[1][1]
    if has_unique_winner:
        result['malignancy_label'] = best_class
        result['has_majority'] = True
        result['consensus_method'] = 'majority'
        return result
    max_votes = best_count
    tied_classes = sorted([cls for cls, count in vote_counts.items() if count == max_votes])
    result['tied_classes'] = tied_classes
    if diameter_mm is None or diameter_mm <= 0:
        import math
        result['malignancy_label'] = int(math.ceil(result['median_value']))
        result['consensus_method'] = 'median_fallback'
        return result
    try:
        try:
            from .consensus_ml import load_consensus_system
        except ImportError:
            from consensus_ml import load_consensus_system
        consensus_system = load_consensus_system(gaussian_params_dir=os.path.dirname(GAUSSIAN_PARAMS_PATH))
        selected_class, likelihoods = consensus_system.resolve_by_ml(diameter_mm, tied_classes)
        result['malignancy_label'] = selected_class
        result['consensus_method'] = 'maximum_likelihood'
        result['likelihoods'] = {int(k): float(v) for k, v in likelihoods.items()}
    except Exception as e:
        import math
        result['malignancy_label'] = int(math.ceil(result['median_value']))
        result['consensus_method'] = 'median_fallback_error'
        print(f'⚠️ ML falló: {e}')
    return result
