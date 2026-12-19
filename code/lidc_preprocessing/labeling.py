from typing import Dict, List, Optional
import numpy as np
from collections import Counter
import math

def calculate_malignancy_label(annotations) -> Dict:
    scores = []
    for ann in annotations:
        m = ann.malignancy
        if m is not None:
            scores.append(int(m))
    result: Dict = {'malignancy_label': None, 'scores': scores, 'num_annotations': len(annotations), 'num_valid_scores': len(scores), 'has_majority': False, 'vote_counts': {}, 'median_value': None}
    if len(scores) == 0:
        return result
    vote_counts = Counter(scores)
    result['vote_counts'] = dict(vote_counts)
    max_votes = max(vote_counts.values())
    classes_with_max_votes = [cls for cls, count in vote_counts.items() if count == max_votes]
    if len(classes_with_max_votes) == 1:
        result['malignancy_label'] = classes_with_max_votes[0]
        result['has_majority'] = True
    else:
        median = float(np.median(scores))
        result['median_value'] = round(median, 4)
        result['malignancy_label'] = int(math.ceil(median))
    return result
