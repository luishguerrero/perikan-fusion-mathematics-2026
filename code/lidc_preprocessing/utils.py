import csv
import json
import logging
import os
import sys
from datetime import datetime
from typing import Optional, Set
_LOG_FIELDNAMES = ['timestamp', 'patient_id', 'nodule_id', 'status', 'message', 'details']

def setup_logger(name: str='lidc_pipeline', log_dir: str='.') -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter('%(asctime)s | %(levelname)-8s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    os.makedirs(log_dir, exist_ok=True)
    fh = logging.FileHandler(os.path.join(log_dir, 'pipeline.log'), mode='a')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger

class ProcessingLog:

    def __init__(self, path: str):
        self.path = path
        if not os.path.exists(path):
            with open(path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=_LOG_FIELDNAMES)
                writer.writeheader()

    def write(self, patient_id: str, nodule_id: str='', status: str='', message: str='', details: str='') -> None:
        with open(self.path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=_LOG_FIELDNAMES)
            writer.writerow({'timestamp': datetime.now().isoformat(timespec='seconds'), 'patient_id': patient_id, 'nodule_id': nodule_id, 'status': status, 'message': message, 'details': details})

def save_checkpoint(processed_patients: Set[str], checkpoint_file: str) -> None:
    data = {'processed_patients': sorted(processed_patients), 'timestamp': datetime.now().isoformat(), 'count': len(processed_patients)}
    tmp = checkpoint_file + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, checkpoint_file)

def load_checkpoint(checkpoint_file: str) -> Set[str]:
    if not os.path.exists(checkpoint_file):
        return set()
    try:
        with open(checkpoint_file, 'r') as f:
            data = json.load(f)
        return set(data.get('processed_patients', []))
    except Exception:
        return set()

def timestamp() -> str:
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')
