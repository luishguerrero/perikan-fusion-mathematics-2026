import configparser
import os
import pathlib
from typing import Dict, List, Optional, Tuple
import numpy as np
import pylidc as pl
from pylidc.Scan import Scan
try:
    from .utils import setup_logger
except ImportError:
    from utils import setup_logger
logger = setup_logger()

def ensure_pylidc_config(lidc_root: str) -> None:
    rc_path = pathlib.Path.home() / '.pylidcrc'
    cfg = configparser.ConfigParser()
    if rc_path.exists():
        cfg.read(str(rc_path))
    if 'dicom' not in cfg:
        cfg['dicom'] = {}
    cfg['dicom']['path'] = lidc_root
    with open(rc_path, 'w') as f:
        cfg.write(f)
    logger.info('pylidc config written to %s  (path=%s)', rc_path, lidc_root)

def get_all_patient_ids() -> List[str]:
    scans: List[Scan] = pl.query(pl.Scan).all()
    pids = sorted({s.patient_id for s in scans})
    logger.info('Found %d unique patients (%d scans).', len(pids), len(scans))
    return pids

def load_patient_scan(patient_id: str) -> Optional[Scan]:
    scans = pl.query(pl.Scan).filter(pl.Scan.patient_id == patient_id).all()
    if not scans:
        logger.warning('No scans found for patient %s', patient_id)
        return None
    if len(scans) > 1:
        logger.debug('Patient %s has %d scans – using first.', patient_id, len(scans))
    return scans[0]

def get_scan_volume(scan: Scan) -> np.ndarray:
    vol = scan.to_volume()
    vol = np.transpose(vol, (2, 0, 1)).astype(np.float32)
    return vol

def get_scan_spacing(scan: Scan) -> Tuple[float, float, float]:
    pixel_spacing = scan.pixel_spacing
    slice_spacing = scan.slice_spacing
    if slice_spacing is None or slice_spacing <= 0:
        slice_spacing = float(scan.slice_thickness)
    return (float(slice_spacing), float(pixel_spacing), float(pixel_spacing))

def get_clustered_nodules(scan: Scan):
    nods = scan.cluster_annotations()
    return nods
