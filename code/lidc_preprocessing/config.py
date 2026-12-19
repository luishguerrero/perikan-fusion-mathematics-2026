import argparse
import os
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np

@dataclass
class PipelineConfig:
    input_root: str = ''
    output_root: str = './LIDC_processed'
    nodule_labels_csv: str = ''
    seed: int = 42
    clevel: float = 0.5
    patch_size: Tuple[int, int, int] = (96, 96, 96)
    save_2d: bool = True
    save_3d: bool = True
    n_workers: int = 4
    stratify_by: str = 'malignancy'
    hu_window: Tuple[int, int] = (-1350, 150)
    resume: bool = False
    checkpoint_file: str = 'checkpoint.json'
    debug: bool = False
    max_patients: int = 0
    validate_only: bool = False
    splits: dict = field(default_factory=dict)

    def fix_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)

    def split_dirs(self) -> List[str]:
        return ['train', 'val', 'test']

    def ensure_output_dirs(self) -> None:
        for split in self.split_dirs():
            for subdir in ['axial_slices', 'nodule_masks_binary', 'nodule_masks_instance', 'nodule_masks_malignancy', 'volumes', 'masks_3d', 'nodule_patches', 'nodule_patch_masks', 'manifests']:
                os.makedirs(os.path.join(self.output_root, split, subdir), exist_ok=True)
        for split in self.split_dirs():
            os.makedirs(os.path.join(self.output_root, 'visualizations', split), exist_ok=True)

def parse_args(argv: Optional[List[str]]=None) -> PipelineConfig:
    p = argparse.ArgumentParser(description='LIDC-IDRI preprocessing pipeline para Swin UNETR.')
    p.add_argument('--input-root', required=True, help='Ruta raíz a los DICOMs de LIDC-IDRI.')
    p.add_argument('--output-root', default='./LIDC_processed', help='Directorio de salida.')
    p.add_argument('--nodule-labels-csv', required=True, help='CSV generado por generate_correct_gaussian_parameters.py (unique_nodules_with_ml_labels.csv).')
    p.add_argument('--seed', type=int, default=42, help='Semilla aleatoria.')
    p.add_argument('--clevel', type=float, default=0.5, help='Nivel de consenso para máscara pylidc (default: 0.5).')
    p.add_argument('--patch-size', type=int, nargs=3, default=[96, 96, 96], metavar=('D', 'H', 'W'), help='Tamaño del patch 3D en vóxeles.')
    p.add_argument('--no-save-2d', action='store_true', help='Saltar extracción 2D.')
    p.add_argument('--no-save-3d', action='store_true', help='Saltar extracción 3D.')
    p.add_argument('--n-workers', type=int, default=4, help='Workers paralelos.')
    p.add_argument('--stratify-by', choices=['malignancy', 'nodule_count', 'none'], default='malignancy', help='Estrategia de estratificación para el split.')
    p.add_argument('--resume', action='store_true', help='Reanudar desde checkpoint.')
    p.add_argument('--debug', action='store_true', help='Modo debug.')
    p.add_argument('--max-patients', type=int, default=0, help='Limitar a N pacientes (0 = todos).')
    p.add_argument('--validate-only', action='store_true', help='Solo validar dataset existente.')
    args = p.parse_args(argv)
    cfg = PipelineConfig(input_root=args.input_root, output_root=args.output_root, nodule_labels_csv=args.nodule_labels_csv, seed=args.seed, clevel=args.clevel, patch_size=tuple(args.patch_size), save_2d=not args.no_save_2d, save_3d=not args.no_save_3d, n_workers=args.n_workers, stratify_by=args.stratify_by, resume=args.resume, debug=args.debug, max_patients=args.max_patients, validate_only=args.validate_only)
    cfg.fix_seed()
    return cfg
