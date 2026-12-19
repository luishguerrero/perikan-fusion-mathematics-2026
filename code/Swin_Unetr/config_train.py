import os
from dataclasses import dataclass, field
from typing import Tuple

@dataclass
class TrainConfig:
    data_root: str = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/LIDC_processed'
    output_dir: str = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr/runs/exp02_bsplinekan_v2'
    pretrained_weights: str = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr/pretrained/swin_unetr_btcv_segmentation/models/model.pt'
    img_size: Tuple[int, int, int] = (96, 96, 96)
    in_channels: int = 1
    seg_classes: int = 2
    mal_classes: int = 2
    feature_size: int = 48
    cls_head_type: str = 'mlp'
    pooling_type: str = 'gap'
    kan_hidden_dim: int = 32
    kan_degree: int = 3
    kan_grid_size: int = 20
    kan_spline_order: int = 3
    kan_grid_range: float = 1.0
    max_epochs: int = 150
    val_interval: int = 5
    batch_size: int = 6
    num_workers: int = 4
    prefetch_factor: int = 2
    cache_in_ram: bool = False
    learning_rate: float = 0.0003
    weight_decay: float = 1e-05
    warmup_epochs: int = 10
    grad_accum_steps: int = 1
    precision: str = 'bf16'
    lambda_seg: float = 1.0
    lambda_hd: float = 1.0
    lambda_cls: float = 0.5
    seed: int = 42
    hu_min: float = -1000.0
    hu_max: float = 400.0
    save_every_n_epochs: int = 50
    use_compile: bool = False

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)

    @property
    def train_manifest(self) -> str:
        return os.path.join(self.data_root, 'train', 'manifests', 'patch_manifest.csv')

    @property
    def val_manifest(self) -> str:
        return os.path.join(self.data_root, 'val', 'manifests', 'patch_manifest.csv')

    @property
    def train_root(self) -> str:
        return os.path.join(self.data_root, 'train')

    @property
    def val_root(self) -> str:
        return os.path.join(self.data_root, 'val')

    @property
    def best_model_path(self) -> str:
        return os.path.join(self.output_dir, 'best_model.pt')

    @property
    def last_model_path(self) -> str:
        return os.path.join(self.output_dir, 'last_model.pt')

    def effective_batch_size(self, n_gpus: int) -> int:
        return self.batch_size * n_gpus * self.grad_accum_steps

    def summary(self, n_gpus: int) -> str:
        lines = ['=' * 60, 'CONFIGURACIÓN DEL EXPERIMENTO', '=' * 60, f'  GPUs               : {n_gpus}x RTX 5000 Ada (32GB c/u)', f'  img_size           : {self.img_size}', f'  cls_head_type      : {self.cls_head_type.upper()}', f'  mal_classes        : {self.mal_classes}  (BINARIO: ben/mal)', f'  Clase 3 descartada : sí (Causey et al. 2018)', f'  bottleneck → GAP   : (B, 768, 3, 3, 3) → (B, 768)', f'  batch/GPU          : {self.batch_size}', f'  batch efectivo     : {self.effective_batch_size(n_gpus)}', f'  num_workers        : {self.num_workers}  (prefetch={self.prefetch_factor})', f'  cache_in_ram       : {self.cache_in_ram}', f'  grad_accum_steps   : {self.grad_accum_steps}', f'  precisión          : {self.precision}', f'  learning_rate      : {self.learning_rate}', f'  warmup_epochs      : {self.warmup_epochs}', f'  max_epochs         : {self.max_epochs}', f'  λ_seg/λ_hd/λ_cls   : {self.lambda_seg}/{self.lambda_hd}/{self.lambda_cls}', f'  torch.compile      : {self.use_compile}', '=' * 60]
        return '\n'.join(lines)
