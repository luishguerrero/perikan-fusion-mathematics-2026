import os
from typing import Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from monai.transforms import Compose, EnsureChannelFirstd, LoadImaged, ScaleIntensityRanged, ToTensord

def get_train_transforms(cfg):
    return Compose([LoadImaged(keys=['image', 'mask']), EnsureChannelFirstd(keys=['image', 'mask']), ScaleIntensityRanged(keys=['image'], a_min=cfg.hu_min, a_max=cfg.hu_max, b_min=0.0, b_max=1.0, clip=True), ToTensord(keys=['image', 'mask'])])

def get_val_transforms(cfg):
    return get_train_transforms(cfg)

class LIDCNoduleDataset(Dataset):

    def __init__(self, manifest_path: str, data_root: str, transforms: Compose, cache: bool=False):
        super().__init__()
        self.data_root = data_root
        self.transforms = transforms
        self.cache = cache
        self._img_cache = None
        self._msk_cache = None
        df = pd.read_csv(manifest_path)
        required = {'image_path', 'label_path', 'malignancy_label'}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f'Columnas faltantes en manifest: {missing}')
        valid_rows = []
        missing_files = 0
        for _, row in df.iterrows():
            img = os.path.join(data_root, row['image_path'])
            msk = os.path.join(data_root, row['label_path'])
            if os.path.exists(img) and os.path.exists(msk):
                valid_rows.append(row)
            else:
                missing_files += 1
        if missing_files > 0:
            print(f'⚠️  {missing_files} entradas ignoradas (archivos no encontrados)')
        self.df = pd.DataFrame(valid_rows).reset_index(drop=True)
        if self.cache:
            self._build_ram_cache()

    def _build_ram_cache(self) -> None:
        import time
        n = len(self.df)
        t0 = time.time()
        for i in range(n):
            row = self.df.iloc[i]
            img_path = os.path.join(self.data_root, row['image_path'])
            msk_path = os.path.join(self.data_root, row['label_path'])
            data = self.transforms({'image': img_path, 'mask': msk_path})
            img = data['image'].as_tensor().float().contiguous()
            msk = data['mask'].as_tensor().to(torch.uint8).contiguous()
            if self._img_cache is None:
                self._img_cache = torch.empty((n, *img.shape), dtype=torch.float32)
                self._msk_cache = torch.empty((n, *msk.shape), dtype=torch.uint8)
            self._img_cache[i].copy_(img)
            self._msk_cache[i].copy_(msk)
            if (i + 1) % 500 == 0 or i + 1 == n:
                print(f'   [cache RAM] {i + 1}/{n} muestras precargadas', flush=True)
        gb = (self._img_cache.element_size() * self._img_cache.nelement() + self._msk_cache.element_size() * self._msk_cache.nelement()) / 1000000000.0
        print(f'   [cache RAM] listo: {gb:.1f} GB en {time.time() - t0:.0f}s (compartido entre workers vía COW)', flush=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.data_root, row['image_path'])
        msk_path = os.path.join(self.data_root, row['label_path'])
        raw = int(row['malignancy_label'])
        if raw == 0:
            label = -1
            has_nodule = False
        elif raw in (1, 2):
            label = 0
            has_nodule = True
        elif raw == 3:
            label = -1
            has_nodule = False
        else:
            label = 1
            has_nodule = True
        has_nodule_seg = raw > 0
        if self.cache:
            image = self._img_cache[idx]
            mask = self._msk_cache[idx].long()
        else:
            data = self.transforms({'image': img_path, 'mask': msk_path})
            image = data['image'].float()
            mask = data['mask'].long()
        return {'image': image, 'mask': mask, 'label': torch.tensor(label, dtype=torch.long), 'has_nodule': torch.tensor(has_nodule, dtype=torch.bool), 'has_nodule_seg': torch.tensor(has_nodule_seg, dtype=torch.bool), 'patient_id': str(row['patient_id']), 'nodule_id': str(row['nodule_id'])}

def build_dataloaders(cfg):
    train_loader, val_loader, _ = build_ddp_dataloaders(cfg, rank=0, world_size=1)
    return (train_loader, val_loader)

def build_ddp_dataloaders(cfg, rank: int, world_size: int):
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler
    cache_in_ram = getattr(cfg, 'cache_in_ram', False)
    if cache_in_ram and rank == 0:
        print('⚡ cache_in_ram=True → precargando tensores en RAM (una vez)...')
    train_ds = LIDCNoduleDataset(manifest_path=cfg.train_manifest, data_root=cfg.train_root, transforms=get_train_transforms(cfg), cache=cache_in_ram)
    val_ds = LIDCNoduleDataset(manifest_path=cfg.val_manifest, data_root=cfg.val_root, transforms=get_val_transforms(cfg), cache=cache_in_ram)
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
    extra = {}
    if cfg.num_workers > 0:
        extra['prefetch_factor'] = getattr(cfg, 'prefetch_factor', 2)
        extra['persistent_workers'] = True
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=train_sampler, num_workers=cfg.num_workers, pin_memory=True, drop_last=True, **extra)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=cfg.num_workers, pin_memory=True, **extra)
    if rank == 0:
        counts = train_ds.df['malignancy_label'].value_counts().sort_index()
        n_pos = (train_ds.df['malignancy_label'] > 0).sum()
        n_neg = (train_ds.df['malignancy_label'] == 0).sum()
        n_ind = (train_ds.df['malignancy_label'] == 3).sum()
        print(f'\n✅ Dataset cargado: {len(train_ds)} muestras | {cfg.train_root}')
        print(f'   Positivos (con nódulo): {n_pos}')
        print(f'   Negativos (sin nódulo): {n_neg}')
        print(f'   Indeterminados descartados de clasificación (clase 3): {n_ind}')
        print(f'   Distribución de malignidad (positivos):')
        labels_map = {1: 'Benigno(1)', 2: 'Benigno(2)', 3: 'Indet.(3) [DESCARTADO cls]', 4: 'Maligno(4)', 5: 'Maligno(5)'}
        for cls in range(1, 6):
            cnt = counts.get(cls, 0)
            print(f'     Clase {cls} [{labels_map[cls]}]: {cnt} nódulos')
        ben = train_ds.df['malignancy_label'].isin([1, 2]).sum()
        mal = train_ds.df['malignancy_label'].isin([4, 5]).sum()
        print(f'   Distribución binaria (para cls) → Ben:{ben}  Mal:{mal}  (Descartados:{n_ind})')
        print(f'   Referencia: Causey et al. (2018), NoduleX, Sci. Reports 8:9286')
        print(f'   doi: 10.1038/s41598-018-27569-w')
    return (train_loader, val_loader, train_sampler)
