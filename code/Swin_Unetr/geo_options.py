import numpy as np
import torch
VOX_FACTOR = 95.0 ** 3
N_GEO = 4

def geo3_voxel(geo):
    if isinstance(geo, torch.Tensor):
        g = geo.detach().cpu().double().numpy()
        out = torch.from_numpy(_geo3_voxel_np(g)).to(dtype=geo.dtype)
        return out.to(geo.device)
    g = np.asarray(geo)
    return _geo3_voxel_np(g.astype(np.float64)).astype(g.dtype, copy=False)

def _geo3_voxel_np(g64):
    g = np.array(g64, dtype=np.float64, copy=True)
    old = np.clip(g[:, 3], -1 + 1e-15, 1 - 1e-15)
    g[:, 3] = np.tanh(VOX_FACTOR * np.arctanh(old))
    return g

class GeoStandardizer:

    def __init__(self, clip=10.0):
        self.clip = float(clip)
        self.mean_ = None
        self.scale_ = None

    def fit(self, geo_tr):
        from sklearn.preprocessing import StandardScaler
        g = _to_np64(geo_tr)
        sc = StandardScaler().fit(g)
        self.mean_, self.scale_ = (sc.mean_.copy(), sc.scale_.copy())
        return self

    def transform(self, geo):
        g = (_to_np64(geo) - self.mean_) / self.scale_
        g = np.clip(g, -self.clip, self.clip)
        if isinstance(geo, torch.Tensor):
            return torch.from_numpy(g).to(dtype=geo.dtype, device=geo.device)
        return g

    def n_clipped(self, geo):
        g = (_to_np64(geo) - self.mean_) / self.scale_
        return int((np.abs(g) > self.clip).sum())

    def state(self):
        return dict(geo_mean=self.mean_.copy(), geo_scale=self.scale_.copy(), geo_clip=self.clip)

    @classmethod
    def from_state(cls, st):
        o = cls(st['geo_clip'])
        o.mean_ = np.asarray(st['geo_mean'])
        o.scale_ = np.asarray(st['geo_scale'])
        return o

def _to_np64(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().double().numpy()
    return np.asarray(x, dtype=np.float64)
