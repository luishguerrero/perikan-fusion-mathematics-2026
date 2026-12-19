import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR
from model import ChebyKANLayer, BSplineKANLayer, DETECTION_MIN_VOXELS, _ENC10_CH
N_GEO_FEATS = 4
N_IN_DIM = _ENC10_CH + N_GEO_FEATS
CLS_NAMES = ['Ben', 'Mal']

def compute_geometric_features(seg_logits: torch.Tensor) -> torch.Tensor:
    B = seg_logits.size(0)
    prob = torch.softmax(seg_logits, dim=1)[:, 1]
    D, H, W = prob.shape[1:]
    total_vox = float(D * H * W)
    device, dtype = (seg_logits.device, seg_logits.dtype)
    eps = 1e-08
    gd = torch.linspace(0.0, 1.0, D, device=device, dtype=dtype)[:, None, None].expand(D, H, W)
    gh = torch.linspace(0.0, 1.0, H, device=device, dtype=dtype)[None, :, None].expand(D, H, W)
    gw = torch.linspace(0.0, 1.0, W, device=device, dtype=dtype)[None, None, :].expand(D, H, W)
    vol = prob.reshape(B, -1).sum(dim=1) / total_vox
    geo_feats = torch.zeros(B, N_GEO_FEATS, device=device, dtype=dtype)
    geo_feats[:, 0] = vol
    for b in range(B):
        p = prob[b]
        mass = p.sum()
        if mass < 0.001:
            continue
        mass_s = mass + eps
        cd = (p * gd).sum() / mass_s
        ch = (p * gh).sum() / mass_s
        cw = (p * gw).sum() / mass_s
        pd = gd - cd
        ph = gh - ch
        pw = gw - cw
        m_dd = (p * pd * pd).sum() / mass_s
        m_hh = (p * ph * ph).sum() / mass_s
        m_ww = (p * pw * pw).sum() / mass_s
        m_dh = (p * pd * ph).sum() / mass_s
        m_dw = (p * pd * pw).sum() / mass_s
        m_hw = (p * ph * pw).sum() / mass_s
        cov = torch.stack([torch.stack([m_dd, m_dh, m_dw]), torch.stack([m_dh, m_hh, m_hw]), torch.stack([m_dw, m_hw, m_ww])])
        try:
            evals = torch.linalg.eigvalsh(cov)
            lam_min = evals[0].clamp(min=eps)
            lam_mid = evals[1].clamp(min=eps)
            lam_max = evals[2].clamp(min=eps)
            geo_feats[b, 1] = (lam_min / (lam_mid + eps)).clamp(0.0, 1.0)
            geo_feats[b, 2] = (lam_min / (lam_max + eps)).clamp(0.0, 1.0)
        except Exception:
            pass
        mu_111 = (p * pd * ph * pw).sum()
        eta_111 = mu_111 / mass_s ** 2.0
        simetria = torch.tanh(eta_111)
        geo_feats[b, 3] = simetria
    return geo_feats

class ChannelExcitation(nn.Module):

    def __init__(self, channels: int=768, reduction: int=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.excitation = nn.Sequential(nn.Linear(channels, hidden, bias=False), nn.ReLU(inplace=True), nn.Linear(hidden, channels, bias=False), nn.Sigmoid())
        nn.init.zeros_(self.excitation[-2].weight)

    def forward(self, feat_sem: torch.Tensor) -> torch.Tensor:
        w = self.excitation(feat_sem)
        return feat_sem * w

class MLPHead(nn.Module):

    def __init__(self, in_dim: int, hidden_dim: int=64, mal_classes: int=2):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, mal_classes))
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class ChebyKANHead(nn.Module):

    def __init__(self, in_dim: int, mal_classes: int=2, hidden_dim: int=64, degree: int=3):
        super().__init__()
        self.ln0 = nn.LayerNorm(in_dim)
        self.kan1 = ChebyKANLayer(in_dim, hidden_dim, degree=degree)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.kan2 = ChebyKANLayer(hidden_dim, mal_classes, degree=degree)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.kan2(self.ln1(self.kan1(self.ln0(x))))

class BSplineKANHead(nn.Module):

    def __init__(self, in_dim: int, mal_classes: int=2, hidden_dim: int=64, grid_size: int=5, spline_order: int=3, grid_range: float=1.0):
        super().__init__()
        self.ln0 = nn.LayerNorm(in_dim)
        self.kan1 = BSplineKANLayer(in_dim, hidden_dim, grid_size, spline_order, grid_range)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.kan2 = BSplineKANLayer(hidden_dim, mal_classes, grid_size, spline_order, grid_range)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.kan2(self.ln1(self.kan1(self.ln0(x))))

class SwinUNETR_Stage2(nn.Module):
    _VALID_HEAD = ('mlp', 'chebykan', 'bsplinekan')

    def __init__(self, img_size: tuple=(96, 96, 96), in_channels: int=1, seg_classes: int=2, mal_classes: int=2, feature_size: int=48, cls_head_type: str='mlp', kan_hidden_dim: int=64, kan_degree: int=3, kan_grid_size: int=5, kan_spline_order: int=3, kan_grid_range: float=1.0):
        super().__init__()
        assert cls_head_type in self._VALID_HEAD, f"cls_head_type debe ser uno de {self._VALID_HEAD}. Got: '{cls_head_type}'"
        self.swin_unetr = SwinUNETR(in_channels=in_channels, out_channels=seg_classes, feature_size=feature_size, use_checkpoint=True)
        in_dim = N_IN_DIM
        print(f'   🧠 Stage2 cls head : {cls_head_type.upper()}')
        print(f'   📐 in_dim          : {in_dim}  (enc={_ENC10_CH} + geo={N_GEO_FEATS})')
        print(f'   🎯 Clasificación   : BINARIA (benigno=0 / maligno=1)')
        print(f'   ⛔ Clase 3 (ind.)  : DESCARTADA [Causey et al. 2018]')
        print(f'   📏 Geo features    : volumen | esfericidad | elongacion | simetria')
        if cls_head_type == 'mlp':
            self.cls_head = MLPHead(in_dim, hidden_dim=kan_hidden_dim, mal_classes=mal_classes)
        elif cls_head_type == 'chebykan':
            self.cls_head = ChebyKANHead(in_dim, mal_classes=mal_classes, hidden_dim=kan_hidden_dim, degree=kan_degree)
        elif cls_head_type == 'bsplinekan':
            self.cls_head = BSplineKANHead(in_dim, mal_classes=mal_classes, hidden_dim=kan_hidden_dim, grid_size=kan_grid_size, spline_order=kan_spline_order, grid_range=kan_grid_range)

    def forward(self, images: torch.Tensor):
        captured = {}
        handles = []
        enc10 = getattr(self.swin_unetr, 'encoder10', None)
        if enc10 is not None:

            def _hook(m, i, o):
                captured['enc10'] = o
            handles.append(enc10.register_forward_hook(_hook))
        seg_logits = self.swin_unetr(images)
        for h in handles:
            h.remove()
        if 'enc10' not in captured:
            raise RuntimeError('No se capturó encoder10. Revisa los nombres internos del SwinUNETR.')
        feat_vec = captured['enc10'].mean(dim=[2, 3, 4])
        with torch.no_grad():
            geo_feats = compute_geometric_features(seg_logits)
        x_cls = torch.cat([feat_vec, geo_feats], dim=1)
        cls_logits = self.cls_head(x_cls)
        return (seg_logits, cls_logits, geo_feats)

def freeze_encoder(model: SwinUNETR_Stage2) -> None:
    for param in model.swin_unetr.parameters():
        param.requires_grad = False
    trainable = sum((p.numel() for p in model.parameters() if p.requires_grad))
    total = sum((p.numel() for p in model.parameters()))
    print(f'\n🔒 Encoder congelado')
    print(f'   Total       : {total:,}')
    print(f'   Congelados  : {total - trainable:,}  ({100 * (total - trainable) / total:.1f}%)')
    print(f'   Entrenables : {trainable:,}  ({100 * trainable / total:.1f}%)  ← solo cls_head\n')

def load_stage1_weights(model: SwinUNETR_Stage2, checkpoint_path: str) -> None:
    print(f'\n📦 Cargando pesos Etapa 1 desde: {checkpoint_path}')
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if 'model_state' in ckpt:
        sd = ckpt['model_state']
    elif 'state_dict' in ckpt:
        sd = ckpt['state_dict']
    elif 'model' in ckpt:
        sd = ckpt['model']
    else:
        sd = ckpt
    new_sd = {}
    for k, v in sd.items():
        k = k.replace('module.', '')
        if k.startswith('swin_unetr.'):
            new_sd[k] = v
        elif not k.startswith('cls_head'):
            new_sd[f'swin_unetr.{k}'] = v
    result = model.load_state_dict(new_sd, strict=False)
    loaded = set(new_sd.keys()) - set(result.missing_keys)
    enc_keys = [k for k in loaded if 'swinViT' in k or 'encoder' in k]
    print(f'   ✅ Cargados : {len(loaded)}')
    print(f'   ⚠️  Missing : {len(result.missing_keys)}  (cls_head — esperado)\n')
    if not enc_keys:
        raise RuntimeError(f'❌ El encoder de Etapa 1 no se cargó correctamente.\n   Primeras claves del checkpoint: {list(sd.keys())[:5]}')

class Stage2Loss(nn.Module):

    def __init__(self):
        super().__init__()
        self.cls_loss = nn.CrossEntropyLoss()

    def forward(self, seg_logits: torch.Tensor, cls_logits: torch.Tensor, cls_gt: torch.Tensor, has_nodule: torch.Tensor):
        with torch.no_grad():
            pred_vol = seg_logits.argmax(dim=1).reshape(seg_logits.size(0), -1).sum(dim=1)
            detected = pred_vol > DETECTION_MIN_VOXELS
        pos_mask = has_nodule.bool() & detected
        cls_gt_safe = cls_gt.clamp(min=0)
        if pos_mask.any():
            l_cls = self.cls_loss(cls_logits[pos_mask], cls_gt_safe[pos_mask])
        else:
            l_cls = cls_logits.sum() * 0.0
        return (l_cls, pos_mask)

def build_stage2_model(cfg):
    if getattr(cfg, 'mal_classes', 2) != 2:
        raise ValueError(f'Etapa 2 requiere mal_classes=2 (binario). Got mal_classes={cfg.mal_classes}. Actualiza config_train.py.')
    model = SwinUNETR_Stage2(img_size=cfg.img_size, in_channels=cfg.in_channels, seg_classes=cfg.seg_classes, mal_classes=cfg.mal_classes, feature_size=cfg.feature_size, cls_head_type=getattr(cfg, 'cls_head_type', 'mlp'), kan_hidden_dim=getattr(cfg, 'kan_hidden_dim', 64), kan_degree=getattr(cfg, 'kan_degree', 3), kan_grid_size=getattr(cfg, 'kan_grid_size', 5), kan_spline_order=getattr(cfg, 'kan_spline_order', 3), kan_grid_range=getattr(cfg, 'kan_grid_range', 1.0))
    stage1_ckpt = getattr(cfg, 'stage1_checkpoint', None)
    if not stage1_ckpt:
        raise ValueError('cfg.stage1_checkpoint es requerido para Etapa 2.\nApunta al best_model.pt guardado por train_stage1.py.')
    load_stage1_weights(model, stage1_ckpt)
    freeze_encoder(model)
    return (model, Stage2Loss())
