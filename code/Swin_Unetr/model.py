import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR
DETECTION_MIN_VOXELS = 5
_ENC10_CH = 48 * 16

class ChebyKANLayer(nn.Module):

    def __init__(self, input_dim: int, output_dim: int, degree: int=3):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.degree = degree
        self.cheby_coeffs = nn.Parameter(torch.empty(input_dim, output_dim, degree + 1))
        nn.init.xavier_uniform_(self.cheby_coeffs.view(input_dim, -1))
        self.register_buffer('degree_arange', torch.arange(0, degree + 1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(x)
        x_acos = x.acos()
        x_exp = x_acos.unsqueeze(-1) * self.degree_arange
        cheby_bas = torch.cos(x_exp)
        out = torch.einsum('bid,iod->bo', cheby_bas, self.cheby_coeffs)
        return out

class BSplineKANLayer(nn.Module):

    def __init__(self, input_dim: int, output_dim: int, grid_size: int=15, spline_order: int=3, grid_range: float=1.0):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.grid_size = grid_size
        self.spline_order = spline_order
        h = 2.0 * grid_range / grid_size
        grid = (torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h).unsqueeze(0).expand(input_dim, -1).contiguous()
        self.register_buffer('grid', grid)
        n_bases = grid_size + spline_order
        self.spline_weight = nn.Parameter(torch.empty(output_dim, input_dim, n_bases))
        nn.init.kaiming_uniform_(self.spline_weight.view(output_dim, -1))
        self.base_weight = nn.Parameter(torch.empty(output_dim, input_dim))
        nn.init.kaiming_uniform_(self.base_weight)
        self.spline_scaler = nn.Parameter(torch.empty(output_dim, input_dim))
        nn.init.kaiming_uniform_(self.spline_scaler)
        self.base_activation = nn.SiLU()

    def _b_spline_basis(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(-1)
        grid = self.grid.unsqueeze(0)
        bases = ((x >= grid[:, :, :-1]) & (x < grid[:, :, 1:])).float()
        for k in range(1, self.spline_order + 1):
            left_num = x - grid[:, :, :-(k + 1)]
            left_den = grid[:, :, k:-1] - grid[:, :, :-(k + 1)]
            right_num = grid[:, :, k + 1:] - x
            right_den = grid[:, :, k + 1:] - grid[:, :, 1:-k]
            eps = torch.finfo(left_den.dtype).eps
            left_den = left_den.where(left_den.abs() > eps, torch.ones_like(left_den))
            right_den = right_den.where(right_den.abs() > eps, torch.ones_like(right_den))
            bases = left_num / left_den * bases[:, :, :-1] + right_num / right_den * bases[:, :, 1:]
        return bases.contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = nn.functional.linear(self.base_activation(x), self.base_weight)
        splines = self._b_spline_basis(x)
        scaled_spline = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline_out = torch.einsum('bdn,odn->bo', splines, scaled_spline)
        return base_out + spline_out

class MLPHead(nn.Module):

    def __init__(self, gap_dim: int=768, hidden_dim: int=32, mal_classes: int=5, pooling_type: str='gap'):
        super().__init__()
        self.pooling_type = pooling_type
        if pooling_type == 'gap':
            self.pool = nn.AdaptiveAvgPool3d(1)
            in_features = gap_dim
        else:
            self.pool = nn.Flatten()
            in_features = gap_dim * 27
        self.net = nn.Sequential(nn.Flatten(), nn.LayerNorm(in_features), nn.Linear(in_features, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, mal_classes))
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pooling_type == 'gap':
            return self.net(self.pool(x))
        else:
            return self.net(self.pool(x))

class ChebyKANHead(nn.Module):

    def __init__(self, gap_dim: int=768, mal_classes: int=5, hidden_dim: int=32, degree: int=3, pooling_type: str='gap'):
        super().__init__()
        self.pooling_type = pooling_type
        if pooling_type == 'gap':
            self.pool = nn.AdaptiveAvgPool3d(1)
            in_features = gap_dim
        else:
            self.pool = nn.Flatten()
            in_features = gap_dim * 27
        self.flatten = nn.Flatten()
        self.ln0 = nn.LayerNorm(in_features)
        self.kan1 = ChebyKANLayer(in_features, hidden_dim, degree=degree)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.kan2 = ChebyKANLayer(hidden_dim, mal_classes, degree=degree)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pooling_type == 'gap':
            x = self.flatten(self.pool(x))
        else:
            x = self.pool(x)
        x = self.kan1(self.ln0(x))
        x = self.kan2(self.ln1(x))
        return x

class BSplineKANHead(nn.Module):

    def __init__(self, gap_dim: int=768, mal_classes: int=5, hidden_dim: int=32, grid_size: int=15, spline_order: int=3, grid_range: float=1.0, pooling_type: str='gap'):
        super().__init__()
        self.pooling_type = pooling_type
        if pooling_type == 'gap':
            self.pool = nn.AdaptiveAvgPool3d(1)
            in_features = gap_dim
        else:
            self.pool = nn.Flatten()
            in_features = gap_dim * 27
        self.flatten = nn.Flatten()
        self.ln0 = nn.LayerNorm(in_features)
        self.kan1 = BSplineKANLayer(in_features, hidden_dim, grid_size, spline_order, grid_range)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.kan2 = BSplineKANLayer(hidden_dim, mal_classes, grid_size, spline_order, grid_range)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pooling_type == 'gap':
            x = self.flatten(self.pool(x))
        else:
            x = self.pool(x)
        x = self.kan1(self.ln0(x))
        x = self.kan2(self.ln1(x))
        return x

class SwinUNETR_DualHead(nn.Module):

    def __init__(self, img_size: tuple=(96, 96, 96), in_channels: int=1, seg_classes: int=2, mal_classes: int=5, feature_size: int=48, cls_head_type: str='mlp', pooling_type: str='gap', kan_hidden_dim: int=32, kan_degree: int=3, kan_grid_size: int=15, kan_spline_order: int=3, kan_grid_range: float=1.0):
        super().__init__()
        assert cls_head_type in ('mlp', 'chebykan', 'bsplinekan'), f"cls_head_type debe ser 'mlp', 'chebykan' o 'bsplinekan'. Got: '{cls_head_type}'"
        self.swin_unetr = SwinUNETR(in_channels=in_channels, out_channels=seg_classes, feature_size=feature_size, use_checkpoint=True)
        bottleneck_ch = feature_size * 16
        gap_dim = bottleneck_ch
        print(f'   🧮 Bottleneck : (B, {bottleneck_ch}, 3, 3, 3)')
        print(f'   🧮 Pooling    : {pooling_type.upper()}')
        print(f'   🧠 Cls head   : {cls_head_type.upper()}')
        if cls_head_type == 'mlp':
            self.cls_head = MLPHead(gap_dim=gap_dim, hidden_dim=kan_hidden_dim, mal_classes=mal_classes, pooling_type=pooling_type)
        elif cls_head_type == 'chebykan':
            self.cls_head = ChebyKANHead(gap_dim=gap_dim, mal_classes=mal_classes, hidden_dim=kan_hidden_dim, degree=kan_degree, pooling_type=pooling_type)
        elif cls_head_type == 'bsplinekan':
            self.cls_head = BSplineKANHead(gap_dim=gap_dim, mal_classes=mal_classes, hidden_dim=kan_hidden_dim, grid_size=kan_grid_size, spline_order=kan_spline_order, grid_range=kan_grid_range, pooling_type=pooling_type)

    def forward(self, x: torch.Tensor):
        bottleneck_feat = {}

        def _hook(module, inp, out):
            bottleneck_feat['feat'] = out
        hook_handle = None
        for name in ['encoder10', 'swinViT', 'encoder']:
            sub = getattr(self.swin_unetr, name, None)
            if sub is not None:
                hook_handle = sub.register_forward_hook(_hook)
                break
        if hook_handle is None:
            for n, m in self.swin_unetr.named_modules():
                if 'encoder' in n or 'swin' in n:
                    hook_handle = m.register_forward_hook(_hook)
                    break
        seg_logits = self.swin_unetr(x)
        if hook_handle is not None:
            hook_handle.remove()
        if 'feat' not in bottleneck_feat:
            raise RuntimeError('No se capturó el bottleneck. Revisa los nombres internos de SwinUNETR.')
        cls_logits = self.cls_head(bottleneck_feat['feat'])
        return (seg_logits, cls_logits)

def load_pretrained_weights(model: SwinUNETR_DualHead, checkpoint_path: str) -> SwinUNETR_DualHead:
    print(f'\n📦 Cargando pesos preentrenados desde: {checkpoint_path}')
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    elif 'model' in ckpt:
        state_dict = ckpt['model']
    else:
        state_dict = ckpt
    new_sd = {}
    for k, v in state_dict.items():
        k = k.replace('module.', '')
        if 'out.conv.conv.weight' in k or 'out.conv.conv.bias' in k:
            continue
        new_key = f'swin_unetr.{k}' if not k.startswith('swin_unetr.') else k
        new_sd[new_key] = v
    result = model.load_state_dict(new_sd, strict=False)
    loaded_keys = set(new_sd.keys()) - set(result.missing_keys)
    encoder_keys = [k for k in loaded_keys if 'swinViT' in k or 'encoder' in k]
    print(f'   ✅ Parámetros cargados   : {len(loaded_keys)}')
    print(f'   ⚠️  Missing (nuevas capas): {len(result.missing_keys)}')
    print(f'   ⚠️  Unexpected (no usados): {len(result.unexpected_keys)}')
    if not encoder_keys:
        raise RuntimeError(f'❌ El encoder NO se cargó.\n   Primeras claves del checkpoint: {list(state_dict.keys())[:5]}')
    print(f'   ✅ Encoder cargado correctamente ({len(encoder_keys)} capas)\n')
    return model

def count_parameters(model: nn.Module) -> None:
    total = sum((p.numel() for p in model.parameters()))
    trainable = sum((p.numel() for p in model.parameters() if p.requires_grad))
    print(f'\n📊 Parámetros totales    : {total:,}')
    print(f'   Parámetros entrenables: {trainable:,} ({100 * trainable / total:.1f}%)\n')

class DualHeadLoss(nn.Module):

    def __init__(self, lambda_seg: float=1.0, lambda_hd: float=0.1, lambda_cls: float=0.5):
        super().__init__()
        from monai.losses import DiceCELoss, HausdorffDTLoss
        self.seg_loss = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False)
        self.hd_loss = HausdorffDTLoss(softmax=True, include_background=False, to_onehot_y=True, reduction='mean')
        self.cls_loss = nn.CrossEntropyLoss()
        self.lambda_seg = lambda_seg
        self.lambda_hd = lambda_hd
        self.lambda_cls = lambda_cls

    def forward(self, seg_pred: torch.Tensor, cls_pred: torch.Tensor, seg_gt: torch.Tensor, cls_gt: torch.Tensor, has_nodule: torch.Tensor):
        l_seg = self.seg_loss(seg_pred, seg_gt)
        pos_mask = has_nodule.bool()
        if pos_mask.any():
            seg_pred_pos = seg_pred[pos_mask]
            seg_gt_pos = seg_gt[pos_mask]
            has_fg = seg_gt_pos.reshape(seg_gt_pos.size(0), -1).any(dim=1)
            if has_fg.any():
                l_hd = self.hd_loss(seg_pred_pos[has_fg], seg_gt_pos[has_fg])
            else:
                l_hd = torch.tensor(0.0, device=seg_pred.device)
        else:
            l_hd = torch.tensor(0.0, device=seg_pred.device)
        if pos_mask.any():
            l_cls = self.cls_loss(cls_pred[pos_mask], cls_gt[pos_mask])
        else:
            l_cls = torch.tensor(0.0, device=seg_pred.device, requires_grad=False)
        total = self.lambda_seg * l_seg + self.lambda_hd * l_hd + self.lambda_cls * l_cls
        return (total, l_seg, l_hd, l_cls)

def build_model(cfg):
    model = SwinUNETR_DualHead(img_size=cfg.img_size, in_channels=cfg.in_channels, seg_classes=cfg.seg_classes, mal_classes=cfg.mal_classes, feature_size=cfg.feature_size, cls_head_type=getattr(cfg, 'cls_head_type', 'mlp'), pooling_type=getattr(cfg, 'pooling_type', 'gap'), kan_hidden_dim=getattr(cfg, 'kan_hidden_dim', 32), kan_degree=getattr(cfg, 'kan_degree', 3), kan_grid_size=getattr(cfg, 'kan_grid_size', 15), kan_spline_order=getattr(cfg, 'kan_spline_order', 3), kan_grid_range=getattr(cfg, 'kan_grid_range', 1.0))
    if cfg.pretrained_weights and cfg.pretrained_weights != '':
        model = load_pretrained_weights(model, cfg.pretrained_weights)
    count_parameters(model)
    loss_fn = DualHeadLoss(lambda_seg=cfg.lambda_seg, lambda_hd=getattr(cfg, 'lambda_hd', 0.1), lambda_cls=cfg.lambda_cls)
    return (model, loss_fn)
