import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import matthews_corrcoef, roc_auc_score, confusion_matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import BSplineKANLayer

def _update_kan_grid(kan_layer, x_in, margin=0.01):
    D, G, K = (kan_layer.input_dim, kan_layer.grid_size, kan_layer.spline_order)
    lo = x_in.min(dim=0).values.detach()
    hi = x_in.max(dim=0).values.detach()
    rng = (hi - lo).clamp(min=0.001)
    lo = lo - margin * rng
    hi = hi + margin * rng
    h = (hi - lo) / G
    idx = torch.arange(-K, G + K + 1, dtype=torch.float32, device=x_in.device)
    new_grid = lo.unsqueeze(1) + idx.unsqueeze(0) * h.unsqueeze(1)
    kan_layer.grid.data.copy_(new_grid)

def update_head_grids(head, X):
    head.eval()
    h = X
    with torch.no_grad():
        for m in head.net:
            if isinstance(m, DropKANLayer):
                _update_kan_grid(m._kan, h)
            h = m(h)

class DropKANLayer(nn.Module):

    def __init__(self, input_dim, output_dim, grid_size=5, spline_order=3, grid_range=1.0, p: float=0.0):
        super().__init__()
        self._kan = BSplineKANLayer(input_dim, output_dim, grid_size, spline_order, grid_range)
        self.p = p
        self._drop = nn.Dropout(p=p) if p > 0.0 else nn.Identity()

    def forward(self, x):
        base_out = F.linear(self._kan.base_activation(x), self._kan.base_weight)
        splines = self._kan._b_spline_basis(x)
        splines_masked = self._drop(splines)
        scaled_w = self._kan.spline_weight * self._kan.spline_scaler.unsqueeze(-1)
        spline_out = torch.einsum('bdn,odn->bo', splines_masked, scaled_w)
        return base_out + spline_out

class DropKANHead(nn.Module):

    def __init__(self, width, grid_size, spline_order, dropout_p):
        super().__init__()
        layers = []
        for i in range(len(width) - 2):
            layers.append(nn.LayerNorm(width[i]))
            layers.append(DropKANLayer(width[i], width[i + 1], grid_size=grid_size, spline_order=spline_order, p=dropout_p))
        layers.append(nn.LayerNorm(width[-2]))
        last = nn.Linear(width[-2], width[-1])
        nn.init.xavier_uniform_(last.weight)
        nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class MLPHead(nn.Module):

    def __init__(self, width, dropout=0.0, activation='gelu', geo_bypass_ln=False, n_geo=4):
        super().__init__()
        self.geo_bypass_ln = bool(geo_bypass_ln)
        self.n_geo = int(n_geo)
        act_fn = nn.GELU() if activation == 'gelu' else nn.ReLU()
        layers = [nn.LayerNorm(width[0] - self.n_geo if self.geo_bypass_ln else width[0])]
        for i in range(len(width) - 1):
            layers.append(nn.Linear(width[i], width[i + 1]))
            if i < len(width) - 2:
                layers.append(act_fn)
                if dropout > 0.0:
                    layers.append(nn.Dropout(p=dropout))
        self.net = nn.Sequential(*layers)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        if not self.geo_bypass_ln:
            return self.net(x)
        lat, geo = (x[:, :-self.n_geo], x[:, -self.n_geo:])
        return self.net[1:](torch.cat([self.net[0](lat), geo], dim=1))

def compute_metrics(p, y, pr):
    p = np.asarray(p, int)
    y = np.asarray(y, int)
    pr = np.asarray(pr, float)
    mcc = float(matthews_corrcoef(y, p)) if len(set(y)) == 2 else float('nan')
    auc = float(roc_auc_score(y, pr)) if len(set(y)) == 2 else float('nan')
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    rm = tp / max(tp + fn, 1)
    pm = tp / max(tp + fp, 1)
    rb = tn / max(tn + fp, 1)
    pb = tn / max(tn + fn, 1)
    f1m = 2 * pm * rm / max(pm + rm, 1e-08)
    f1b = 2 * pb * rb / max(pb + rb, 1e-08)
    return dict(mcc=mcc, f1_macro=(f1m + f1b) / 2, f1_Mal=f1m, f1_Ben=f1b, auc=auc, acc=float((p == y).mean()), sens=rm, spec=rb, tp=tp, fp=fp, fn=fn, tn=tn)

def build_head(ckpt):
    width = ckpt['width']
    params = ckpt.get('params', {})
    is_kan = any(('_kan' in k or 'spline' in k for k in ckpt['model_state']))
    if is_kan:
        grid = ckpt.get('grid_size', params.get('grid_size', 5))
        order = ckpt.get('spline_order', params.get('spline_order', 3))
        drop = ckpt.get('dropout_p', params.get('dropout_p', 0.0))
        head = DropKANHead(width=width, grid_size=grid, spline_order=order, dropout_p=drop)
        kind = f'KAN(width={width}, grid={grid}, order={order}, drop={drop})'
    else:
        act = ckpt.get('activation', params.get('activation', 'gelu'))
        drop = ckpt.get('dropout', params.get('dropout', 0.0))
        head = MLPHead(width=width, dropout=drop, activation=act)
        kind = f'MLP(width={width}, act={act}, drop={drop})'
    return (head, kind)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--features-dir', required=True)
    ap.add_argument('--split', choices=['val', 'test'], default='val')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--clip', type=float, default=0.0, help='Clip ±N tras StandardScaler (0=desactivado)')
    ap.add_argument('--update-grid', action='store_true', help='Adaptar grilla B-spline a samples antes de eval (solo KAN)')
    ap.add_argument('--scaler', default='', help='Ruta scaler.pkl (joblib). Si se indica, usa este scaler en vez de fit en train_x.pt')
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    head, kind = build_head(ckpt)
    head.load_state_dict(ckpt['model_state'])
    head.to(device).eval()
    fdir = Path(args.features_dir)
    from sklearn.preprocessing import StandardScaler
    if args.scaler:
        import joblib
        scaler = joblib.load(args.scaler)
    else:
        X_tr = torch.load(fdir / 'train_x.pt', weights_only=False).float().numpy()
        scaler = StandardScaler().fit(X_tr)
    X_raw = torch.load(fdir / f'{args.split}_x.pt', weights_only=False).float().numpy()
    X_sc = scaler.transform(X_raw)
    if args.clip > 0:
        X_sc = np.clip(X_sc, -args.clip, args.clip)
    X = torch.from_numpy(X_sc).float().to(device)
    y = torch.load(fdir / f'{args.split}_y.pt', weights_only=False).long().cpu().numpy()
    if args.update_grid:
        update_head_grids(head, X)
        kind = kind + ' [grid-updated]'
    with torch.no_grad():
        logits = head(X)
        prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        pred = logits.argmax(dim=1).cpu().numpy()
    m = compute_metrics(pred, y, prob)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    print(f'\n=== Eval [{args.split}] ===')
    print(f'  ckpt   : {args.ckpt}')
    print(f'  arch   : {kind}')
    print(f'  N      : {len(y)}  (Ben={int((y == 0).sum())}, Mal={int((y == 1).sum())})')
    print(f"  MCC    : {m['mcc']:.4f}")
    print(f"  F1mac  : {m['f1_macro']:.4f}    F1_Mal: {m['f1_Mal']:.4f}  F1_Ben: {m['f1_Ben']:.4f}")
    print(f"  AUC    : {m['auc']:.4f}    Acc: {m['acc']:.4f}")
    print(f"  Sens   : {m['sens']:.4f}    Spec: {m['spec']:.4f}")
    print(f'  Confusion [rows=true 0/1, cols=pred 0/1]:')
    print(f'    {cm[0].tolist()}')
    print(f'    {cm[1].tolist()}')
    print(f"  Counts: TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}")
    out = {'ckpt': args.ckpt, 'split': args.split, 'arch': kind, 'metrics': m, 'confusion': cm.tolist(), 'n': int(len(y)), 'n_ben': int((y == 0).sum()), 'n_mal': int((y == 1).sum())}
    print('JSON:', json.dumps(out))
if __name__ == '__main__':
    main()
