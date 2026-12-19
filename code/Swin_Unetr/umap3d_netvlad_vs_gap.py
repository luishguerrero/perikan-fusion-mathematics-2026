import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
import umap
import plotly.graph_objects as go
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
from run_top5_benchmark import KANHead, WeightedCE
CACHE = os.path.join(_DIR, 'runs', 'bn_cache')
OUT_DIR = os.path.join(_DIR, 'runs', 'umap_netvlad')
os.makedirs(OUT_DIR, exist_ok=True)
FEAT_GAP_PATH = os.path.join(OUT_DIR, 'gap_features.npz')
FEAT_NV_PATH = os.path.join(OUT_DIR, 'netvlad_features.npz')
HP = dict(neurons=3, depth=1, grid_size=1, spline_order=3, dropout_p=0.00023815, lr=0.0049253, wd=1.0218e-05)
TRAIN_CFG = dict(max_epochs=120, patience=25, warmup=10, batch=256, clip=10.0, seed=42)

def load_split(name):
    bn = torch.load(os.path.join(CACHE, f'{name}_bn.pt'), map_location='cpu', weights_only=False).float()
    geo = torch.load(os.path.join(CACHE, f'{name}_geo.pt'), map_location='cpu', weights_only=False).float()
    y = torch.load(os.path.join(CACHE, f'{name}_y.pt'), map_location='cpu', weights_only=False).long()
    pids = np.load(os.path.join(CACHE, f'{name}_pids.npy'), allow_pickle=True)
    return (bn, geo, y, pids)

def compute_gap_features(splits):
    feats, labels = ([], [])
    for name, (bn, geo, y, _) in splits.items():
        f = torch.cat([bn.mean(dim=[2, 3, 4]), geo], dim=1)
        feats.append(f.numpy())
        labels.append(y.numpy())
    return (np.vstack(feats), np.concatenate(labels))

class NetVLADAdapter(nn.Module):
    out_dim = 3072

    def __init__(self, C=768, K=4):
        super().__init__()
        self.K = K
        self.C = C
        self.centers = nn.Parameter(torch.randn(K, C) * 0.01)
        self.assign = nn.Conv3d(C, K, 1)

    def forward(self, bn):
        B, C, D, H, W = bn.shape
        sa = torch.softmax(self.assign(bn.float()), dim=1).view(B, self.K, -1).permute(0, 2, 1)
        bv = bn.float().view(B, C, -1).permute(0, 2, 1)
        vlad = [(sa[:, :, k:k + 1] * (bv - self.centers[k])).sum(1) for k in range(self.K)]
        return F.normalize(torch.cat(vlad, dim=1), p=2, dim=1)

class PoolModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.adapter = NetVLADAdapter(C=768, K=4)
        feat_dim = self.adapter.out_dim + 4
        width = [feat_dim] + [HP['neurons']] * HP['depth'] + [2]
        self.head = KANHead(width=width, grid_size=HP['grid_size'], spline_order=HP['spline_order'], dropout_p=HP['dropout_p'])

    def forward(self, bn, geo):
        return self.head(torch.cat([self.adapter(bn), geo], dim=1))

    @torch.no_grad()
    def extract(self, bn, geo):
        return torch.cat([self.adapter(bn), geo], dim=1).cpu()

def train_netvlad(bn_tr, geo_tr, y_tr, bn_vl, geo_vl, y_vl, device):
    torch.manual_seed(TRAIN_CFG['seed'])
    model = PoolModel().to(device)
    dl_tr = DataLoader(TensorDataset(bn_tr, geo_tr, y_tr), batch_size=TRAIN_CFG['batch'], shuffle=True, num_workers=0)
    dl_vl = DataLoader(TensorDataset(bn_vl, geo_vl, y_vl), batch_size=TRAIN_CFG['batch'], shuffle=False, num_workers=0)
    opt = AdamW(model.parameters(), lr=HP['lr'], weight_decay=HP['wd'])
    warm = LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=TRAIN_CFG['warmup'])
    cos = CosineAnnealingLR(opt, T_max=TRAIN_CFG['max_epochs'] - TRAIN_CFG['warmup'])
    sched = SequentialLR(opt, [warm, cos], milestones=[TRAIN_CFG['warmup']])
    crit = WeightedCE(y_tr)
    best_f1, pat, best_sd = (0.0, 0, None)
    for epoch in range(1, TRAIN_CFG['max_epochs'] + 1):
        model.train()
        for bbn, bgeo, by in dl_tr:
            opt.zero_grad()
            loss = crit(model(bbn.to(device), bgeo.to(device)), by.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CFG['clip'])
            opt.step()
        sched.step()
        model.eval()
        ps, ys = ([], [])
        with torch.no_grad():
            for bbn, bgeo, by in dl_vl:
                ps.append(model(bbn.to(device), bgeo.to(device)).softmax(-1)[:, 1].cpu())
                ys.append(by)
        f1 = f1_score(torch.cat(ys).numpy(), (torch.cat(ps).numpy() >= 0.5).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            pat = 0
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
        if epoch % 20 == 0:
            print(f'    epoch {epoch:3d}  val_F1={f1:.4f}  best={best_f1:.4f}')
        if pat >= TRAIN_CFG['patience']:
            print(f'    Early stop epoch={epoch}  best_F1={best_f1:.4f}')
            break
    if best_sd:
        model.load_state_dict(best_sd)
    print(f'  NetVLAD entrenado  best_val_F1={best_f1:.4f}')
    return model

@torch.no_grad()
def extract_netvlad(model, splits, device, batch=256):
    model.eval()
    feats, labels = ([], [])
    for name, (bn, geo, y, _) in splits.items():
        dl = DataLoader(TensorDataset(bn, geo), batch_size=batch, shuffle=False)
        fs = torch.cat([model.extract(b.to(device), g.to(device)) for b, g in dl])
        feats.append(fs.numpy())
        labels.append(y.numpy())
    return (np.vstack(feats), np.concatenate(labels))

def run_umap3d(X, tag):
    print(f'  [{tag}] StandardScaler + PCA(64) ...')
    n = min(64, X.shape[0] - 1, X.shape[1])
    X_r = PCA(n_components=n, random_state=42).fit_transform(StandardScaler().fit_transform(X))
    print(f'  [{tag}] UMAP 3D (n={X.shape[0]}) ...')
    return umap.UMAP(n_components=3, n_neighbors=30, min_dist=0.1, metric='cosine', random_state=42, verbose=False).fit_transform(X_r)

def make_single_html(emb, labels, title, out_path):
    n_ben = (labels == 0).sum()
    n_mal = (labels == 1).sum()
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=emb[labels == 0, 0], y=emb[labels == 0, 1], z=emb[labels == 0, 2], mode='markers', marker=dict(size=3, color='#4589C8', opacity=0.7, line=dict(width=0)), name=f'Benigno (C1 ∪ C2)  (n={n_ben})'))
    fig.add_trace(go.Scatter3d(x=emb[labels == 1, 0], y=emb[labels == 1, 1], z=emb[labels == 1, 2], mode='markers', marker=dict(size=3, color='#E05C5C', opacity=0.7, line=dict(width=0)), name=f'Maligno (C4 ∪ C5)  (n={n_mal})'))
    fig.update_layout(title=dict(text=title, font=dict(size=16, color='#222'), x=0.05), paper_bgcolor='white', plot_bgcolor='white', font=dict(color='#222'), legend=dict(x=0.01, y=0.97, font=dict(size=12, color='#222'), bgcolor='rgba(255,255,255,0.8)', bordercolor='#ccc', borderwidth=1), scene=dict(xaxis=dict(title='UMAP 1', backgroundcolor='white', gridcolor='#ddd', zeroline=False), yaxis=dict(title='UMAP 2', backgroundcolor='white', gridcolor='#ddd', zeroline=False), zaxis=dict(title='UMAP 3', backgroundcolor='white', gridcolor='#ddd', zeroline=False), bgcolor='white'), height=750, margin=dict(l=0, r=0, t=50, b=0))
    fig.write_html(out_path, include_plotlyjs='cdn')
    print(f'  Guardado: {out_path}')

def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print('\n[1] Cargando cache ...')
    splits = {'train': load_split('train'), 'val': load_split('val'), 'test': load_split('test')}
    if os.path.exists(FEAT_GAP_PATH):
        print('\n[2] GAP features (desde disco) ...')
        d = np.load(FEAT_GAP_PATH)
        X_gap, y_gap = (d['X'], d['y'])
    else:
        print('\n[2] Calculando GAP features ...')
        X_gap, y_gap = compute_gap_features(splits)
        np.savez(FEAT_GAP_PATH, X=X_gap, y=y_gap)
    print(f'  GAP: {X_gap.shape}  Ben={(y_gap == 0).sum()}  Mal={(y_gap == 1).sum()}')
    if os.path.exists(FEAT_NV_PATH):
        print('\n[3] NetVLAD features (desde disco) ...')
        d = np.load(FEAT_NV_PATH)
        X_nv, y_nv = (d['X'], d['y'])
    else:
        print('\n[3] Entrenando NetVLAD-K4 + KAN ...')
        bn_tr, geo_tr, y_tr, _ = splits['train']
        bn_vl, geo_vl, y_vl, _ = splits['val']
        model = train_netvlad(bn_tr, geo_tr, y_tr, bn_vl, geo_vl, y_vl, device)
        print('  Extrayendo features ...')
        X_nv, y_nv = extract_netvlad(model, splits, device)
        np.savez(FEAT_NV_PATH, X=X_nv, y=y_nv)
    print(f'  NetVLAD: {X_nv.shape}  Ben={(y_nv == 0).sum()}  Mal={(y_nv == 1).sum()}')
    print('\n[4] UMAP 3D ...')
    emb_gap = run_umap3d(X_gap, 'GAP')
    emb_nv = run_umap3d(X_nv, 'NetVLAD-K4')
    print('\n[5] Generando HTMLs ...')
    make_single_html(emb_gap, y_gap, title='UMAP 3D — Bottleneck con GAP (772d)', out_path=os.path.join(OUT_DIR, 'umap3d_gap.html'))
    make_single_html(emb_nv, y_nv, title='UMAP 3D — Bottleneck con NetVLAD-K4 (3076d)', out_path=os.path.join(OUT_DIR, 'umap3d_netvlad.html'))
    print('\nDone.')
if __name__ == '__main__':
    main()
