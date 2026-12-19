import copy, json, os, subprocess, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA as SKL_PCA
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score, roc_curve
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
from run_top5_benchmark import KANHead, WeightedCE
from eval_trial_features import MLPHead
KAN_294 = dict(label='KAN#294', head='KAN', neurons=3, depth=1, grid_size=1, spline_order=3, dropout_p=0.00023815, lr=0.0049253, wd=1.0218e-05)
MLP_800 = dict(label='MLP#800', head='MLP', neurons=9, depth=1, dropout_p=0.47861, lr=0.004422, wd=0.0035234, activation='relu')
FIXED = dict(max_epochs=120, patience=25, warmup=10, batch=256, clip=10.0, n_splits=5, seed=42)
import argparse as _ap
_cli = _ap.ArgumentParser(add_help=False)
_cli.add_argument('--cache-dir', default=None)
_cli.add_argument('--out-dir', default=None)
_cli.add_argument('--train-manifest', default=None)
_cli.add_argument('--geo3-voxel', action='store_true')
_cli_args, _ = _cli.parse_known_args()
STAGE1_CKPT = os.path.join(_DIR, 'runs', 'stage1_lr_6e-4_hd_0.5_no_last', 'best_model.pt')
BN_CACHE = _cli_args.cache_dir or os.path.join(_DIR, 'runs', 'bn_cache')
OUT_DIR = _cli_args.out_dir or os.path.join(_DIR, 'runs', 'pooling_benchmark')
TRAIN_MANIFEST_OVERRIDE = _cli_args.train_manifest

def _cache_ok():
    needed = ['train_bn.pt', 'train_geo.pt', 'train_y.pt', 'train_pids.npy', 'val_bn.pt', 'val_geo.pt', 'val_y.pt', 'val_pids.npy', 'test_bn.pt', 'test_geo.pt', 'test_y.pt', 'test_pids.npy']
    return all((os.path.isfile(os.path.join(BN_CACHE, f)) for f in needed))

def build_cache():
    if _cache_ok():
        print('  [cache] Bottleneck cache ya existe.')
        return
    print('  [cache] Extrayendo bottleneck raw (≈10 min) ...')
    script = os.path.join(_DIR, '_cache_bottleneck.py')
    _write_cache_script(script)
    cmd = [sys.executable, script, '--stage1-ckpt', STAGE1_CKPT, '--output-dir', BN_CACHE, '--batch-size', '4', '--num-workers', '4']
    if TRAIN_MANIFEST_OVERRIDE:
        cmd += ['--train-manifest', TRAIN_MANIFEST_OVERRIDE]
    ret = subprocess.run(cmd, cwd=_DIR)
    if ret.returncode != 0:
        print('[ERROR] Caché fallida.')
        sys.exit(1)

def _write_cache_script(path):
    code = '"""_cache_bottleneck.py — extrae (bn, geo_hard) crudos del encoder."""\nimport argparse, os, sys, numpy as np, torch, torch.nn as nn\nfrom tqdm import tqdm\nfrom monai.networks.nets import SwinUNETR\nimport torch.multiprocessing; torch.multiprocessing.set_sharing_strategy("file_system")\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nfrom config_train import TrainConfig\nfrom dataset import LIDCNoduleDataset, get_val_transforms\n\ndef compute_geo_hard(seg_logits):\n    B,_,D,H,W = seg_logits.shape\n    tv = float(D*H*W); dev,dt = seg_logits.device, seg_logits.dtype; eps=1e-8\n    mask = (seg_logits.argmax(dim=1)==1).float()\n    gd=torch.linspace(0.,1.,D,device=dev,dtype=dt)[:,None,None].expand(D,H,W)\n    gh=torch.linspace(0.,1.,H,device=dev,dtype=dt)[None,:,None].expand(D,H,W)\n    gw=torch.linspace(0.,1.,W,device=dev,dtype=dt)[None,None,:].expand(D,H,W)\n    geo=torch.zeros(B,4,device=dev,dtype=dt)\n    for b in range(B):\n        m=mask[b]; n=m.sum(); geo[b,0]=n/tv\n        if n<3.: continue\n        ns=n+eps; cd=(m*gd).sum()/ns; ch=(m*gh).sum()/ns; cw_=(m*gw).sum()/ns\n        pd=gd-cd; ph_=gh-ch; pw=gw-cw_\n        cov=torch.stack([torch.stack([(m*pd*pd).sum()/ns,(m*pd*ph_).sum()/ns,(m*pd*pw).sum()/ns]),\n                         torch.stack([(m*pd*ph_).sum()/ns,(m*ph_*ph_).sum()/ns,(m*ph_*pw).sum()/ns]),\n                         torch.stack([(m*pd*pw).sum()/ns,(m*ph_*pw).sum()/ns,(m*pw*pw).sum()/ns])])\n        try:\n            ev=torch.linalg.eigvalsh(cov)\n            geo[b,1]=(ev[0].clamp(eps)/(ev[1].clamp(eps)+eps)).clamp(0.,1.)\n            geo[b,2]=(ev[0].clamp(eps)/(ev[2].clamp(eps)+eps)).clamp(0.,1.)\n        except: pass\n        geo[b,3]=torch.tanh((m*pd*ph_*pw).sum()/(ns**2))\n    return geo\n\nclass Enc(nn.Module):\n    def __init__(self,cfg):\n        super().__init__()\n        try: self.s=SwinUNETR(in_channels=cfg.in_channels,out_channels=cfg.seg_classes,feature_size=cfg.feature_size,use_checkpoint=False)\n        except TypeError: self.s=SwinUNETR(img_size=cfg.img_size,in_channels=cfg.in_channels,out_channels=cfg.seg_classes,feature_size=cfg.feature_size,use_checkpoint=False)\n    @torch.no_grad()\n    def forward(self,x):\n        cap={}\n        h=self.s.encoder10.register_forward_hook(lambda m,i,o:cap.__setitem__("bn",o))\n        lg=self.s(x); h.remove()\n        return cap["bn"].cpu().half(), compute_geo_hard(lg).cpu(), lg\n\ndef collect(model,manifest,root,cfg,device,name):\n    ds=LIDCNoduleDataset(manifest_path=manifest,data_root=root,transforms=get_val_transforms(cfg))\n    dl=torch.utils.data.DataLoader(ds,batch_size=cfg.batch_size,shuffle=False,\n        num_workers=cfg.num_workers,pin_memory=True,persistent_workers=(cfg.num_workers>0))\n    bns,geos,ys,ps=[],[],[],[]\n    print(f"  {name} ({len(ds)} patches)...")\n    for batch in tqdm(dl,desc=name):\n        pos=batch["has_nodule"].bool()\n        if not pos.any(): continue\n        bn,geo,_=model(batch["image"][pos].to(device))\n        bns.append(bn); geos.append(geo)\n        ys.append(batch["label"][pos].clamp(min=0))\n        ps.extend(batch["patient_id"][i] for i in pos.nonzero(as_tuple=True)[0].tolist())\n    print(f"    {name}: {len(ps)} positivos")\n    return torch.cat(bns),torch.cat(geos),torch.cat(ys).long(),np.array(ps,dtype=str)\n\ndef main():\n    ap=argparse.ArgumentParser()\n    ap.add_argument("--stage1-ckpt",required=True)\n    ap.add_argument("--output-dir",required=True)\n    ap.add_argument("--train-manifest",default=None)\n    ap.add_argument("--batch-size",type=int,default=4)\n    ap.add_argument("--num-workers",type=int,default=4)\n    args=ap.parse_args()\n    dev=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")\n    os.makedirs(args.output_dir,exist_ok=True)\n    cfg=TrainConfig(); cfg.batch_size=args.batch_size; cfg.num_workers=args.num_workers; cfg.mal_classes=2\n    train_manifest_path = args.train_manifest if args.train_manifest else cfg.train_manifest\n    model=Enc(cfg).to(dev)\n    ck=torch.load(args.stage1_ckpt,map_location="cpu",weights_only=False)\n    sd=ck.get("model_state",ck.get("model_state_dict",ck))\n    sd={k.replace("module.",""):v for k,v in sd.items()}\n    nsd={}\n    for k,v in sd.items(): nsd["s."+k[len("swin_unetr."):] if k.startswith("swin_unetr.") else (k if k.startswith("s.") else f"s.{k}")]=v\n    miss=model.load_state_dict(nsd,strict=False).missing_keys\n    print(f"  Pesos cargados  missing={len(miss)}")\n    for p in model.parameters(): p.requires_grad=False\n    model.eval()\n    splits=[("train",train_manifest_path,cfg.train_root),\n            ("val",cfg.val_manifest,cfg.val_root),\n            ("test",os.path.join(cfg.data_root,"test","manifests","patch_manifest.csv"),\n             os.path.join(cfg.data_root,"test"))]\n    for name,manifest,root in splits:\n        bn,geo,y,pids=collect(model,manifest,root,cfg,dev,name)\n        d=args.output_dir\n        torch.save(bn,  os.path.join(d,f"{name}_bn.pt"))\n        torch.save(geo, os.path.join(d,f"{name}_geo.pt"))\n        torch.save(y,   os.path.join(d,f"{name}_y.pt"))\n        np.save(os.path.join(d,f"{name}_pids.npy"),pids)\n        print(f"    saved {name}: bn={bn.shape} geo={geo.shape} Ben={(y==0).sum()} Mal={(y==1).sum()}")\n    print("Cache completo.")\n\nif __name__=="__main__": main()\n'
    with open(path, 'w') as f:
        f.write(code)

class GAPAdapter(nn.Module):
    out_dim = 768

    def forward(self, bn, **_):
        return bn.float().mean(dim=[2, 3, 4])

class FlattenAdapter(nn.Module):
    out_dim = 768 * 3 * 3 * 3

    def forward(self, bn, **_):
        return bn.float().flatten(start_dim=1)

class GeMAdapter(nn.Module):
    out_dim = 768

    def __init__(self, p=3):
        super().__init__()
        self.p = p

    def forward(self, bn, **_):
        return bn.float().clamp(min=1e-06).pow(self.p).mean([2, 3, 4]).pow(1 / self.p)

class SoftPoolAdapter(nn.Module):
    out_dim = 768

    def forward(self, bn, **_):
        B, C, D, H, W = bn.shape
        flat = bn.float().view(B, C, -1)
        w = torch.softmax(flat, dim=2)
        return (w * flat).sum(dim=2)

class Moments3Adapter(nn.Module):
    out_dim = 2304

    def forward(self, bn, **_):
        flat = bn.float().view(bn.shape[0], bn.shape[1], -1)
        mu = flat.mean(2)
        c = flat - mu.unsqueeze(2)
        var = (c ** 2).mean(2)
        std = var.sqrt().clamp(1e-08)
        skew = (c ** 3).mean(2) / std ** 3
        return torch.cat([mu, var, skew], dim=1)

class DWT_LLLAdapter(nn.Module):
    out_dim = 768

    def forward(self, bn, **_):

        def haar(x, d):
            n = x.shape[d]
            if n % 2:
                pad = list(x.shape)
                pad[d] = 1
                x = torch.cat([x, torch.zeros(pad, device=x.device, dtype=x.dtype)], dim=d)
            ie = torch.arange(0, x.shape[d], 2, device=x.device)
            io = ie + 1
            return (x.index_select(d, ie) + x.index_select(d, io)) / 2 ** 0.5
        out = bn.float()
        for d in [2, 3, 4]:
            out = haar(out, d)
        return out.mean([2, 3, 4])

class FCMAdapter(nn.Module):
    out_dim = 1536

    def __init__(self, K=2, m=2.0):
        super().__init__()
        self.K = K
        self.m = m
        self.centers = None
        self.out_dim = K * 768

    def fit(self, bn):
        gap = bn.float().mean(dim=[2, 3, 4]).numpy()
        km = KMeans(n_clusters=self.K, random_state=42, n_init=5, max_iter=100)
        km.fit(gap)
        self.centers = torch.from_numpy(km.cluster_centers_.astype(np.float32))

    def forward(self, bn, **_):
        B, C, D, H, W = bn.shape
        N = D * H * W
        bn_v = bn.float().view(B, C, N).permute(0, 2, 1)
        centers = self.centers.to(bn.device)
        dist2 = ((bn_v.unsqueeze(2) - centers.unsqueeze(0).unsqueeze(0)) ** 2).sum(-1).clamp(1e-08)
        exp = 2.0 / (self.m - 1.0)
        ratio = dist2.unsqueeze(-1) / dist2.unsqueeze(-2).clamp(1e-08)
        U = 1.0 / ratio.pow(exp).sum(-1)
        U = U / U.sum(-1, keepdim=True).clamp(1e-08)
        pooled = torch.bmm(U.permute(0, 2, 1), bn_v)
        return pooled.view(B, self.K * C)

class MHAAdapter(nn.Module):
    out_dim = 3072

    def __init__(self, C=768, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(C, heads, batch_first=True, dropout=0.0)
        self.norm = nn.LayerNorm(C)

    def forward(self, bn, **_):
        B, C, D, H, W = bn.shape
        tokens = bn.float().view(B, C, -1).permute(0, 2, 1)
        out, _ = self.attn(tokens, tokens, tokens)
        out = self.norm(out)
        mean_ = out.mean(1)
        max_ = out.max(1)[0]
        first = out[:, 0, :]
        last = out[:, -1, :]
        return torch.cat([mean_, max_, first, last], dim=1)

class ScSEAdapter(nn.Module):
    out_dim = 768

    def __init__(self, C=768, r=16):
        super().__init__()
        self.cSE = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(C, max(C // r, 4)), nn.ReLU(True), nn.Linear(max(C // r, 4), C), nn.Sigmoid())
        self.sSE = nn.Sequential(nn.Conv3d(C, 1, 1), nn.Sigmoid())

    def forward(self, bn, **_):
        x = bn.float()
        cse = self.cSE(x).view(x.shape[0], x.shape[1], 1, 1, 1)
        sse = self.sSE(x)
        return (x * cse + x * sse).mean(dim=[2, 3, 4])

class SepConv3DAdapter(nn.Module):
    out_dim = 2048

    def __init__(self, C=768, out_C=1024):
        super().__init__()
        self.dw = nn.Conv3d(C, C, 3, padding=1, groups=C, bias=False)
        self.pw = nn.Conv3d(C, out_C, 1, bias=False)
        self.bn_layer = nn.BatchNorm3d(out_C)
        self.act = nn.GELU()

    def forward(self, bn, **_):
        x = self.act(self.bn_layer(self.pw(self.dw(bn.float()))))
        return torch.cat([x.mean([2, 3, 4]), x.amax([2, 3, 4])], dim=1)

class FisherVecAdapter(nn.Module):
    out_dim = 3840

    def __init__(self, K=5, D_pca=384):
        super().__init__()
        self.K = K
        self.D_pca = D_pca
        self.pca = None
        self.gmm = None

    def fit(self, bn):
        gap = bn.float().mean(dim=[2, 3, 4]).numpy()
        n_comp = min(self.D_pca, gap.shape[0] - 1, gap.shape[1])
        self.pca = SKL_PCA(n_components=n_comp, random_state=42)
        X_r = self.pca.fit_transform(gap)
        self.D_pca_actual = n_comp
        self.out_dim = 2 * self.K * n_comp
        self.gmm = GaussianMixture(n_components=self.K, covariance_type='diag', max_iter=200, random_state=42)
        self.gmm.fit(X_r)

    def forward(self, bn, **_):
        gap = bn.float().mean(dim=[2, 3, 4]).cpu().numpy()
        X_r = self.pca.transform(gap).astype(np.float32)
        K = self.K
        D = getattr(self, 'D_pca_actual', self.D_pca)
        means = self.gmm.means_.astype(np.float32)
        covs = self.gmm.covariances_.astype(np.float32)
        weights = self.gmm.weights_.astype(np.float32)
        resp = self.gmm.predict_proba(X_r).astype(np.float32)
        B = X_r.shape[0]
        D = getattr(self, 'D_pca_actual', D)
        fv1 = np.zeros((B, K * D), dtype=np.float32)
        fv2 = np.zeros((B, K * D), dtype=np.float32)
        for k in range(K):
            wk = weights[k]
            r_k = resp[:, k:k + 1]
            diff = (X_r - means[k]) / (np.sqrt(covs[k]) + 1e-08)
            fv1[:, k * D:(k + 1) * D] = r_k * diff / (np.sqrt(wk) + 1e-08)
            fv2[:, k * D:(k + 1) * D] = r_k * (diff ** 2 - 1) / (np.sqrt(2 * wk) + 1e-08)
        out = np.concatenate([fv1, fv2], axis=1)
        return torch.from_numpy(out).to(bn.device)

class BilinearCBPAdapter(nn.Module):
    out_dim = 2048

    def __init__(self, C=768, out_D=2048):
        super().__init__()
        torch.manual_seed(0)
        R1 = torch.randn(C, out_D) / C ** 0.5
        R2 = torch.randn(C, out_D) / C ** 0.5
        self.register_buffer('R1', R1)
        self.register_buffer('R2', R2)
        self.out_D = out_D

    def forward(self, bn, **_):
        x = bn.float().mean(dim=[2, 3, 4])
        p1 = x @ self.R1
        p2 = x @ self.R2
        cbp = torch.fft.irfft(torch.fft.rfft(p1) * torch.fft.rfft(p2), n=self.out_D)
        return cbp
ADAPTERS = {'GAP': {'inst': GAPAdapter(), 'table': 1, 'needs_fit': False}, 'Flatten': {'inst': FlattenAdapter(), 'table': 1, 'needs_fit': False}, 'GeM-p3': {'inst': GeMAdapter(p=3), 'table': 1, 'needs_fit': False}, 'SoftPool': {'inst': SoftPoolAdapter(), 'table': 1, 'needs_fit': False}, 'Moments-3': {'inst': Moments3Adapter(), 'table': 1, 'needs_fit': False}, 'DWT-LLL': {'inst': DWT_LLLAdapter(), 'table': 1, 'needs_fit': False}, 'FCM-K2': {'inst': FCMAdapter(K=2), 'table': 1, 'needs_fit': True}, 'MHA-4h': {'cls': MHAAdapter, 'table': 2, 'needs_fit': False}, 'scSE': {'cls': ScSEAdapter, 'table': 2, 'needs_fit': False}, 'SepConv3D': {'cls': SepConv3DAdapter, 'table': 2, 'needs_fit': False}, 'FisherVec': {'cls': FisherVecAdapter, 'table': 2, 'needs_fit': True}, 'BilinearCBP': {'cls': BilinearCBPAdapter, 'table': 2, 'needs_fit': False}}

class PoolingModel(nn.Module):

    def __init__(self, adapter, classifier):
        super().__init__()
        self.adapter = adapter
        self.classifier = classifier

    def forward(self, bn, geo):
        pool = self.adapter(bn)
        if isinstance(pool, np.ndarray):
            pool = torch.from_numpy(pool).to(bn.device)
        feat = torch.cat([pool, geo], dim=1)
        return self.classifier(feat)

def make_classifier(head_cfg, feat_dim, device, seed=42):
    torch.manual_seed(seed)
    if head_cfg['head'] == 'KAN':
        return KANHead(width=[feat_dim, head_cfg['neurons'], 2], grid_size=head_cfg['grid_size'], spline_order=head_cfg['spline_order'], dropout_p=head_cfg['dropout_p'], geo_bypass_ln=head_cfg.get('geo_bypass_ln', False), n_geo=head_cfg.get('n_geo', 4)).to(device)
    else:
        return MLPHead(width=[feat_dim, head_cfg['neurons'], 2], dropout=head_cfg['dropout_p'], activation=head_cfg['activation'], geo_bypass_ln=head_cfg.get('geo_bypass_ln', False), n_geo=head_cfg.get('n_geo', 4)).to(device)

def find_opt_thr(y, p):
    _, _, thrs = roc_curve(y, p)
    bm, bt = (-2.0, 0.5)
    for t in thrs:
        pd_ = (p >= t).astype(int)
        if len(set(pd_)) < 2:
            continue
        try:
            m = matthews_corrcoef(y, pd_)
        except:
            continue
        if m > bm:
            bm, bt = (m, float(t))
    return bt

def eval_metrics(y, p, thr=0.5):
    pd_ = (p >= thr).astype(int)
    cm = confusion_matrix(y, pd_, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    mcc = float(matthews_corrcoef(y, pd_)) if len(set(pd_)) > 1 else 0.0
    return dict(f1=float(f1_score(y, pd_, average='macro')), mcc=mcc, auc=float(roc_auc_score(y, p)) if len(set(y)) > 1 else 0.0, sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), acc=float((pd_ == y).mean()))

def train_fold_analytical(classifier, X_tr, y_tr, X_vl, y_vl, head_cfg, device, fi, label):
    loss_fn = WeightedCE(y_tr).to(device)
    opt = AdamW(classifier.parameters(), lr=head_cfg['lr'], weight_decay=head_cfg['wd'])
    warm = LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=max(FIXED['warmup'], 1))
    cos = CosineAnnealingLR(opt, T_max=max(FIXED['max_epochs'] - FIXED['warmup'], 1), eta_min=1e-07)
    sch = SequentialLR(opt, [warm, cos], milestones=[max(FIXED['warmup'], 1)])
    tr_dl = DataLoader(TensorDataset(X_tr, y_tr), batch_size=FIXED['batch'], shuffle=True, drop_last=True)
    vl_dl = DataLoader(TensorDataset(X_vl, y_vl), batch_size=FIXED['batch'], shuffle=False)
    best_mcc, best_state, patience_cnt = (-1.0, None, 0)
    for ep in range(1, FIXED['max_epochs'] + 1):
        classifier.train()
        for xb, yb in tr_dl:
            opt.zero_grad()
            loss_fn(classifier(xb.to(device)), yb.to(device)).backward()
            nn.utils.clip_grad_norm_(classifier.parameters(), 1.0)
            opt.step()
        sch.step()
        classifier.eval()
        probs, ys_ = ([], [])
        with torch.no_grad():
            for xb, yb in vl_dl:
                p_ = torch.softmax(classifier(xb.to(device)), 1)[:, 1].cpu().numpy()
                probs.extend(p_)
                ys_.extend(yb.numpy())
        pr_ = np.array(probs)
        yl_ = np.array(ys_)
        pd_ = (pr_ >= 0.5).astype(int)
        mcc = float(matthews_corrcoef(yl_, pd_)) if len(set(pd_)) > 1 else 0.0
        if mcc > best_mcc:
            best_mcc = mcc
            patience_cnt = 0
            best_state = {k: v.detach().cpu().clone() for k, v in classifier.state_dict().items()}
        else:
            patience_cnt += 1
            if patience_cnt >= FIXED['patience']:
                break
    classifier.load_state_dict(best_state)
    return classifier

def train_fold_learnable(model, bn_tr, geo_tr, y_tr, bn_vl, geo_vl, y_vl, head_cfg, device):
    y_tr_t = y_tr if isinstance(y_tr, torch.Tensor) else torch.from_numpy(y_tr).long()
    y_vl_t = y_vl if isinstance(y_vl, torch.Tensor) else torch.from_numpy(y_vl).long()
    loss_fn = WeightedCE(y_tr_t).to(device)
    opt = AdamW(model.parameters(), lr=head_cfg['lr'], weight_decay=head_cfg['wd'])
    warm = LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=max(FIXED['warmup'], 1))
    cos = CosineAnnealingLR(opt, T_max=max(FIXED['max_epochs'] - FIXED['warmup'], 1), eta_min=1e-07)
    sch = SequentialLR(opt, [warm, cos], milestones=[max(FIXED['warmup'], 1)])
    N = bn_tr.shape[0]
    tr_dl = DataLoader(TensorDataset(torch.arange(N), y_tr_t), batch_size=min(FIXED['batch'], N), shuffle=True, drop_last=True)
    best_mcc, best_state, patience_cnt = (-1.0, None, 0)
    for ep in range(1, FIXED['max_epochs'] + 1):
        model.train()
        for idx, yb in tr_dl:
            idx = idx.to(bn_tr.device)
            opt.zero_grad()
            bn_b = bn_tr[idx].float().to(device)
            geo_b = geo_tr[idx].float().to(device)
            loss_fn(model(bn_b, geo_b), yb.to(device)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()
        model.eval()
        probs, ys_ = ([], [])
        with torch.no_grad():
            for i in range(0, len(y_vl_t), 64):
                bn_b = bn_vl[i:i + 64].float().to(device)
                geo_b = geo_vl[i:i + 64].float().to(device)
                p_ = torch.softmax(model(bn_b, geo_b), 1)[:, 1].cpu().numpy()
                probs.extend(p_)
                ys_.extend(y_vl_t[i:i + 64].numpy())
        pr_ = np.array(probs)
        yl_ = np.array(ys_)
        pd_ = (pr_ >= 0.5).astype(int)
        mcc = float(matthews_corrcoef(yl_, pd_)) if len(set(pd_)) > 1 else 0.0
        if mcc > best_mcc:
            best_mcc = mcc
            patience_cnt = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_cnt += 1
            if patience_cnt >= FIXED['patience']:
                break
    model.load_state_dict(best_state)
    return model

def run_method(method_name, adapter_cfg, head_cfg, bn_all, geo_all, y_all, groups, bn_te, geo_te, y_te, device, trial=None, keep_models=False):
    label = f"{method_name}/{head_cfg['label']}"
    n_splits = FIXED['n_splits']
    is_table2 = 'cls' in adapter_cfg
    needs_fit = adapter_cfg.get('needs_fit', False)
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y_all), dtype=np.float32)
    fold_thrs = []
    test_probs = []
    fold_mcc_run = []
    fold_artifacts = []
    for fi, (tr_idx, vl_idx) in enumerate(skf.split(bn_all, y_all, groups=groups)):
        if is_table2:
            adapter = adapter_cfg['cls']()
        else:
            adapter = copy.deepcopy(adapter_cfg['inst'])
        if needs_fit:
            adapter.fit(bn_all[tr_idx])
        feat_dim = getattr(adapter, 'out_dim', adapter.__class__.out_dim) + 4
        if not is_table2:
            with torch.no_grad():
                X_tr_raw = torch.cat([adapter(bn_all[tr_idx]), geo_all[tr_idx]], dim=1).numpy()
                X_vl_raw = torch.cat([adapter(bn_all[vl_idx]), geo_all[vl_idx]], dim=1).numpy()
                X_te_raw = torch.cat([adapter(bn_te), geo_te], dim=1).numpy()
            sc = StandardScaler()
            X_tr = torch.from_numpy(np.clip(sc.fit_transform(X_tr_raw), -FIXED['clip'], FIXED['clip'])).float()
            X_vl = torch.from_numpy(np.clip(sc.transform(X_vl_raw), -FIXED['clip'], FIXED['clip'])).float()
            X_te = torch.from_numpy(np.clip(sc.transform(X_te_raw), -FIXED['clip'], FIXED['clip'])).float()
            y_tr_t = torch.from_numpy(y_all[tr_idx]).long()
            y_vl_t = torch.from_numpy(y_all[vl_idx]).long()
            clf = make_classifier(head_cfg, feat_dim, device, seed=FIXED['seed'] + fi)
            clf = train_fold_analytical(clf, X_tr, y_tr_t, X_vl, y_vl_t, head_cfg, device, fi, label)
            clf.eval()
            with torch.no_grad():
                oof_p = torch.softmax(clf(X_vl.to(device)), 1)[:, 1].cpu().numpy()
                te_p = torch.softmax(clf(X_te.to(device)), 1)[:, 1].cpu().numpy()
        else:
            geo_sc = None
            if head_cfg.get('geo_bypass_ln', False):
                from geo_options import GeoStandardizer
                geo_sc = GeoStandardizer(FIXED['clip']).fit(geo_all[tr_idx])
                geo_all_f, geo_te_f = (geo_sc.transform(geo_all.float()), geo_sc.transform(geo_te.float()))
            else:
                geo_all_f, geo_te_f = (geo_all, geo_te)
            clf = make_classifier(head_cfg, feat_dim, device, seed=FIXED['seed'] + fi)
            model = PoolingModel(adapter.to(device), clf).to(device)
            model = train_fold_learnable(model, bn_all[tr_idx].to(device), geo_all_f[tr_idx].float().to(device), y_all[tr_idx], bn_all[vl_idx].to(device), geo_all_f[vl_idx].float().to(device), y_all[vl_idx], head_cfg, device)
            model.eval()
            oof_p = []
            with torch.no_grad():
                for i in range(0, len(vl_idx), 64):
                    idx_b = vl_idx[i:i + 64]
                    p_ = torch.softmax(model(bn_all[idx_b].float().to(device), geo_all_f[idx_b].float().to(device)), 1)[:, 1].cpu().numpy()
                    oof_p.extend(p_)
            oof_p = np.array(oof_p)
            te_p = []
            with torch.no_grad():
                for i in range(0, len(y_te), 64):
                    p_ = torch.softmax(model(bn_te[i:i + 64].float().to(device), geo_te_f[i:i + 64].float().to(device)), 1)[:, 1].cpu().numpy()
                    te_p.extend(p_)
            te_p = np.array(te_p)
        oof_probs[vl_idx] = oof_p
        thr = find_opt_thr(y_all[vl_idx], oof_p)
        fold_thrs.append(thr)
        test_probs.append(te_p)
        vm = eval_metrics(y_all[vl_idx], oof_p)
        print(f"    {label} fold{fi + 1}/{n_splits}  val_F1={vm['f1']:.3f}  val_MCC={vm['mcc']:.3f}  thr={thr:.3f}", flush=True)
        if keep_models:
            if is_table2:
                art = {'kind': 'learnable', 'state': {k: v.detach().cpu() for k, v in model.state_dict().items()}}
                if geo_sc is not None:
                    art.update(geo_sc.state())
                fold_artifacts.append(art)
            else:
                fold_artifacts.append({'kind': 'analytic', 'state': {k: v.detach().cpu() for k, v in clf.state_dict().items()}, 'scaler_mean': sc.mean_.copy(), 'scaler_scale': sc.scale_.copy()})
        del adapter, clf
        if is_table2:
            del model
        torch.cuda.empty_cache()
        if trial is not None:
            import optuna
            fold_mcc_run.append(vm['mcc'])
            trial.report(float(np.mean(fold_mcc_run)), fi)
            if trial.should_prune():
                raise optuna.TrialPruned()
    thr_mean = float(np.mean(fold_thrs))
    p_ens = np.mean(np.stack(test_probs), axis=0)
    oof_m = eval_metrics(y_all, oof_probs)
    test_m = eval_metrics(y_te, p_ens)
    test_m_opt = eval_metrics(y_te, p_ens, thr=thr_mean)
    print(f"  → {label}  OOF F1={oof_m['f1']:.3f}  Test F1={test_m['f1']:.3f}  AUC={test_m['auc']:.3f}  MCC={test_m['mcc']:.3f}")
    return {'oof': oof_m, 'test05': test_m, 'test_opt': test_m_opt, 'fold_thrs': fold_thrs, 'oof_probs': oof_probs.tolist(), 'test_probs': p_ens.tolist(), 'fold_artifacts': fold_artifacts if keep_models else None}

def run_method_fixval(method_name, adapter_cfg, head_cfg, bn_tr, geo_tr, y_tr, bn_vl, geo_vl, y_vl, bn_te, geo_te, y_te, device, keep_models=False):
    label = f"{method_name}/{head_cfg['label']}/fv"
    is_table2 = 'cls' in adapter_cfg
    needs_fit = adapter_cfg.get('needs_fit', False)
    adapter = adapter_cfg['cls']() if is_table2 else copy.deepcopy(adapter_cfg['inst'])
    if needs_fit:
        adapter.fit(bn_tr)
    feat_dim = getattr(adapter, 'out_dim', adapter.__class__.out_dim) + 4
    if not is_table2:
        with torch.no_grad():
            X_tr_raw = torch.cat([adapter(bn_tr), geo_tr], dim=1).numpy()
            X_vl_raw = torch.cat([adapter(bn_vl), geo_vl], dim=1).numpy()
            X_te_raw = torch.cat([adapter(bn_te), geo_te], dim=1).numpy()
        sc = StandardScaler()
        X_tr = torch.from_numpy(np.clip(sc.fit_transform(X_tr_raw), -FIXED['clip'], FIXED['clip'])).float()
        X_vl = torch.from_numpy(np.clip(sc.transform(X_vl_raw), -FIXED['clip'], FIXED['clip'])).float()
        X_te = torch.from_numpy(np.clip(sc.transform(X_te_raw), -FIXED['clip'], FIXED['clip'])).float()
        clf = make_classifier(head_cfg, feat_dim, device, seed=FIXED['seed'])
        clf = train_fold_analytical(clf, X_tr, torch.from_numpy(y_tr).long(), X_vl, torch.from_numpy(y_vl).long(), head_cfg, device, 0, label)
        clf.eval()
        with torch.no_grad():
            val_p = torch.softmax(clf(X_vl.to(device)), 1)[:, 1].cpu().numpy()
            te_p = torch.softmax(clf(X_te.to(device)), 1)[:, 1].cpu().numpy()
        artifact = {'kind': 'analytic', 'state': {k: v.detach().cpu() for k, v in clf.state_dict().items()}, 'scaler_mean': sc.mean_.copy(), 'scaler_scale': sc.scale_.copy()} if keep_models else None
    else:
        clf = make_classifier(head_cfg, feat_dim, device, seed=FIXED['seed'])
        model = PoolingModel(adapter.to(device), clf).to(device)
        model = train_fold_learnable(model, bn_tr.to(device), geo_tr.float().to(device), y_tr, bn_vl.to(device), geo_vl.float().to(device), y_vl, head_cfg, device)
        model.eval()
        val_p, te_p = ([], [])
        with torch.no_grad():
            for i in range(0, len(y_vl), 64):
                val_p.extend(torch.softmax(model(bn_vl[i:i + 64].float().to(device), geo_vl[i:i + 64].float().to(device)), 1)[:, 1].cpu().numpy())
            for i in range(0, len(y_te), 64):
                te_p.extend(torch.softmax(model(bn_te[i:i + 64].float().to(device), geo_te[i:i + 64].float().to(device)), 1)[:, 1].cpu().numpy())
        val_p, te_p = (np.array(val_p), np.array(te_p))
        artifact = {'kind': 'learnable', 'state': {k: v.detach().cpu() for k, v in model.state_dict().items()}} if keep_models else None
        del model
    thr = find_opt_thr(y_vl, val_p)
    val_m = eval_metrics(y_vl, val_p)
    test_m = eval_metrics(y_te, te_p)
    test_mo = eval_metrics(y_te, te_p, thr=thr)
    print(f"  → {label}  VAL F1={val_m['f1']:.3f}  Test F1={test_m['f1']:.3f}  AUC={test_m['auc']:.3f}  MCC={test_m['mcc']:.3f}")
    del adapter, clf
    torch.cuda.empty_cache()
    return {'oof': val_m, 'test05': test_m, 'test_opt': test_mo, 'fold_thrs': [thr], 'oof_probs': val_p.tolist(), 'test_probs': te_p.tolist(), 'fold_artifacts': [artifact] if keep_models else None}

def make_figures(results, out_dir):
    methods = sorted(results.keys(), key=lambda m: max((results[m][h]['test05']['f1'] for h in ['KAN', 'MLP'] if h in results[m])), reverse=True)
    kan_f1 = [results[m]['KAN']['test05']['f1'] if 'KAN' in results[m] else 0 for m in methods]
    mlp_f1 = [results[m]['MLP']['test05']['f1'] if 'MLP' in results[m] else 0 for m in methods]
    kan_oof = [results[m]['KAN']['oof']['f1'] if 'KAN' in results[m] else 0 for m in methods]
    mlp_oof = [results[m]['MLP']['oof']['f1'] if 'MLP' in results[m] else 0 for m in methods]
    x = np.arange(len(methods))
    w = 0.35
    fig1, ax1 = plt.subplots(figsize=(14, 5))
    b1 = ax1.bar(x - w / 2, kan_f1, w, label='KAN #294', color='#1565C0', alpha=0.85)
    b2 = ax1.bar(x + w / 2, mlp_f1, w, label='MLP #800', color='#E53935', alpha=0.85)
    ax1.axhline(0.8008, color='#1565C0', ls='--', lw=1.2, alpha=0.6, label='KAN GAP+HM ref')
    ax1.axhline(0.793, color='#E53935', ls='--', lw=1.2, alpha=0.6, label='MLP GAP+HM ref')
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=35, ha='right', fontsize=9)
    ax1.set_ylabel('Test F1-macro')
    ax1.set_title('Benchmark Pooling — Test F1 (5-fold CV ensemble)')
    ax1.set_ylim(0, 1.0)
    ax1.legend(fontsize=8)
    ax1.grid(axis='y', alpha=0.3)
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=7)
    for bar in b2:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=7)
    fig1.tight_layout()
    fig1.savefig(os.path.join(out_dir, 'fig1_test_f1_pooling.png'), dpi=150)
    plt.close(fig1)
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    colors = {'KAN': '#1565C0', 'MLP': '#E53935'}
    for m in methods:
        for hk, hname in [('KAN', 'KAN#294'), ('MLP', 'MLP#800')]:
            if hk not in results[m]:
                continue
            oof = results[m][hk]['oof']['f1']
            test = results[m][hk]['test05']['f1']
            ax2.scatter(oof, test, color=colors[hk], s=60, alpha=0.8)
            ax2.annotate(f'{m}/{hk[:3]}', (oof, test), fontsize=6.5, textcoords='offset points', xytext=(4, 2))
    ax2.plot([0, 1], [0, 1], 'k--', lw=0.8, alpha=0.4, label='OOF=Test (diagonal)')
    ax2.scatter([0.8007], [0.8008], marker='*', s=200, color='#1565C0', zorder=5, label='KAN GAP+HM orig')
    ax2.scatter([0.793], [0.793], marker='*', s=200, color='#E53935', zorder=5, label='MLP GAP+HM orig')
    ax2.set_xlabel('OOF F1')
    ax2.set_ylabel('Test F1')
    ax2.set_title('Sobreajuste: OOF vs Test F1 por método')
    ax2.legend(fontsize=7)
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, 'fig2_oof_vs_test.png'), dpi=150)
    plt.close(fig2)
    print(f'\n  Figuras guardadas en {out_dir}/')

def print_table(results):
    rows = []
    for m, hdict in results.items():
        for hk in ['KAN', 'MLP']:
            if hk not in hdict:
                continue
            r = hdict[hk]
            rows.append((m, hk, r['oof']['f1'], r['test05']['f1'], r['test05']['mcc'], r['test05']['auc'], r['test05']['sens'], r['test05']['spec']))
    rows.sort(key=lambda x: x[3], reverse=True)
    print('\n')
    hdr = f"{'Método':<14}{'Cabeza':<9}{'OOF-F1':>7}{'Test-F1':>8}{'Test-MCC':>9}{'Test-AUC':>9}{'Sens':>7}{'Spec':>7}"
    sep = '─' * len(hdr)
    print(sep)
    print(hdr)
    print(sep)
    for m, hk, oof, tf1, mcc, auc, sens, spec in rows:
        marker = ' ★' if tf1 == max((r[3] for r in rows)) else ''
        print(f'{m:<14}{hk:<9}{oof:>7.3f}{tf1:>8.3f}{mcc:>9.3f}{auc:>9.3f}{sens:>7.3f}{spec:>7.3f}{marker}')
    print(sep)
    print(f'  Referencia: KAN GAP+HM test_F1=0.8008 | MLP GAP+HM test_F1=0.7930')

def main():
    print('=' * 65)
    print('  BENCHMARK: 12 MÉTODOS DE POOLING × KAN #294 + MLP #800')
    print('  5-fold patient-disjoint CV + ensemble test')
    print('=' * 65)
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'  Device: {device}')
    print('\n[Paso 0] Caché de bottleneck ...')
    build_cache()
    print('\n[Paso 1] Cargando caché ...')

    def L(f):
        return torch.load(os.path.join(BN_CACHE, f), weights_only=False)
    bn_tr = L('train_bn.pt').float()
    geo_tr = L('train_geo.pt').float()
    y_tr = L('train_y.pt').long().numpy()
    pid_tr = np.load(os.path.join(BN_CACHE, 'train_pids.npy'), allow_pickle=True)
    bn_vl = L('val_bn.pt').float()
    geo_vl = L('val_geo.pt').float()
    y_vl = L('val_y.pt').long().numpy()
    pid_vl = np.load(os.path.join(BN_CACHE, 'val_pids.npy'), allow_pickle=True)
    bn_te = L('test_bn.pt').float()
    geo_te = L('test_geo.pt').float()
    y_te = L('test_y.pt').long().numpy()
    if _cli_args.geo3_voxel:
        from geo_options import geo3_voxel
        geo_tr, geo_vl, geo_te = (geo3_voxel(geo_tr), geo3_voxel(geo_vl), geo3_voxel(geo_te))
    bn_all = torch.cat([bn_tr, bn_vl], dim=0)
    geo_all = torch.cat([geo_tr, geo_vl], dim=0)
    y_all = np.concatenate([y_tr, y_vl])
    groups = np.concatenate([pid_tr, pid_vl])
    print(f'  CV   : {bn_all.shape}  Ben={(y_all == 0).sum()} Mal={(y_all == 1).sum()}')
    print(f'  Test : {bn_te.shape}   Ben={(y_te == 0).sum()} Mal={(y_te == 1).sum()}')
    print(f'  Pacientes únicos: {len(set(groups.tolist()))}')
    results = {}
    HEAD_CFGS = [KAN_294, MLP_800]
    for m_name, a_cfg in ADAPTERS.items():
        results[m_name] = {}
        print(f"\n{'━' * 55}")
        print(f"  MÉTODO: {m_name}  (Tabla {a_cfg['table']})", flush=True)
        print(f"{'━' * 55}")
        for hcfg in HEAD_CFGS:
            hk = 'KAN' if hcfg['head'] == 'KAN' else 'MLP'
            print(f"\n  ── {hcfg['label']} ──", flush=True)
            res = run_method(m_name, a_cfg, hcfg, bn_all, geo_all, y_all, groups, bn_te, geo_te, y_te, device)
            results[m_name][hk] = res
    json_path = os.path.join(OUT_DIR, 'results_pooling_benchmark.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print_table(results)
    make_figures(results, OUT_DIR)
    print(f'\n  JSON: {os.path.relpath(json_path, _DIR)}')
    print('=' * 65)
if __name__ == '__main__':
    main()
