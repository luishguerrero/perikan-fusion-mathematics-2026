import argparse, os, sys, numpy as np, torch, torch.nn as nn
from tqdm import tqdm
from monai.networks.nets import SwinUNETR
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')
sys.path.insert(0, __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr')
from config_train import TrainConfig
from dataset import LIDCNoduleDataset, get_val_transforms

def compute_geo_hard(seg_logits):
    B, _, D, H, W = seg_logits.shape
    tv = float(D * H * W)
    dev, dt = (seg_logits.device, seg_logits.dtype)
    eps = 1e-08
    mask = (seg_logits.argmax(dim=1) == 1).float()
    gd = torch.linspace(0.0, 1.0, D, device=dev, dtype=dt)[:, None, None].expand(D, H, W)
    gh = torch.linspace(0.0, 1.0, H, device=dev, dtype=dt)[None, :, None].expand(D, H, W)
    gw = torch.linspace(0.0, 1.0, W, device=dev, dtype=dt)[None, None, :].expand(D, H, W)
    geo = torch.zeros(B, 4, device=dev, dtype=dt)
    for b in range(B):
        m = mask[b]
        n = m.sum()
        geo[b, 0] = n / tv
        if n < 3.0:
            continue
        ns = n + eps
        cd = (m * gd).sum() / ns
        ch = (m * gh).sum() / ns
        cw_ = (m * gw).sum() / ns
        pd = gd - cd
        ph_ = gh - ch
        pw = gw - cw_
        cov = torch.stack([torch.stack([(m * pd * pd).sum() / ns, (m * pd * ph_).sum() / ns, (m * pd * pw).sum() / ns]), torch.stack([(m * pd * ph_).sum() / ns, (m * ph_ * ph_).sum() / ns, (m * ph_ * pw).sum() / ns]), torch.stack([(m * pd * pw).sum() / ns, (m * ph_ * pw).sum() / ns, (m * pw * pw).sum() / ns])])
        try:
            ev = torch.linalg.eigvalsh(cov)
            geo[b, 1] = (ev[0].clamp(eps) / (ev[1].clamp(eps) + eps)).clamp(0.0, 1.0)
            geo[b, 2] = (ev[0].clamp(eps) / (ev[2].clamp(eps) + eps)).clamp(0.0, 1.0)
        except:
            pass
        geo[b, 3] = torch.tanh((m * pd * ph_ * pw).sum() / ns ** 2)
    return geo

class Enc(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        try:
            self.s = SwinUNETR(in_channels=cfg.in_channels, out_channels=cfg.seg_classes, feature_size=cfg.feature_size, use_checkpoint=False)
        except TypeError:
            self.s = SwinUNETR(img_size=cfg.img_size, in_channels=cfg.in_channels, out_channels=cfg.seg_classes, feature_size=cfg.feature_size, use_checkpoint=False)

    @torch.no_grad()
    def forward(self, x):
        cap = {}
        h = self.s.encoder10.register_forward_hook(lambda m, i, o: cap.__setitem__('bn', o))
        h2 = self.s.swinViT.register_forward_hook(lambda m, i, o: cap.__setitem__('hs', o))
        lg = self.s(x)
        h.remove()
        h2.remove()
        mask = (lg.argmax(1, keepdim=True) == 1).float()
        mp = torch.nn.functional.max_pool3d

        def st(v, m):
            den = m.sum(dim=(2, 3, 4)).clamp(min=1.0)
            mu = (v * m).sum(dim=(2, 3, 4)) / den
            return (mu, ((v * v * m).sum(dim=(2, 3, 4)) / den - mu * mu).clamp(min=0).sqrt())

        def pct(v, m):
            B_, C_ = v.shape[:2]
            o = torch.zeros(B_, 2 * C_, device=v.device)
            for b in range(B_):
                sel = m[b, 0] > 0
                if sel.sum() >= 2:
                    o[b] = torch.quantile(v[b][:, sel], torch.tensor([0.1, 0.9], device=v.device), dim=1).reshape(-1)
            return o
        feats = []

        def capas(m, k, paso):
            out = []
            prev = m
            for i in range(1, k + 1):
                d = mp(m, 2 * paso * i + 1, 1, paso * i)
                out.append((d - prev).clamp(min=0))
                prev = d
            return out
        for lvl, k in ((0, 3), (1, 2), (2, 1), (3, 1)):
            f = cap['hs'][lvl].float()
            mk = torch.nn.functional.adaptive_max_pool3d(mask, f.shape[2:])
            feats += [*st(f, mk)]
            for c in capas(mk, k, 1):
                feats += [*st(f, c)]
        x_ = x.float()
        feats += [*st(x_, mask), pct(x_, mask)]
        for c in capas(mask, 4, 2):
            feats += [*st(x_, c), pct(x_, c)]
        return (cap['bn'].cpu().half(), compute_geo_hard(lg).cpu(), torch.cat(feats, 1).cpu())

def collect(model, manifest, root, cfg, device, name):
    ds = LIDCNoduleDataset(manifest_path=manifest, data_root=root, transforms=get_val_transforms(cfg))
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True, persistent_workers=cfg.num_workers > 0)
    bns, geos, ys, ps, mss = ([], [], [], [], [])
    print(f'  {name} ({len(ds)} patches)...')
    for batch in tqdm(dl, desc=name):
        pos = batch['has_nodule'].bool()
        if not pos.any():
            continue
        bn, geo, ms = model(batch['image'][pos].to(device))
        bns.append(bn)
        geos.append(geo)
        mss.append(ms)
        ys.append(batch['label'][pos].clamp(min=0))
        ps.extend((batch['patient_id'][i] for i in pos.nonzero(as_tuple=True)[0].tolist()))
    print(f'    {name}: {len(ps)} positivos')
    return (torch.cat(bns), torch.cat(geos), torch.cat(ys).long(), np.array(ps, dtype=str), torch.cat(mss).numpy())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage1-ckpt', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--train-manifest', default=None)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--num-workers', type=int, default=4)
    args = ap.parse_args()
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    cfg = TrainConfig()
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    cfg.mal_classes = 2
    train_manifest_path = args.train_manifest if args.train_manifest else cfg.train_manifest
    model = Enc(cfg).to(dev)
    ck = torch.load(args.stage1_ckpt, map_location='cpu', weights_only=False)
    sd = ck.get('model_state', ck.get('model_state_dict', ck))
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    nsd = {}
    for k, v in sd.items():
        nsd['s.' + k[len('swin_unetr.'):] if k.startswith('swin_unetr.') else k if k.startswith('s.') else f's.{k}'] = v
    miss = model.load_state_dict(nsd, strict=False).missing_keys
    print(f'  Pesos cargados  missing={len(miss)}')
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    splits = [('train', train_manifest_path, cfg.train_root), ('val', cfg.val_manifest, cfg.val_root), ('test', os.path.join(cfg.data_root, 'test', 'manifests', 'patch_manifest.csv'), os.path.join(cfg.data_root, 'test'))]
    for name, manifest, root in splits:
        bn, geo, y, pids, ms = collect(model, manifest, root, cfg, dev, name)
        np.save(os.path.join(args.output_dir, f'{name}_ms.npy'), ms.astype(np.float32))
        d = args.output_dir
        torch.save(bn, os.path.join(d, f'{name}_bn.pt'))
        torch.save(geo, os.path.join(d, f'{name}_geo.pt'))
        torch.save(y, os.path.join(d, f'{name}_y.pt'))
        np.save(os.path.join(d, f'{name}_pids.npy'), pids)
        print(f'    saved {name}: bn={bn.shape} geo={geo.shape} Ben={(y == 0).sum()} Mal={(y == 1).sum()}')
    import json as _j
    b = {}
    o = 0
    for lvl, c, k in ((0, 48, 3), (1, 96, 2), (2, 192, 1), (3, 384, 1)):
        for n in ['mmean', 'msd'] + [f'c{i}{e}' for i in range(1, k + 1) for e in ('mean', 'sd')]:
            b[f'n{lvl}_{n}'] = [o, o + c]
            o += c
    for n, c in [('img_mmean', 1), ('img_msd', 1), ('img_mpct', 2)] + [(f'img_c{i}{e}', w) for i in range(1, 5) for e, w in (('mean', 1), ('sd', 1), ('pct', 2))]:
        b[n] = [o, o + c]
        o += c
    assert o == np.load(os.path.join(args.output_dir, 'test_ms.npy')).shape[1], (o, 'dimensión de bloques')
    _j.dump(b, open(os.path.join(args.output_dir, 'ms_bloques.json'), 'w'), indent=1)
    print('Cache completo.')
if __name__ == '__main__':
    main()
