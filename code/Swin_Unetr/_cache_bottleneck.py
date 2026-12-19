import argparse, os, sys, numpy as np, torch, torch.nn as nn
from tqdm import tqdm
from monai.networks.nets import SwinUNETR
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
        lg = self.s(x)
        h.remove()
        return (cap['bn'].cpu().half(), compute_geo_hard(lg).cpu(), lg)

def collect(model, manifest, root, cfg, device, name):
    ds = LIDCNoduleDataset(manifest_path=manifest, data_root=root, transforms=get_val_transforms(cfg))
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True, persistent_workers=cfg.num_workers > 0)
    bns, geos, ys, ps = ([], [], [], [])
    print(f'  {name} ({len(ds)} patches)...')
    for batch in tqdm(dl, desc=name):
        pos = batch['has_nodule'].bool()
        if not pos.any():
            continue
        bn, geo, _ = model(batch['image'][pos].to(device))
        bns.append(bn)
        geos.append(geo)
        ys.append(batch['label'][pos].clamp(min=0))
        ps.extend((batch['patient_id'][i] for i in pos.nonzero(as_tuple=True)[0].tolist()))
    print(f'    {name}: {len(ps)} positivos')
    return (torch.cat(bns), torch.cat(geos), torch.cat(ys).long(), np.array(ps, dtype=str))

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
        bn, geo, y, pids = collect(model, manifest, root, cfg, dev, name)
        d = args.output_dir
        torch.save(bn, os.path.join(d, f'{name}_bn.pt'))
        torch.save(geo, os.path.join(d, f'{name}_geo.pt'))
        torch.save(y, os.path.join(d, f'{name}_y.pt'))
        np.save(os.path.join(d, f'{name}_pids.npy'), pids)
        print(f'    saved {name}: bn={bn.shape} geo={geo.shape} Ben={(y == 0).sum()} Mal={(y == 1).sum()}')
    print('Cache completo.')
if __name__ == '__main__':
    main()
