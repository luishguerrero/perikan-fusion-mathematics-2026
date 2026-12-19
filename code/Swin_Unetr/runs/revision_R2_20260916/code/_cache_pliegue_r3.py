import argparse, json, os, re, sys
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm
from monai.networks.nets import SwinUNETR
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
from config_train import TrainConfig
from dataset import LIDCNoduleDataset, get_val_transforms
from _cache_multiescala3_r2 import compute_geo_hard
W_MM = 2.0
AMP = torch.nn.functional.adaptive_max_pool3d

def espaciado(row):
    try:
        s = np.array(json.loads(str(row['voxel_spacing_mm'])), float)
    except Exception:
        s = np.full(3, np.nan)
    if s.shape != (3,):
        s = np.full(3, np.nan)
    if int(row['malignancy_label']) in (1, 2, 4, 5):
        assert np.isfinite(s).all(), row['image_path']
    m = re.search('rot90_k(\\d)_axes\\((\\d), (\\d)\\)', str(row.get('aug_params', '')))
    if m and int(m.group(1)) % 2 == 1:
        a, b = (int(m.group(2)), int(m.group(3)))
        s[[a, b]] = s[[b, a]]
    return s

class DS(LIDCNoduleDataset):

    def __getitem__(self, i):
        d = super().__getitem__(i)
        d['fila'] = i
        return d

class Enc(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        try:
            self.s = SwinUNETR(in_channels=cfg.in_channels, out_channels=cfg.seg_classes, feature_size=cfg.feature_size, use_checkpoint=False)
        except TypeError:
            self.s = SwinUNETR(img_size=cfg.img_size, in_channels=cfg.in_channels, out_channels=cfg.seg_classes, feature_size=cfg.feature_size, use_checkpoint=False)

    @torch.no_grad()
    def forward(self, x, esp):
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
        x_ = x.float()
        fg = []
        for lvl in (0, 1, 2, 3):
            f = cap['hs'][lvl].float()
            mk = AMP(mask, f.shape[2:])
            ring = (mp(mk, 3, 1, 1) - mk).clamp(min=0)
            fg += [*st(f, mk), *st(f, ring), *st(f, torch.ones_like(mk))]
        ring_i = (mp(mask, 7, 1, 3) - mask).clamp(min=0)
        fg += [*st(x_, mask), pct(x_, mask), *st(x_, ring_i), pct(x_, ring_i)]

        def capas(m, k, paso):
            out = []
            prev = m
            for i in range(1, k + 1):
                d = mp(m, 2 * paso * i + 1, 1, paso * i)
                out.append((d - prev).clamp(min=0))
                prev = d
            return out
        f4 = []
        for lvl, k in ((0, 3), (1, 2), (2, 1), (3, 1)):
            f = cap['hs'][lvl].float()
            mk = AMP(mask, f.shape[2:])
            f4 += [*st(f, mk)]
            for c in capas(mk, k, 1):
                f4 += [*st(f, c)]
        f4 += [*st(x_, mask), pct(x_, mask)]
        for c in capas(mask, 4, 2):
            f4 += [*st(x_, c), pct(x_, c)]
        B_ = x.shape[0]
        rmm = torch.zeros_like(mask)
        mnp = mask[:, 0].cpu().numpy().astype(bool)
        for b in range(B_):
            if mnp[b].any():
                d = distance_transform_edt(~mnp[b], sampling=esp[b])
                rmm[b, 0] = torch.from_numpy(((d > 0) & (d <= W_MM)).astype(np.float32)).to(mask.device)
        fm = []
        ret = torch.zeros(B_, 4)
        for lvl in (0, 1, 2, 3):
            f = cap['hs'][lvl].float()
            mk = AMP(mask, f.shape[2:])
            r = (AMP(rmm, f.shape[2:]) - mk).clamp(min=0)
            r1 = (mp(mk, 3, 1, 1) - mk).clamp(min=0)
            vac = (r.sum(dim=(1, 2, 3, 4)) == 0) & (mk.sum(dim=(1, 2, 3, 4)) > 0)
            r[vac] = r1[vac]
            ret[:, lvl] = vac.float().cpu()
            fm += [*st(f, r)]
        fm += [*st(x_, rmm), pct(x_, rmm)]
        pm = torch.from_numpy(np.packbits(mnp.reshape(B_, -1).astype(np.uint8), axis=1))
        return (cap['bn'].cpu().half(), compute_geo_hard(lg).cpu(), torch.cat(fg, 1).cpu(), torch.cat(f4, 1).cpu(), torch.cat(fm, 1).cpu(), ret, pm)

def collect(model, manifest, root, cfg, device, name, out):
    ds = DS(manifest_path=manifest, data_root=root, transforms=get_val_transforms(cfg))
    esp_all = np.stack([espaciado(r) for _, r in ds.df.iterrows()])
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True, persistent_workers=cfg.num_workers > 0)
    acc = {k: [] for k in ('bn', 'geo', 'msg', 'ms4', 'mm', 'ret', 'predmask', 'y', 'fila')}
    ps = []
    print(f'  {name} ({len(ds)} filas del manifiesto)...', flush=True)
    for batch in tqdm(dl, desc=name, mininterval=30):
        pos = batch['has_nodule'].bool()
        if not pos.any():
            continue
        fil = batch['fila'][pos].numpy()
        r = model(batch['image'][pos].to(device), esp_all[fil])
        for k, v in zip(('bn', 'geo', 'msg', 'ms4', 'mm', 'ret', 'predmask'), r):
            acc[k].append(v.numpy())
        acc['y'].append(batch['label'][pos].clamp(min=0).numpy())
        acc['fila'].append(fil)
        ps.extend((batch['patient_id'][i] for i in pos.nonzero(as_tuple=True)[0].tolist()))
    for k, v in acc.items():
        np.save(os.path.join(out, f'{name}_{k}.npy'), np.concatenate(v))
    np.save(os.path.join(out, f'{name}_pids.npy'), np.array(ps, dtype=str))
    fila = np.concatenate(acc['fila'])
    np.save(os.path.join(out, f'{name}_ruta.npy'), ds.df['image_path'].values[fila].astype(str))
    ret = np.concatenate(acc['ret'])
    print(f'    {name}: {len(ps)} parches · anillo mm vacío→1 celda por nivel: {ret.sum(0).astype(int).tolist()}', flush=True)

def bloques(out):
    b = {}
    o = 0
    for lvl, c in ((0, 48), (1, 96), (2, 192), (3, 384)):
        for k in ('mmean', 'msd', 'rmean', 'rsd', 'gmean', 'gsd'):
            b[f'n{lvl}_{k}'] = [o, o + c]
            o += c
    for k, c in (('img_mmean', 1), ('img_msd', 1), ('img_mpct', 2), ('img_rmean', 1), ('img_rsd', 1), ('img_rpct', 2)):
        b[k] = [o, o + c]
        o += c
    b4 = {}
    o = 0
    for lvl, c, k in ((0, 48, 3), (1, 96, 2), (2, 192, 1), (3, 384, 1)):
        for nm in ['mmean', 'msd'] + [f'c{i}{s}' for i in range(1, k + 1) for s in ('mean', 'sd')]:
            b4[f'n{lvl}_{nm}'] = [o, o + c]
            o += c
    for nm, c in (('img_mmean', 1), ('img_msd', 1), ('img_mpct', 2)):
        b4[nm] = [o, o + c]
        o += c
    for i in range(1, 5):
        for nm, c in ((f'img_c{i}mean', 1), (f'img_c{i}sd', 1), (f'img_c{i}pct', 2)):
            b4[nm] = [o, o + c]
            o += c
    bm = {}
    o = 0
    for lvl, c in ((0, 48), (1, 96), (2, 192), (3, 384)):
        for k in ('rmmmean', 'rmmsd'):
            bm[f'n{lvl}_{k}'] = [o, o + c]
            o += c
    for k, c in (('img_rmmmean', 1), ('img_rmmsd', 1), ('img_rmmpct', 2)):
        bm[k] = [o, o + c]
        o += c
    json.dump(dict(msg=b, ms4=b4, mm=bm), open(os.path.join(out, 'bloques.json'), 'w'), indent=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modo', required=True, choices=['originales', 'copias', 'score3'])
    ap.add_argument('--manifest', default=None, help='copias: manifiesto del pliegue (se toman solo las filas is_augmented)')
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--stage1-ckpt', default=os.path.join(SW, 'runs', 'stage1_lr_6e-4_hd_0.5_no_last', 'best_model.pt'))
    ap.add_argument('--device', default='0')
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--num-workers', type=int, default=4)
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.output_dir, 'LISTO')):
        sys.exit(f'ABORTO: {a.output_dir} ya está completo')
    os.makedirs(a.output_dir, exist_ok=True)
    dev = torch.device(f'cuda:{a.device}' if a.device != 'cpu' else 'cpu')
    cfg = TrainConfig()
    cfg.batch_size = a.batch_size
    cfg.num_workers = a.num_workers
    cfg.mal_classes = 2
    model = Enc(cfg).to(dev)
    ck = torch.load(a.stage1_ckpt, map_location='cpu', weights_only=False)
    sd = ck.get('model_state', ck.get('model_state_dict', ck))
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    nsd = {'s.' + k[len('swin_unetr.'):] if k.startswith('swin_unetr.') else k if k.startswith('s.') else f's.{k}': v for k, v in sd.items()}
    miss = model.load_state_dict(nsd, strict=False).missing_keys
    print(f'  Pesos cargados  missing={len(miss)}', flush=True)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    if a.modo == 'originales':
        splits = [('train', os.path.join(cfg.data_root, 'train', 'manifests', 'patch_manifest_originals_only.csv'), cfg.train_root), ('val', cfg.val_manifest, cfg.val_root), ('test', os.path.join(cfg.data_root, 'test', 'manifests', 'patch_manifest.csv'), os.path.join(cfg.data_root, 'test'))]
    elif a.modo == 'score3':
        cc = pd.read_csv(os.path.join(SW, 'runs', 'tcia', 'concordancia.csv'))
        cc = cc[cc['estudio'] == 'excluido(3)']
        splits = []
        for sp in ('train', 'val', 'test'):
            mp = os.path.join(cfg.data_root, sp, 'manifests', 'patch_manifest_originals_only.csv' if sp == 'train' else 'patch_manifest.csv')
            m = pd.read_csv(mp)
            m = m[m['malignancy_label'] == 3].copy()
            m['nid'] = pd.to_numeric(m['nodule_id'], errors='coerce')
            c = cc[cc['split'] == sp]
            m = m.merge(c[['patient_id', 'instance_id', 'oro', 'diameter_mm']].rename(columns={'instance_id': 'nid', 'diameter_mm': 'diam_tcia'}), on=['patient_id', 'nid'], how='inner')
            assert len(m) == len(c), (sp, len(m), len(c))
            m['malignancy_label'] = 1
            man = os.path.join(a.output_dir, f'manifiesto_score3_{sp}.csv')
            m.to_csv(man, index=False)
            splits.append((f's3{sp}', man, os.path.join(cfg.data_root, sp)))
        print(f'  nódulos de puntuación 3 con patología: {len(cc)}', flush=True)
    else:
        df = pd.read_csv(a.manifest)
        df = df[df['is_augmented'].astype(str) == 'True'].reset_index(drop=True)
        man = os.path.join(a.output_dir, 'manifiesto_copias.csv')
        df.to_csv(man, index=False)
        print(f'  copias del pliegue: {len(df)}', flush=True)
        splits = [('copias', man, cfg.train_root)]
    for name, manifest, root in splits:
        collect(model, manifest, root, cfg, dev, name, a.output_dir)
    bloques(a.output_dir)
    open(os.path.join(a.output_dir, 'LISTO'), 'w').write('ok\n')
    print('Caché completo.', flush=True)
if __name__ == '__main__':
    main()
