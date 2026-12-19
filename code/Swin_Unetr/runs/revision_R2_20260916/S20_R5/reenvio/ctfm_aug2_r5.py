import argparse, os, sys, time
import numpy as np
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
R2 = os.path.join(SW, 'runs', 'revision_R2_20260916')
OUT = os.path.join(R2, 'S20_R5', 'reenvio', 'ctfm_aug')
ap = argparse.ArgumentParser()
ap.add_argument('--device', default='cuda:1')
ap.add_argument('--sonda', action='store_true')
a = ap.parse_args()
TRANS = [(z, k, x) for z in (0, 1) for k in range(4) for x in (0, 1)]
F_EMB = os.path.join(OUT, 'emb_dev_aug2.npy')
if not a.sonda:
    import torch, torch.nn.functional as F, nibabel as nib
    sys.path.insert(0, SW)
    os.chdir(f'{SW}/runs')
    from split_utils import manifest_rows, load_cache
    from monai.networks.nets import SwinUNETR
    from monai.networks.nets.segresnet_ds import SegResEncoder
    from safetensors.torch import load_file
    from config_train import TrainConfig
    DEV = torch.device(a.device)
    PT = 'pretrained_R3'
    DATA = f'{SW}/../LIDC_processed'
    C = load_cache(with_bn=False, cache_dir='bn_cache_noaug')
    tr = manifest_rows('train', C['pid_train'], manifest=f'{DATA}/train/manifests/patch_manifest_originals_only.csv')
    va = manifest_rows('val', C['pid_val'])
    filas = [('train', r) for r in tr.itertuples()] + [('val', r) for r in va.itertuples()]
    E1 = np.load(os.path.join(OUT, 'emb_dev_aug.npy'), mmap_mode='r')
    assert E1.shape[1] == len(filas)

    def limpia(sd, prefijos=('module.', 'trunk.', 'model.', 'backbone.')):
        out = {}
        for k, v in sd.items():
            for p in prefijos:
                if k.startswith(p):
                    k = k[len(p):]
            out[k] = v
        return out
    cfg = TrainConfig()
    s1 = SwinUNETR(img_size=cfg.img_size, in_channels=cfg.in_channels, out_channels=cfg.seg_classes, feature_size=cfg.feature_size, use_checkpoint=False)
    ck = torch.load(f'{SW}/runs/stage1_lr_6e-4_hd_0.5_no_last/best_model.pt', map_location='cpu', weights_only=False)
    sd = {k.replace('module.', ''): v for k, v in ck.get('model_state', ck.get('model_state_dict', ck)).items()}
    sd = {k[len('swin_unetr.'):] if k.startswith('swin_unetr.') else k[2:] if k.startswith('s.') else k: v for k, v in sd.items()}
    t = s1.state_dict()
    s1.load_state_dict({k: v for k, v in sd.items() if k in t and v.shape == t[k].shape}, strict=False)
    s1 = s1.eval().to(DEV)
    ct = SegResEncoder(spatial_dims=3, in_channels=1, init_filters=32, blocks_down=(1, 2, 2, 4, 4))
    sdc = limpia(load_file(f'{PT}/ctfm_model.safetensors'))
    t = ct.state_dict()
    ok = {k: v for k, v in sdc.items() if k in t and v.shape == t[k].shape}
    assert len(ok) == len(t)
    ct.load_state_dict(ok)
    ct = ct.eval().to(DEV)
    _k = torch.exp(-torch.arange(-1, 2, dtype=torch.float32) ** 2 / (2 * 0.7 ** 2))
    _k = _k / _k.sum()
    K3 = (_k[:, None, None] * _k[None, :, None] * _k[None, None, :])[None, None].to(DEV)

    def region(feats, mt):
        out = []
        for f in feats:
            f = f.float()
            mk = F.adaptive_max_pool3d(mt, f.shape[2:])
            ring = (F.max_pool3d(mk, 3, 1, 1) - mk).clamp(min=0)
            for r in (mk, ring):
                den = r.sum(dim=(2, 3, 4)).clamp(min=1.0)
                mu = (f * r).sum(dim=(2, 3, 4)) / den
                out += [mu, ((f * f * r).sum(dim=(2, 3, 4)) / den - mu * mu).clamp(min=0).sqrt()]
        return torch.cat(out, 1).flatten().cpu().numpy()

    def tr_(t, z, k, x):
        if z:
            t = t.flip(2)
        if k:
            t = torch.rot90(t, k, dims=(3, 4))
        if x:
            t = t.flip(4)
        return t
    E = np.zeros((len(TRANS), len(filas), E1.shape[2]), np.float16)
    t0 = time.time()
    with torch.no_grad():
        for i, (nom, r) in enumerate(filas):
            g = torch.Generator()
            g.manual_seed(i)
            v = np.asarray(nib.load(f'{DATA}/{nom}/{r.image_path}').dataobj).astype(np.float32)
            x = np.clip((v - cfg.hu_min) / (cfg.hu_max - cfg.hu_min), 0, 1).astype(np.float32)
            M = (s1(torch.from_numpy(x)[None, None].to(DEV)).argmax(1) == 1).float()[:, None]
            v2 = torch.from_numpy(np.clip((v + 1024.0) / 3072.0, 0, 1).astype(np.float32))[None, None].to(DEV)
            if i == 0:
                d = np.abs(region(ct(v2), M) - E1[0, 0].astype(np.float32))
                print(f'  control limpio: máx|Δ| rel {d.max() / (np.abs(E1[0, 0].astype(np.float32)).max() + 1e-06):.1e}', flush=True)
            for j, (z, k, xf) in enumerate(TRANS):
                sh = [int(s) for s in torch.randint(-3, 4, (3,), generator=g)]
                n = F.conv3d(torch.randn(v2.shape, generator=g).to(DEV), K3, padding=1)
                n = n / n.std().clamp(min=1e-06)
                s = float(torch.rand(1, generator=g).item()) * 40.0 / 3072.0
                vt = (tr_(v2, z, k, xf) + s * tr_(n, z, k, xf)).clamp(0, 1)
                vt = torch.roll(vt, shifts=sh, dims=(2, 3, 4))
                mt = torch.roll(tr_(M, z, k, xf), shifts=sh, dims=(2, 3, 4))
                E[j, i] = region(ct(vt), mt)
            if i % 200 == 0:
                print(f'  {i}/{len(filas)} ({time.time() - t0:.0f}s)', flush=True)
    assert np.isfinite(E.astype(np.float32)).all()
    np.save(F_EMB, E)
    print('CTFM_AUG2_EMB_LISTO', flush=True)
    sys.exit()
sys.path.insert(0, os.path.join(R2, 'code'))
import pandas as pd
import comun_r5 as K
from stats_paired import find_opt_thr
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
yd, folds = (K.yd, K.folds)
umbral = lambda o: float(np.mean([find_opt_thr(yd[vl], o[vl]) for _, vl in folds]))
logit = lambda p: np.log(np.clip(p, 1e-06, 1 - 1e-06) / (1 - np.clip(p, 1e-06, 1 - 1e-06)))
E1 = np.load(os.path.join(OUT, 'emb_dev_aug.npy')).astype(np.float32)
E2 = np.load(F_EMB).astype(np.float32)
nT = len(E1)

def oof_sonda(c, con_ruido):
    o = np.zeros(len(yd))
    for trn, vl in folds:
        Xtr = E1[:, trn].reshape(-1, E1.shape[2])
        ytr = np.tile(yd[trn], nT)
        if con_ruido:
            Xtr = np.vstack([Xtr, E2[:, trn].reshape(-1, E2.shape[2])])
            ytr = np.concatenate([ytr, np.tile(yd[trn], nT)])
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(C=c, max_iter=5000, class_weight='balanced').fit(sc.transform(Xtr), ytr)
        o[vl] = np.mean([lr.predict_proba(sc.transform(E1[j, vl]))[:, 1] for j in range(nT)], 0)
    return o

def sonda(con_ruido):
    sel = {c: matthews_corrcoef(yd, (oof_sonda(c, con_ruido) >= 0.5).astype(int)) for c in (0.0001, 0.001, 0.01, 0.1, 1.0)}
    c = max(sel, key=sel.get)
    print(f"  sonda {('aug32' if con_ruido else 'aug16')}: C = {c}", flush=True)
    return oof_sonda(c, con_ruido)

def s0(d):
    o = np.full(len(yd), np.nan)
    for k in range(5):
        z = np.load(os.path.join(K.S20, d, f'fin_s0_f{k}.npz'))
        o[z['idx_k']] = z['pred_k']
    return o
PK, RA = (logit(s0(os.path.join('ft', 'C2_rc_dosisbaja', 's0_solo'))), logit(K.referencia('A_radiomics_RF')['oof'].mean(0)))

def fusion(ct):
    X = np.column_stack([PK, logit(ct), RA])
    o = np.zeros(len(yd))
    for trn, vl in folds:
        o[vl] = make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2, extrapolation='linear'), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced')).fit(X[trn], yd[trn]).predict_proba(X[vl])[:, 1]
    return o

def met(o, th, b=slice(None)):
    return np.array([matthews_corrcoef(yd[b], (o[b] >= th).astype(int)), roc_auc_score(yd[b], o[b])])
S = {'aug16+tta (adoptada)': sonda(False), 'aug32+tta (principal)': sonda(True)}
rng = np.random.default_rng(0)
B = [rng.integers(0, len(yd), len(yd)) for _ in range(2000)]
filas = []
for nivel in ('ctfm_sola', 'fusion'):
    V = S if nivel == 'ctfm_sola' else {k: fusion(v) for k, v in S.items()}
    r = V['aug16+tta (adoptada)']
    tr = umbral(r)
    mr = met(r, tr)
    for n, o in V.items():
        th = umbral(o)
        m = met(o, th)
        d = np.array([met(o, th, b) - met(r, tr, b) for b in B]) if 'principal' in n else np.zeros((1, 2))
        filas.append(dict(nivel=nivel, brazo=n, mcc_oof=m[0], auc_oof=m[1], auc144_oof=roc_auc_score(yd[K.IO], o[K.IO]), d_mcc=m[0] - mr[0], d_mcc_lo=np.percentile(d[:, 0], 2.5), d_mcc_hi=np.percentile(d[:, 0], 97.5), d_auc=m[1] - mr[1], d_auc_lo=np.percentile(d[:, 1], 2.5), d_auc_hi=np.percentile(d[:, 1], 97.5)))
R = pd.DataFrame(filas)
R.to_csv(os.path.join(OUT, 'cribado_aug2.csv'), index=False)
pd.set_option('display.width', 250)
print(R.round(3).to_string(index=False))
print('CTFM_AUG2_DEV_LISTO', flush=True)
