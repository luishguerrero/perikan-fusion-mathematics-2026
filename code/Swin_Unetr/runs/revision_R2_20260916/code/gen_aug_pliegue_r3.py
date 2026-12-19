import argparse
import os
import random
import sys
import time
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SWIN = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', '..'))
REV = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, SWIN)
from familias_r2 import construir_familia, aplicar_combinada
sys.path.insert(0, os.path.join(SWIN, 'runs', 'bloqueC_20260913'))
from c_brazos import pid2fold
LIDC_ROOT = os.path.abspath(os.path.join(SWIN, '..', 'LIDC_processed'))
BN_CACHE_NOAUG = os.path.join(SWIN, 'runs', 'bn_cache_noaug')
ORIG_MAN = os.path.join(LIDC_ROOT, 'train', 'manifests', 'patch_manifest_originals_only.csv')
STAGE1_CKPT = os.path.join(SWIN, 'runs', 'stage1_lr_6e-4_hd_0.5_no_last', 'best_model.pt')
PATCH_SIZE = (96, 96, 96)
HU_MIN, HU_MAX = (-1000.0, 400.0)
CLASSES = [1, 2, 4, 5]
TARGET_PER_CLASS = 800
MAX_COPIES_PER_NODE = 8
MAX_CONSEC_REJECT = 40
KNN_K = 7
KNN_THR = 0.57
KNN_BUF = 70
SMOKE_TARGET = 2
CLASS_NAMES = {1: 'C1', 2: 'C2', 4: 'C4', 5: 'C5'}

def cls_to_target_label(clase):
    return 0 if clase in (1, 2) else 1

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
        ch_ = (m * gh).sum() / ns
        cw_ = (m * gw).sum() / ns
        pd_ = gd - cd
        ph = gh - ch_
        pw = gw - cw_
        cov = torch.stack([torch.stack([(m * pd_ * pd_).sum() / ns, (m * pd_ * ph).sum() / ns, (m * pd_ * pw).sum() / ns]), torch.stack([(m * pd_ * ph).sum() / ns, (m * ph * ph).sum() / ns, (m * ph * pw).sum() / ns]), torch.stack([(m * pd_ * pw).sum() / ns, (m * ph * pw).sum() / ns, (m * pw * pw).sum() / ns])])
        try:
            ev = torch.linalg.eigvalsh(cov)
            geo[b, 1] = (ev[0].clamp(eps) / (ev[1].clamp(eps) + eps)).clamp(0.0, 1.0)
            geo[b, 2] = (ev[0].clamp(eps) / (ev[2].clamp(eps) + eps)).clamp(0.0, 1.0)
        except Exception:
            pass
        geo[b, 3] = torch.tanh((m * pd_ * ph * pw).sum() / ns ** 2)
    return geo

class Enc(nn.Module):

    def __init__(self):
        super().__init__()
        try:
            self.s = SwinUNETR(in_channels=1, out_channels=2, feature_size=48, use_checkpoint=False)
        except TypeError:
            self.s = SwinUNETR(img_size=(96, 96, 96), in_channels=1, out_channels=2, feature_size=48, use_checkpoint=False)

    @torch.no_grad()
    def forward(self, x):
        cap = {}
        h = self.s.encoder10.register_forward_hook(lambda m, i, o: cap.__setitem__('bn', o))
        lg = self.s(x)
        h.remove()
        bn = cap['bn'].float()
        geo = compute_geo_hard(lg).float()
        return (bn, geo)

def encode_feat(model, img_numpy, device):
    img = np.ascontiguousarray(np.clip(img_numpy, HU_MIN, HU_MAX), dtype=np.float32)
    img = (img - HU_MIN) / (HU_MAX - HU_MIN)
    img_t = torch.from_numpy(img[None, None]).float().to(device)
    bn, geo = model(img_t)
    feat = torch.cat([bn[0].mean(dim=[1, 2, 3]), geo[0]], dim=0).reshape(1, -1)
    return feat.cpu().numpy()

def load_encoder(ckpt, device):
    model = Enc().to(device)
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    sd = ck.get('model_state', ck.get('model_state_dict', ck))
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    nsd = {}
    for k, v in sd.items():
        if k.startswith('swin_unetr.'):
            nsd['s.' + k[len('swin_unetr.'):]] = v
        else:
            nsd[k if k.startswith('s.') else f's.{k}'] = v
    miss = model.load_state_dict(nsd, strict=False).missing_keys
    print(f'     encoder cargado ({len(nsd)} capas, missing={len(miss)})', flush=True)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return model

def fisher_w(Z, y, expo):
    if expo == 0:
        return np.ones(Z.shape[1])
    m0, m1 = (Z[y == 0], Z[y == 1])
    w = np.abs(m1.mean(0) - m0.mean(0)) / np.sqrt(m1.var(0) + m0.var(0) + 1e-12)
    w = w ** expo
    return w * np.sqrt(len(w) / np.sum(w ** 2))

def build_knn_index(cache_dir, fisher_expo=0, pliegue=None, mapa=None):
    bn = torch.load(os.path.join(cache_dir, 'train_bn.pt'), weights_only=False).float().numpy()
    geo = torch.load(os.path.join(cache_dir, 'train_geo.pt'), weights_only=False).numpy()
    y = torch.load(os.path.join(cache_dir, 'train_y.pt'), weights_only=False).numpy().ravel()
    pids = np.load(os.path.join(cache_dir, 'train_pids.npy'), allow_pickle=True)
    assert bn.ndim == 5 and bn.shape[1] == 768, bn.shape
    assert len(bn) == 1146, f'bn_cache train esperado 1146 originales, son {len(bn)}'
    if pliegue is not None:
        keep = np.array([mapa[str(p)] != pliegue for p in pids])
        bn, geo, y, pids = (bn[keep], geo[keep], y[keep], pids[keep])
        print(f'     indice del pliegue {pliegue}: {keep.sum()} de 1146 originales', flush=True)
    gap = bn.mean(axis=(2, 3, 4))
    X = np.concatenate([gap, geo], axis=1)
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    w = fisher_w(Z, y, fisher_expo)
    print(f'     pesos Fisher (expo={fisher_expo}): geo={np.round(w[768:], 2)} GAP media={w[:768].mean():.3f}', flush=True)
    knn = NearestNeighbors(n_neighbors=min(len(X), KNN_BUF), metric='euclidean', n_jobs=-1)
    knn.fit(Z * w)
    return (knn, (scaler, w), y, pids)

def knn_vote(feat, knn, scaler, y, pids, query_pid):
    sc, w = scaler
    Xq = sc.transform(feat.astype(np.float64).reshape(1, -1)) * w
    _, idx = knn.kneighbors(Xq)
    idx = idx[0]
    idx = idx[pids[idx] != query_pid]
    idx = idx[:KNN_K]
    if len(idx) == 0:
        return (-1, 0.0)
    counts = np.bincount(y[idx], minlength=2)
    pred = int(np.argmax(counts))
    conf = counts[pred] / len(idx)
    return (pred, conf)

def load_nifti(p):
    nii = nib.load(p)
    return (np.asarray(nii.dataobj), nii.affine)

def save_nifti(data, affine, path, dtype=None):
    if dtype is not None:
        data = np.ascontiguousarray(data, dtype=dtype)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), path)

def dice_mask(a, b):
    a = (a > 0.5).astype(np.uint8)
    b = (b > 0.5).astype(np.uint8)
    inter = (a & b).sum()
    uni = a.sum() + b.sum()
    return 0.0 if uni == 0 else float(2 * inter / uni)

def identical_copy(img_c, msk_c, img_o, msk_o):
    return np.array_equal(img_c, img_o) and np.array_equal(msk_c, msk_o)

def pick_family(codigo, combinar):
    if combinar:
        codigos = [c.strip() for c in combinar.split(',') if c.strip()]
        return ('COMB(' + '>'.join(codigos) + ')', lambda img, msk, rng, r: aplicar_combinada(codigos, img, msk, rng, r))
    return (codigo, construir_familia(codigo)[1])

def main():
    ap = argparse.ArgumentParser(description='Genera familias de aumento R2 con cribado KNN corregido (§3.2)')
    ap.add_argument('--familia', default=None, help='Código de familia {I,HU,AN,R,RO,E,MO,RI} (o --combinar para COMB)')
    ap.add_argument('--combinar', default=None, help='Ej. R,I → genera COMB = familia1 >> familia2')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='auto', help="auto | cpu | 0 | 1  (si ollama está cargado usar 'cpu')")
    ap.add_argument('--smoke-target', type=int, default=SMOKE_TARGET)
    ap.add_argument('--fisher', type=int, default=2, choices=[0, 1, 2], help='ponderado de Fisher de la distancia KNN (0=ninguno, 1=w, 2=w^2)')
    ap.add_argument('--max-copias', type=int, default=MAX_COPIES_PER_NODE)
    ap.add_argument('--solo-clases', default='', help='ej. 4 o 4,5 (piloto)')
    ap.add_argument('--smoke', action='store_true', help='modos pequeño: ≤10 parches, salida en smoke/')
    ap.add_argument('--data-root', default=LIDC_ROOT)
    ap.add_argument('--stage1-ckpt', default=STAGE1_CKPT)
    ap.add_argument('--cache', default=BN_CACHE_NOAUG, help='caché de los 1146 originales para el índice KNN (bn_cache_noaug)')
    ap.add_argument('--orig-manifest', default=ORIG_MAN)
    ap.add_argument('--out-prefix', default=None, help='prefijo del manifiesto (default <codigo>)')
    ap.add_argument('--pliegue', type=int, required=True, choices=[0, 1, 2, 3, 4], help='[Claude R3] pliegue excluido del indice, de las fuentes y del objetivo')
    args = ap.parse_args()
    if args.combinar:
        codigo_tag = 'COMB_' + '_'.join((c.strip() for c in args.combinar.split(','))).upper() + f'_F{args.pliegue}'
    elif args.familia:
        codigo_tag = args.familia + f'_F{args.pliegue}'
    else:
        ap.error('necesita --familia {I,HU,AN,R,RO,E,MO,RI} o --combinar F1,F2')
    fam_name, apply_fn = pick_family(args.familia, args.combinar)
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == 'auto':
        dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    elif args.device == 'cpu':
        dev = torch.device('cpu')
    else:
        dev = torch.device(f'cuda:{args.device}')
    print(f'  familia        : {fam_name}  (tag {codigo_tag})', flush=True)
    print(f'  seed           : {args.seed}    device: {dev}    smoke: {args.smoke}', flush=True)
    split_dir = os.path.join(args.data_root, 'train')
    if args.smoke:
        base_out = os.path.join(REV, 'smoke')
        out_img = os.path.join(base_out, f'aug_R2_{codigo_tag}', 'nodule_patches')
        out_msk = os.path.join(base_out, f'aug_R2_{codigo_tag}', 'nodule_patch_masks')
        man_dir = base_out
        target = args.smoke_target
    else:
        base_out = split_dir
        out_img = os.path.join(split_dir, f'aug_R3_{codigo_tag}', 'nodule_patches')
        out_msk = os.path.join(split_dir, f'aug_R3_{codigo_tag}', 'nodule_patch_masks')
        man_dir = os.path.join(REV, 'manifests')
        target = TARGET_PER_CLASS
    man_path = os.path.join(man_dir, f'patch_manifest_{args.out_prefix or codigo_tag}.csv')
    report_path = os.path.join(REV, 'smoke' if args.smoke else 'reports', f'generation_report_{args.out_prefix or codigo_tag}.csv')
    if not args.smoke:
        for p in (os.path.dirname(out_img), man_path, report_path):
            if os.path.exists(p):
                sys.exit(f'ABORTO: ya existe {p}')
    for d in (out_img, out_msk, man_dir, os.path.dirname(report_path)):
        os.makedirs(d, exist_ok=True)
    print('[1] Cargando encoder Stage1 ...', flush=True)
    model = load_encoder(args.stage1_ckpt, dev)
    print(f'[2] Construyendo índice KNN desde {args.cache} ...', flush=True)
    mapa = pid2fold()
    knn, scaler, y_idx, pids_idx = build_knn_index(args.cache, args.fisher, args.pliegue, mapa)
    print(f'     índice: {len(y_idx)} originales | Ben={(y_idx == 0).sum()} Mal={(y_idx == 1).sum()} | pacientes={len(set(pids_idx.tolist()))} | K={KNN_K} thr={KNN_THR} paciente-disjunto', flush=True)
    df_all = pd.read_csv(args.orig_manifest)
    df_orig = df_all[df_all['malignancy_label'].isin(CLASSES)].reset_index(drop=True)
    n_c_todos = {c: int((df_orig['malignancy_label'] == c).sum()) for c in CLASSES}
    df_orig = df_orig[df_orig['patient_id'].astype(str).map(mapa) != args.pliegue].reset_index(drop=True)
    print(f'     fuentes restringidas al pliegue: {len(df_orig)} originales fuera del pliegue {args.pliegue}', flush=True)
    if not df_orig['image_path'].is_unique:
        dup = int((~df_orig['image_path'].is_unique).sum())
        print(f'     AVISO: {dup} image_path duplicados en originales (verif b/c/d lo atrapará)', flush=True)
    print(f'[3] Originales de entrenamiento (C1,C2,C4,C5): {len(df_orig)}', flush=True)
    for c in CLASSES:
        print(f"     C{c}: {(df_orig['malignancy_label'] == c).sum()}", flush=True)
    report_rows = []
    manifest_new = []
    t_global0 = time.time()
    base = df_all.copy()
    base['familia'] = ''
    base['aug_params'] = ''
    total_accepted = 0
    total_attempts = 0
    clases = [int(c) for c in args.solo_clases.split(',') if c.strip()] or CLASSES
    for clase in clases:
        cls_df = df_orig[df_orig['malignancy_label'] == clase].reset_index(drop=True)
        if args.smoke:
            existing = 0
        else:
            existing = len(cls_df)
            target = int(round(TARGET_PER_CLASS * existing / n_c_todos[clase]))
        need = max(0, target - existing)
        if need == 0:
            print(f'\n[C{clase}] ya hay {existing} ≥ {target} — sin copias', flush=True)
            continue
        target_label = cls_to_target_label(clase)
        copies = np.zeros(len(cls_df), dtype=int)
        consec = np.zeros(len(cls_df), dtype=int)
        active = list(range(len(cls_df)))
        ptr = 0
        saved = 0
        att = 0
        skipped40 = 0
        budget = need * MAX_CONSEC_REJECT
        t0 = time.time()
        print(f'\n[C{clase}] {existing} → objetivo {target} → genera {need}  (label={target_label}, cap/nód={MAX_COPIES_PER_NODE}, budget={budget})', flush=True)
        while saved < need and active and (att < budget):
            idx = active[ptr % len(active)]
            ptr += 1
            att += 1
            if copies[idx] >= args.max_copias or consec[idx] >= MAX_CONSEC_REJECT:
                if consec[idx] >= MAX_CONSEC_REJECT:
                    skipped40 += 1
                    r0 = cls_df.iloc[idx]
                    print(f"     · C{clase} nódulo {r0['nodule_id']} {r0['patient_id']}: 40 rechazos seguidos → salteado", flush=True)
                    report_rows.append({'clase': clase, 'patient_id': str(r0['patient_id']), 'nodule_id': str(r0['nodule_id']), 'intento': att, 'transformaciones': f'SKIP_40_rechazos', 'voto': -1, 'confianza': '', 'aceptada': False, 'idéntica': False, 'dice': '', 'motivo': '40_rechazos_seguidos'})
                active.remove(idx)
                continue
            row = cls_df.iloc[idx]
            img_path = os.path.join(split_dir, row['image_path'])
            msk_path = os.path.join(split_dir, row['label_path'])
            img_o, affine = load_nifti(img_path)
            msk_o, _ = load_nifti(msk_path)
            img_c, msk_c, params = apply_fn(img_o, msk_o, rng, att)
            if identical_copy(img_c, msk_c, img_o, msk_o):
                report_rows.append({'clase': clase, 'patient_id': str(row['patient_id']), 'nodule_id': str(row['nodule_id']), 'intento': att, 'transformaciones': params, 'voto': -1, 'confianza': '', 'aceptada': False, 'idéntica': True, 'dice': round(float(dice_mask(msk_c, msk_o)), 4), 'motivo': 'idéntica'})
                consec[idx] += 1
                total_attempts += 1
                continue
            feat = encode_feat(model, img_c, dev)
            pred, conf = knn_vote(feat, knn, scaler, y_idx, pids_idx, str(row['patient_id']))
            passed = pred == target_label and conf >= KNN_THR
            dn = dice_mask(msk_c, msk_o)
            report_rows.append({'clase': clase, 'patient_id': str(row['patient_id']), 'nodule_id': str(row['nodule_id']), 'intento': att, 'transformaciones': params, 'voto': pred, 'confianza': round(float(conf), 4), 'aceptada': passed, 'idéntica': False, 'dice': round(float(dn), 4), 'motivo': '' if passed else 'knn_rechazo'})
            total_attempts += 1
            if not passed:
                consec[idx] += 1
                continue
            tag = f"r3_{codigo_tag.lower()}_{str(row['patient_id']).replace('-', '')}_{row['nodule_id']}_{len(manifest_new):05d}"
            save_nifti(img_c, affine, os.path.join(out_img, f'{tag}.nii.gz'), np.float32)
            save_nifti(msk_c, affine, os.path.join(out_msk, f'{tag}.nii.gz'), np.uint8)
            manifest_new.append({'patient_id': str(row['patient_id']), 'nodule_id': tag, 'image_path': f'aug_R3_{codigo_tag}/nodule_patches/{tag}.nii.gz', 'label_path': f'aug_R3_{codigo_tag}/nodule_patch_masks/{tag}.nii.gz', 'malignancy_label': int(clase), 'patch_size_voxels': row['patch_size_voxels'], 'voxel_spacing_mm': row['voxel_spacing_mm'], 'centroid_in_patch': '[]', 'bbox_in_patch': '[]', 'num_radiologists': 0, 'volume_mm3': 0.0, 'diameter_mm': 0.0, 'is_negative': False, 'is_augmented': True, 'knn_validated': True, 'knn_conf': round(float(conf), 4), 'familia': fam_name, 'aug_params': params})
            copies[idx] += 1
            consec[idx] = 0
            saved += 1
            total_accepted += 1
            if saved % 5 == 0 or saved == need:
                print(f'     [C{clase}] {saved}/{need}  intentos={att}  ({time.time() - t0:.0f}s)', flush=True)
        elapsed = time.time() - t0
        status = 'OK' if saved == need else f'CUPO_NO_ALCANZADO ({saved}/{need})'
        print(f'  C{clase} {status}  intentos={att}  salteados40={skipped40}  t={elapsed:.0f}s', flush=True)
        if saved < need:
            cupo = os.path.join(REV, 'smoke' if args.smoke else 'reports', f'cupo_{codigo_tag}_c{clase}.txt')
            os.makedirs(os.path.dirname(cupo), exist_ok=True)
            with open(cupo, 'w') as f:
                f.write(f'CUPO_NO_ALCANZADO\nclase={clase}\nobjetivo={need}\ngeneradas={saved}\ntasa_aceptacion={saved}/{att}\nsalteados_por_40={skipped40}\n')
            report_rows.append({'clase': clase, 'patient_id': '', 'nodule_id': 'CUPO', 'intento': '', 'transformaciones': 'CUPO_NO_ALCANZADO', 'voto': '', 'confianza': '', 'aceptada': False, 'idéntica': False, 'dice': '', 'motivo': f'generadas={saved}/{need}'})
    cols = list(base.columns)
    for c in ['familia', 'aug_params']:
        if c not in cols:
            cols.append(c)
    df_out = base.reindex(columns=cols)
    if manifest_new:
        dfn = pd.DataFrame(manifest_new).reindex(columns=cols)
        for c in ['familia']:
            if c not in dfn.columns:
                dfn[c] = fam_name
        df_out = pd.concat([df_out, dfn], ignore_index=True)
    tmp = man_path + '.tmp'
    df_out.to_csv(tmp, index=False)
    os.replace(tmp, man_path)
    print(f'\n[5] Manifiesto → {man_path}  ({len(df_out)} filas: {len(base)} orig + {len(manifest_new)} copias)', flush=True)
    for c in CLASSES:
        n = (df_out['malignancy_label'] == c).sum()
        print(f'     C{c} total en el manifiesto (incluye originales del pliegue excluido) = {n}', flush=True)
    ben = int(df_out['malignancy_label'].isin([1, 2]).sum())
    mal = int(df_out['malignancy_label'].isin([4, 5]).sum())
    print(f'     benignos={ben}  malignos={mal}', flush=True)
    rep = pd.DataFrame(report_rows)
    rep.to_csv(report_path, index=False)
    acc = int(rep['aceptada'].astype(bool).sum()) if len(rep) else 0
    print(f'[6] Reporte → {report_path}  ({len(rep)} intentos, {acc} aceptadas)', flush=True)
    print(f'  TOTAL: {len(manifest_new)} copias en {time.time() - t_global0:.0f}s  (smoke={args.smoke})', flush=True)
if __name__ == '__main__':
    main()
