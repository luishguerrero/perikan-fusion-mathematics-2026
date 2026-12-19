import argparse, io, json, os, sys, time, zipfile
import numpy as np, pandas as pd, torch
from scipy import ndimage as ndi
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
CODE = os.path.join(SW, 'runs', 'revision_R2_20260916', 'code')
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
ap = argparse.ArgumentParser()
ap.add_argument('--device', default='0')
ap.add_argument('--workers', type=int, default=12)
ap.add_argument('--batch', type=int, default=4)
ap.add_argument('--verif-lidc', action='store_true')
ap.add_argument('--prueba', type=int, default=0, help='ensayo con los N primeros TAC ya bajados, salida en luna25/prep_prueba')
a = ap.parse_args()
LUNA = os.path.join(SW, 'datos_externos', 'LUNA25')
IMGS = os.path.join(LUNA, 'imagenes')
S20 = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5')
OUT = os.path.join(S20, 'luna25', 'prep_prueba' if a.prueba else 'prep')
CKPT = os.path.join(SW, 'runs', 'stage1_lr_6e-4_hd_0.5_no_last', 'best_model.pt')
P = 96
HALF = 2
W_COMP = 5.0
IMG_BLOQUES = ['img_mmean', 'img_msd', 'img_mpct', 'img_rmean', 'img_rsd', 'img_rpct']

def extract_nodule_patch(volume, centroid_voxel, patch_size=(96, 96, 96)):
    D, H, W = volume.shape
    pD, pH, pW = patch_size
    cz, cy, cx = centroid_voxel
    cl = lambda v, lo, hi: max(lo, min(v, hi))
    z0 = cl(cz - pD // 2, 0, max(D - pD, 0))
    y0 = cl(cy - pH // 2, 0, max(H - pH, 0))
    x0 = cl(cx - pW // 2, 0, max(W - pW, 0))
    patch = np.zeros(patch_size, dtype=np.float32)
    az1, ay1, ax1 = (min(z0 + pD, D), min(y0 + pH, H), min(x0 + pW, W))
    patch[:az1 - z0, :ay1 - y0, :ax1 - x0] = volume[z0:az1, y0:ay1, x0:ax1]
    return (patch, (z0, y0, x0))

def centro(m):
    idx = np.argwhere(m)
    if len(idx):
        cz, cy, cx = np.rint(idx.mean(0)).astype(int)
    else:
        cz = cy = cx = P // 2
    return (int(np.clip(cz, HALF, P - HALF - 1)), int(np.clip(cy, 0, P - 1)), int(np.clip(cx, 0, P - 1)))

def diametro(m, c, esp):
    if not m.any():
        return (np.nan, np.nan)
    lab, _ = ndi.label(m, np.ones((3, 3, 3), bool))
    l0 = lab[tuple(c)]
    d0 = 0.0
    if l0 == 0:
        dt, ind = ndi.distance_transform_edt(lab == 0, sampling=esp, return_indices=True)
        d0 = float(dt[tuple(c)])
        l0 = lab[tuple(ind[:, c[0], c[1], c[2]])]
        if d0 > W_COMP:
            return (np.nan, d0)
    v = float((lab == l0).sum()) * float(np.prod(esp))
    return (2.0 * (3.0 * v / (4.0 * np.pi)) ** (1.0 / 3.0), d0)

def por_serie(job):
    import SimpleITK as sitk
    uid, filas = job
    img = sitk.ReadImage(os.path.join(IMGS, f'{uid}.mha'))
    dir0 = np.array(img.GetDirection())
    img = sitk.DICOMOrient(img, 'LPS')
    assert np.allclose(img.GetDirection(), np.eye(3).ravel())
    vol = sitk.GetArrayFromImage(img)
    esp = np.array(img.GetSpacing()[::-1], float)
    org = np.array(img.GetOrigin()[::-1], float)
    zf = zipfile.ZipFile(os.path.join(LUNA, 'luna25_nodule_blocks.zip'))
    out = []
    for r in filas:
        ci = np.array(img.TransformPhysicalPointToContinuousIndex((r['CoordX'], r['CoordY'], r['CoordZ']))[::-1])
        c = tuple((int(np.floor(v)) for v in ci))
        dentro = all((0 <= c[i] < vol.shape[i] for i in range(3)))
        f = dict(NoduleID=r['NoduleID'], AnnotationID=r['AnnotationID'], PatientID=r['PatientID'], SeriesInstanceUID=uid, StudyDate=r['StudyDate'], esp_z=esp[0], esp_y=esp[1], esp_x=esp[2], forma=str(vol.shape), dir_identidad=bool(np.allclose(dir0, np.eye(3).ravel())), dentro=dentro)
        if not dentro:
            out.append((f, None))
            continue
        patch, o = extract_nodule_patch(vol.astype(np.float32), c)
        f.update(cz=c[0], cy=c[1], cx=c[2], oz=o[0], oy=o[1], ox=o[2], nz=c[0] - o[0], ny=c[1] - o[1], nx=c[2] - o[2], desplazado=bool((c[0] - o[0], c[1] - o[1], c[2] - o[2]) != (48, 48, 48)))
        b = np.load(io.BytesIO(zf.read(f"luna25_nodule_blocks/image/{r['AnnotationID']}.npy")))
        mb = np.load(io.BytesIO(zf.read(f"luna25_nodule_blocks/metadata/{r['AnnotationID']}.npy")), allow_pickle=True).item()
        bo = np.rint((np.asarray(mb['origin'], float) - org) / esp).astype(int)
        f.update(bloque_esp_igual=bool(np.allclose(mb['spacing'], esp, atol=0.0001)), bloque_off_z=bo[0], bloque_off_y=bo[1], bloque_off_x=bo[2], voxel_en_bloque=str((c[0] - bo[0], c[1] - bo[1], c[2] - bo[2])))
        lo = np.maximum(bo, 0)
        hi = np.minimum(bo + np.array(b.shape), vol.shape)
        if (hi > lo).all():
            v = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            bb = b[lo[0] - bo[0]:hi[0] - bo[0], lo[1] - bo[1]:hi[1] - bo[1], lo[2] - bo[2]:hi[2] - bo[2]]
            f.update(bloque_igual=bool((v == bb).all()), bloque_frac_solape=float(np.prod(hi - lo) / b.size))
        else:
            f.update(bloque_igual=False, bloque_frac_solape=0.0)
        out.append((f, np.rint(patch).astype(np.int16)))
    return out

def etapa1(device):
    from _cache_pliegue_r3 import Enc
    from config_train import TrainConfig
    cfg = TrainConfig()
    cfg.mal_classes = 2
    model = Enc(cfg).to(device)
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    sd = ck.get('model_state', ck.get('model_state_dict', ck))
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    nsd = {'s.' + k[len('swin_unetr.'):] if k.startswith('swin_unetr.') else k if k.startswith('s.') else f's.{k}': v for k, v in sd.items()}
    miss = model.load_state_dict(nsd, strict=False).missing_keys
    assert not miss, miss[:5]
    for p_ in model.parameters():
        p_.requires_grad = False
    return model.eval()

def normaliza(hu):
    from monai.transforms import ScaleIntensityRange
    T = ScaleIntensityRange(a_min=-1000.0, a_max=400.0, b_min=0.0, b_max=1.0, clip=True)
    return np.stack([np.asarray(T(h[None].astype(np.float32))) for h in hu]).astype(np.float32)

def pasa_etapa1(model, HU, ESP, device, sel_img):
    N = len(HU)
    PM = np.zeros((N, P, P, P), np.uint8)
    EXTRA = np.zeros((N, 12))
    MSG = np.zeros((N, 4328))
    IMG16 = np.zeros((N, P, P, P), np.float16)
    for i in range(0, N, a.batch):
        x = normaliza(np.asarray(HU[i:i + a.batch]))
        IMG16[i:i + len(x)] = x[:, 0].astype(np.float16)
        _, geo, msg, _, _, _, pk = model(torch.from_numpy(x).to(device), ESP[i:i + len(x)])
        pm = np.unpackbits(pk.numpy(), axis=1)[:, :P ** 3].reshape(-1, P, P, P)
        PM[i:i + len(x)] = pm
        MSG[i:i + len(x)] = msg.numpy()
        EXTRA[i:i + len(x)] = np.hstack([sel_img(dict(msg=msg.numpy())), geo.numpy().astype(np.float64)])
        if i % 400 == 0:
            print(f'  Etapa 1: {i}/{N}', flush=True)
    return (IMG16, PM, EXTRA, MSG)

def mtnet(HU, PM):
    X = np.zeros((len(HU), 6, P, P), np.int16)
    C = np.zeros((len(HU), 3), np.int64)
    for i in range(len(HU)):
        cm = centro(PM[i].astype(bool))
        X[i, :5] = np.rint(np.asarray(HU[i][cm[0] - HALF:cm[0] + HALF + 1])).astype(np.int16)
        X[i, 5] = PM[i][cm[0]].astype(np.int16)
        C[i] = cm
    return (X, C)

def main():
    import datos_pliegue_r3 as DP
    bl = json.load(open(os.path.join(DP.CACHE, 'orig', 'bloques.json')))
    sel_img = DP.selector(bl, IMG_BLOQUES)
    device = torch.device(f'cuda:{a.device}')
    torch.cuda.set_device(device)
    model = etapa1(device)
    if a.verif_lidc:
        import nibabel as nib
        from config_train import TrainConfig
        root = os.path.join(TrainConfig().data_root, 'test')
        rt = np.load(os.path.join(DP.CACHE, 'orig', 'test_ruta.npy'), allow_pickle=True).astype(str)
        man = pd.read_csv(os.path.join(root, 'manifests', 'patch_manifest.csv')).set_index('image_path')
        n = 48
        HU = np.stack([nib.load(os.path.join(root, r)).get_fdata().astype(np.float32) for r in rt[:n]])
        ESP = np.stack([np.array(json.loads(man.loc[r, 'voxel_spacing_mm']), float) for r in rt[:n]])
        IMG16, PM, EXTRA, _ = pasa_etapa1(model, HU, ESP, device, sel_img)
        par = os.path.join(S20, 'parches')
        ti = np.load(os.path.join(par, 'test_img.npy'), mmap_mode='r')[:n]
        tp = np.load(os.path.join(par, 'test_pm.npy'), mmap_mode='r')[:n]
        te = np.load(os.path.join(par, 'test_extra.npy'))[:n]
        sd = np.load(os.path.join(par, 'dev_extra.npy')).std(0)
        print(f'  verif LIDC ({n} parches de test): imagen float16 max|Δ| {np.abs(IMG16.astype(np.float32) - ti.astype(np.float32)).max():.2e} · vóxeles de máscara distintos {int((PM != tp).sum())} de {PM.size} · extra max|Δ|/d.e. columna {(np.abs(EXTRA - te) / sd).max():.2e}', flush=True)
        X, C = mtnet(HU, PM)
        pk = np.load(os.path.join(SW, 'runs', 'baselines', 'pred_masks', 'test_predmask.npz'))['packed'][:n]
        ref = np.load(os.path.join(SW, 'runs', 'sota', 'mtnet_cache', 'test_mtnet.i16.npy'), mmap_mode='r')[:n]
        rc = np.load(os.path.join(SW, 'runs', 'sota', 'slice_cache', 'test_centers_pred.npy'))[:n]
        print(f'  verif LIDC MT-Net: entrada idéntica a la caché del R4 en {int(sum(((X[i] == ref[i]).all() for i in range(n))))}/{n} · centro idéntico en {int((C == rc).all(1).sum())}/{n}', flush=True)
        return
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(os.path.join(OUT, 'PREP_LUNA25_LISTO')):
        sys.exit('ABORTO: ya preparado')
    lista = pd.read_csv(os.path.join(IMGS, 'lista_tac.csv'))
    assert lista['NoduleID'].is_unique and len(lista) == 3762
    if a.prueba:
        hay = [u for u in lista['SeriesInstanceUID'].unique() if os.path.exists(os.path.join(IMGS, f'{u}.mha'))][:a.prueba]
        lista = lista[lista['SeriesInstanceUID'].isin(hay)]
    lista = lista.sort_values(['PatientID', 'NoduleID']).reset_index(drop=True)
    jobs = [(u, g[['NoduleID', 'AnnotationID', 'PatientID', 'StudyDate', 'CoordX', 'CoordY', 'CoordZ']].to_dict('records')) for u, g in lista.groupby('SeriesInstanceUID', sort=False)]
    from multiprocessing import Pool
    t0 = time.time()
    filas, hu = ([], {})
    with Pool(a.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(por_serie, jobs, chunksize=2)):
            for f, h in res:
                filas.append(f)
                hu[f['NoduleID']] = h
            if (k + 1) % 200 == 0:
                print(f'  TAC {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
    F = pd.DataFrame(filas).set_index('NoduleID').loc[lista['NoduleID']].reset_index()
    ok = F['dentro'].values
    F.loc[~ok, 'motivo_exclusion'] = 'coordenada fuera del TAC'
    print(f"  {len(F)} nódulos · fuera del TAC {int((~ok).sum())} · desplazados en el borde {int(F['desplazado'].fillna(False).sum())} · bloque oficial idéntico {int(F['bloque_igual'].fillna(False).sum())}/{int(ok.sum())} · vóxel en el centro del bloque {int((F['voxel_en_bloque'] == str((32, 64, 64))).sum())} · dirección no identidad {int((~F['dir_identidad']).sum())}", flush=True)
    F = F[ok].reset_index(drop=True)
    N = len(F)
    HU = np.lib.format.open_memmap(os.path.join(OUT, 'hu.i16.npy'), mode='w+', dtype=np.int16, shape=(N, P, P, P))
    for i, nid in enumerate(F['NoduleID']):
        HU[i] = hu.pop(nid)
    HU.flush()
    del hu
    ESP = F[['esp_z', 'esp_y', 'esp_x']].values.astype(float)
    IMG16, PM, EXTRA, MSG = pasa_etapa1(model, HU, ESP, device, sel_img)
    X, C = mtnet(HU, PM)
    DI = np.zeros(N)
    D0 = np.zeros(N)
    for i in range(N):
        DI[i], D0[i] = diametro(PM[i].astype(bool), tuple((int(F.at[i, c_]) for c_ in ('nz', 'ny', 'nx'))), ESP[i])
    F['diam_etapa1'] = DI
    F['dist_comp_mm'] = D0
    F['mascara_vacia'] = PM.reshape(N, -1).sum(1) == 0
    print(f"  Etapa 1: máscara vacía {int(F['mascara_vacia'].sum())} · sin diámetro {int(np.isnan(DI).sum())} · vóxel fuera de la componente {int((D0 > 0).sum())}", flush=True)
    for nm, v in (('img.f16', IMG16), ('pm.u8', PM), ('extra', EXTRA), ('msg', MSG), ('mt.i16', X), ('mt_cen', C), ('diam', DI)):
        np.save(os.path.join(OUT, f'{nm}.npy'), v)
    F.to_csv(os.path.join(OUT, 'filas.csv'), index=False)
    n_excl = len(lista) - N
    bl_ok = bool(F.loc[F['bloque_frac_solape'] > 0, 'bloque_igual'].all())
    marca = 'PREP_LUNA25_LISTO' if bl_ok and n_excl <= 0.01 * len(lista) else 'PREP_LUNA25_REVISAR'
    open(os.path.join(OUT, marca), 'w').write(f"{N} nódulos · excluidos {n_excl} · bloques idénticos {bl_ok} · {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
    print(f'{marca} ({(time.time() - t0) / 60:.0f} min)', flush=True)
    if marca != 'PREP_LUNA25_LISTO':
        sys.exit(1)
if __name__ == '__main__':
    main()
