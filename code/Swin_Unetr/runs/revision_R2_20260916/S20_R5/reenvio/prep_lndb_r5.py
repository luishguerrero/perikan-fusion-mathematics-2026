import os, sys, time
import numpy as np, pandas as pd, torch
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
A0 = sys.argv[1:]
sys.argv = [sys.argv[0], '--device', A0[A0.index('--device') + 1] if '--device' in A0 else '0', '--workers', '12', '--batch', '4']
src = open(os.path.join(SW, 'runs', 'revision_R2_20260916', 'code', 'prep_luna25_r5.py'), encoding='utf-8').read()
exec(compile(src.split('def main():')[0], 'prep_luna25_defs', 'exec'))
LN = os.path.join(SW, 'datos_externos', 'LNDb')
IMGS_L = os.path.join(LN, 'imagenes')
OUT = os.path.join(S20, 'lndb', 'prueba' if '--prueba' in A0 else 'prep')

def por_tac(job):
    import SimpleITK as sitk
    lid, filas = job
    f_ = os.path.join(IMGS_L, f'LNDb-{lid:04d}.mhd')
    if not os.path.exists(f_):
        return [(dict(NoduleID=r['NoduleID'], PatientID=lid, dentro=False, motivo='TC ausente'), None) for r in filas]
    img = sitk.ReadImage(f_)
    dir0 = np.array(img.GetDirection())
    img = sitk.DICOMOrient(img, 'LPS')
    dmat = np.array(img.GetDirection()).reshape(3, 3)
    ang = float(np.degrees(np.arccos(np.clip(np.diag(dmat).min(), -1, 1))))
    if np.diag(dmat).min() < 0.9:
        return [(dict(NoduleID=r['NoduleID'], PatientID=lid, dentro=False, motivo='orientación no alineada', angulo_grados=ang), None) for r in filas]
    vol = sitk.GetArrayFromImage(img)
    esp = np.array(img.GetSpacing()[::-1], float)
    out = []
    for r in filas:
        ci = np.array(img.TransformPhysicalPointToContinuousIndex((r['x'], r['y'], r['z']))[::-1])
        c = tuple((int(np.floor(v)) for v in ci))
        dentro = all((0 <= c[i] < vol.shape[i] for i in range(3)))
        f = dict(NoduleID=r['NoduleID'], LNDbID=lid, FindingID=r['FindingID'], PatientID=lid, esp_z=esp[0], esp_y=esp[1], esp_x=esp[2], forma=str(vol.shape), dir_identidad=bool(np.allclose(dir0, np.eye(3).ravel())), angulo_grados=ang, dentro=dentro, motivo='' if dentro else 'coordenada fuera de la TC')
        if not dentro:
            out.append((f, None))
            continue
        patch, o = extract_nodule_patch(vol.astype(np.float32), c)
        f.update(cz=c[0], cy=c[1], cx=c[2], oz=o[0], oy=o[1], ox=o[2], nz=c[0] - o[0], ny=c[1] - o[1], nx=c[2] - o[2], desplazado=bool((c[0] - o[0], c[1] - o[1], c[2] - o[2]) != (48, 48, 48)))
        out.append((f, np.rint(patch).astype(np.int16)))
    return out

def main_lndb():
    import datos_pliegue_r3 as DP
    bl = json.load(open(os.path.join(DP.CACHE, 'orig', 'bloques.json')))
    sel_img = DP.selector(bl, IMG_BLOQUES)
    device = torch.device(f'cuda:{a.device}')
    torch.cuda.set_device(device)
    model = etapa1(device)
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(os.path.join(OUT, 'PREP_LNDB_LISTO')):
        sys.exit('ABORTO: ya preparado')
    A = pd.read_csv(os.path.join(LN, 'allNods.csv'))
    esnod = A['Nodule'].astype(str).apply(lambda s: '1' in [t.strip() for t in s.split(',')])
    L = A[esnod & A['Malignancy'].notna() & (A['DiamEq_Rad'] >= 3)].copy()
    L['NoduleID'] = L['LNDbID'].astype(int).astype(str) + '_' + L['FindingID'].astype(int).astype(str)
    assert L['NoduleID'].is_unique
    if '--prueba' in A0:
        hay = sorted({int(f[5:9]) for f in os.listdir(IMGS_L) if f.endswith('.mhd')})[:int(A0[A0.index('--prueba') + 1])]
        L = L[L['LNDbID'].isin(hay)]
    L = L.sort_values(['LNDbID', 'FindingID']).reset_index(drop=True)
    jobs = [(int(lid), g[['NoduleID', 'FindingID', 'x', 'y', 'z']].to_dict('records')) for lid, g in L.groupby('LNDbID', sort=False)]
    from multiprocessing import Pool
    t0 = time.time()
    filas, hu = ([], {})
    with Pool(a.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(por_tac, jobs, chunksize=2)):
            for f, h in res:
                filas.append(f)
                hu[f['NoduleID']] = h
            if (k + 1) % 50 == 0:
                print(f'  TC {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
    F = pd.DataFrame(filas).set_index('NoduleID').loc[L['NoduleID']].reset_index()
    ok = F['dentro'].values.astype(bool)
    print(f"  {len(F)} nódulos en {len(jobs)} TC · excluidos {int((~ok).sum())} ({F.loc[~ok, 'motivo'].value_counts().to_dict()}) · desplazados en el borde {int(F['desplazado'].fillna(False).sum())} · dirección no identidad {int((~F['dir_identidad'].fillna(True).astype(bool)).sum())}", flush=True)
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
    n_excl = len(L) - N
    marca = 'PREP_LNDB_LISTO' if n_excl <= 0.05 * len(L) else 'PREP_LNDB_REVISAR'
    open(os.path.join(OUT, marca), 'w').write(f"{N} nódulos · excluidos {n_excl} · {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
    print(f'{marca} ({(time.time() - t0) / 60:.0f} min)', flush=True)
if __name__ == '__main__':
    main_lndb()
