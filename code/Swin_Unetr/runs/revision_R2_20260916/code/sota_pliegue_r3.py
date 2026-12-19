import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
from sklearn.metrics import matthews_corrcoef
from stats_paired import find_opt_thr, eval_metrics
import datos_pliegue_r3 as DP
RUNS = os.path.join(SW, 'runs')
SOTA = os.path.join(RUNS, 'sota')
BASE = os.path.join(RUNS, 'baselines')
OUT = os.path.join(DP.S19, 'sota')
SC = os.path.join(DP.S19, 'sota_cache')
SEED = 42
N0 = 1146
ap = argparse.ArgumentParser()
ap.add_argument('--metodo', required=True, choices=['nodulex', 'mtnet', 'mehta', 'resnet', 'sklearn'])
ap.add_argument('--device', default='cuda:0')
ap.add_argument('--seeds', default='0,1,2,3,4,5,6,7,8,9')
ap.add_argument('--rf-jobs', type=int, default=8)
ap.add_argument('--sufijo', default='')
a = ap.parse_args()
SEEDS = [int(s) for s in a.seeds.split(',')]
os.makedirs(OUT, exist_ok=True)
dev, te, cop, folds, bl, is_a = DP.cargar(('geo', 'bn') if a.metodo == 'sklearn' else ('geo',))
y_dev = dev['y'].astype(int)
y_te = te['y'].astype(int)
y_cop = [c['y'].astype(int) for c in cop]
n_tr = dev['n_tr']
print(f'== {a.metodo} · dev originales={len(y_dev)} · copias por pliegue={[len(y) for y in y_cop]} · semillas {SEEDS}', flush=True)

def orig(arr_tr, arr_va):
    return np.concatenate([np.asarray(arr_tr[:N0]), np.asarray(arr_va)])

def comprueba_pids(pid_tr, pid_va, pid_te, nombre):
    ok = (np.asarray(pid_tr[:N0]).astype(str) == dev['pids'][:n_tr]).all() and (np.asarray(pid_va).astype(str) == dev['pids'][n_tr:]).all() and (np.asarray(pid_te).astype(str) == te['pids']).all()
    assert ok, f'{nombre}: orden de pacientes distinto del de los originales'

def guardar(nombre, res):
    np.savez(os.path.join(OUT, f'{nombre}{a.sufijo}.npz'), test_probs=np.stack([r['test'] for r in res]), oof_probs=np.stack([r['oof'] for r in res]), thrs=np.array([r['thr'] for r in res]), oof_mcc=np.array([r['oof_mcc'] for r in res]), seeds=np.array([r['seed'] for r in res]), y_te=y_te, y_dev=y_dev, is_group_a=is_a)
    r = res[-1]
    with open(os.path.join(OUT, 'sota.jsonl'), 'a') as f:
        f.write(json.dumps(dict(metodo=nombre, seed=r['seed'], oof_mcc=r['oof_mcc'], thr=r['thr'], test=eval_metrics(y_te, r['test'], r['thr']), grupo_A=eval_metrics(y_te[is_a], r['test'][is_a], r['thr'])), default=float) + '\n')
    print(f"    [{nombre}] semilla {r['seed']} OOF-MCC={r['oof_mcc']:.4f} test AUC={eval_metrics(y_te, r['test'], r['thr'])['auc']:.4f}", flush=True)

def cierre(oof, thrs, tps, s):
    return dict(oof=oof, test=np.mean(np.stack(tps), 0), thr=float(np.mean(thrs)), seed=s, oof_mcc=float(matthews_corrcoef(y_dev, (oof >= 0.5).astype(int))))

def imputador(A):
    med = np.nanmedian(A, axis=0)
    med = np.where(np.isnan(med), 0.0, med)

    def imp(Z):
        Z = np.array(Z, dtype=np.float64, copy=True)
        bad = np.isnan(Z)
        if bad.any():
            Z[bad] = np.take(med, np.where(bad)[1])
        return Z
    return imp

def rf(params, Xtr, ytr, Xvl, Xte, rs, n_jobs):
    from sklearn.ensemble import RandomForestClassifier
    imp = imputador(Xtr)
    clf = RandomForestClassifier(n_jobs=n_jobs, random_state=rs, **params).fit(imp(Xtr), ytr)
    return (clf.predict_proba(imp(Xvl))[:, 1], clf.predict_proba(imp(Xte))[:, 1])

def _b(v):
    return None if v in ('None', None) else v

def cast_rf(p):
    return dict(n_estimators=int(p['n_estimators']), max_depth=int(p['max_depth']) if _b(p['max_depth']) else None, min_samples_leaf=int(p['min_samples_leaf']), max_features=float(p['max_features']) if str(p['max_features']).replace('.', '').isdigit() else p['max_features'], class_weight=_b(p['class_weight']))

def radiomicas():
    f = {s: pd.read_csv(os.path.join(BASE, 'radiomics', f'{s}_radiomics.csv')) for s in ('train', 'val', 'test')}
    cols = [c for c in f['train'].columns if c not in ('patient_id', 'nodule_id', 'y')]
    comprueba_pids(f['train']['patient_id'].values, f['val']['patient_id'].values, f['test']['patient_id'].values, 'radiómicas')
    Rc = []
    for k in range(5):
        c = pd.read_csv(os.path.join(SC, f'F{k}', 'radiomics.csv'))
        assert (c['ruta'].astype(str).values == cop[k]['ruta']).all()
        Rc.append(c[cols].values.astype(np.float64))
    return (orig(f['train'][cols].values, f['val'][cols].values).astype(np.float64), f['test'][cols].values.astype(np.float64), Rc)

def run_nodulex():
    import torch, sota_nodulex as NX
    device = torch.device(a.device)
    L = lambda s, k: np.load(os.path.join(NX.CACHE_DIR, f'{s}_{k}.npy'))
    XD = torch.from_numpy(orig(np.load(os.path.join(NX.CACHE_DIR, 'train_5sl.i16.npy'), mmap_mode='r'), L('val', '5sl.i16'))).to(device)
    cD = torch.from_numpy(orig(L('train', 'centers'), L('val', 'centers')).astype(np.int64)).to(device)
    XT = torch.from_numpy(L('test', '5sl.i16')).to(device)
    cT = torch.from_numpy(L('test', 'centers').astype(np.int64)).to(device)
    cfg = json.load(open(os.path.join(SOTA, 'best_cfg_cnn47.json')))['cfg']
    rf_hp = {'SOTA_NoduleX_CNN47_RF': cast_rf(json.load(open(os.path.join(SOTA, 'best_hp_SOTA_NoduleX_CNN47_RF.json')))['params']), 'SOTA_NoduleX_CNN47_RF_fiel': dict(NX.RF_FIEL)}
    Rd, Rt, Rc = radiomicas()
    res = {k: [] for k in ['SOTA_NoduleX_CNN47'] + list(rf_hp)}
    for s in SEEDS:
        t0 = time.time()
        acc = {k: dict(oof=np.zeros(len(y_dev)), thrs=[], tps=[]) for k in res}
        for fi, (tr, vl) in enumerate(folds):
            Xc = torch.from_numpy(np.load(os.path.join(SC, f'F{fi}', 'nx.i16.npy'))).to(device)
            cc = torch.from_numpy(np.load(os.path.join(SC, f'F{fi}', 'nx_cen.npy')).astype(np.int64)).to(device)
            itr, ivl = (torch.from_numpy(tr).to(device), torch.from_numpy(vl).to(device))
            Xtr, ctr = (torch.cat([XD[itr], Xc]), torch.cat([cD[itr], cc]))
            ytr = np.concatenate([y_dev[tr], y_cop[fi]])
            model, bm, scale, eps = NX.train_one(cfg, Xtr, ctr, ytr, XD[ivl], cD[ivl], y_dev[vl], device, s * 100 + fi)
            p_vl, f_vl = NX.predict(model, XD[ivl], cD[ivl], cfg, scale, device, feats=True)
            _, f_tr = NX.predict(model, Xtr, ctr, cfg, scale, device, feats=True)
            p_te, f_te = NX.predict(model, XT, cT, cfg, scale, device, feats=True)
            A = acc['SOTA_NoduleX_CNN47']
            A['oof'][vl] = p_vl
            A['thrs'].append(find_opt_thr(y_dev[vl], p_vl))
            A['tps'].append(p_te)
            Rtr = np.vstack([Rd[tr], Rc[fi]])
            for nm, p in rf_hp.items():
                pv, pt = rf(p, np.hstack([f_tr, Rtr]), ytr, np.hstack([f_vl, Rd[vl]]), np.hstack([f_te, Rt]), SEED + s + fi, a.rf_jobs)
                B = acc[nm]
                B['oof'][vl] = pv
                B['thrs'].append(find_opt_thr(y_dev[vl], pv))
                B['tps'].append(pt)
            print(f'      s{s} fold{fi + 1}/5 val_MCC={bm:.4f} ep={eps} ({time.time() - t0:.0f}s)', flush=True)
            del model, Xc, cc, Xtr, ctr
            torch.cuda.empty_cache()
        for k in res:
            res[k].append(cierre(acc[k]['oof'], acc[k]['thrs'], acc[k]['tps'], s))
            guardar(k, res[k])

def run_mtnet():
    import torch, sota_mtnet as MT
    device = torch.device(a.device)
    Lc = lambda s: np.load(os.path.join(MT.CACHE_DIR, f'{s}_mtnet.i16.npy'), mmap_mode='r')
    Lk = lambda s: np.load(os.path.join(MT.SLICE_DIR, f'{s}_centers_pred.npy'))
    XD = torch.from_numpy(orig(Lc('train'), Lc('val'))).to(device)
    cD = torch.from_numpy(orig(Lk('train'), Lk('val')).astype(np.int64)).to(device)
    XT = torch.from_numpy(np.asarray(Lc('test'))).to(device)
    cT = torch.from_numpy(Lk('test').astype(np.int64)).to(device)
    cfg = json.load(open(os.path.join(SOTA, 'best_cfg_mtnet.json')))['cfg']
    res = []
    for s in SEEDS:
        t0 = time.time()
        oof = np.zeros(len(y_dev))
        thrs, tps = ([], [])
        for fi, (tr, vl) in enumerate(folds):
            Xc = torch.from_numpy(np.load(os.path.join(SC, f'F{fi}', 'mt.i16.npy'))).to(device)
            cc = torch.from_numpy(np.load(os.path.join(SC, f'F{fi}', 'mt_cen.npy')).astype(np.int64)).to(device)
            itr, ivl = (torch.from_numpy(tr).to(device), torch.from_numpy(vl).to(device))
            model, bm, eps = MT.train_one(cfg, torch.cat([XD[itr], Xc]), torch.cat([cD[itr], cc]), np.concatenate([y_dev[tr], y_cop[fi]]), XD[ivl], cD[ivl], y_dev[vl], device, s * 100 + fi)
            p_vl = MT.predict(model, XD[ivl], cD[ivl], cfg, device)
            oof[vl] = p_vl
            thrs.append(find_opt_thr(y_dev[vl], p_vl))
            tps.append(MT.predict(model, XT, cT, cfg, device))
            print(f'      s{s} fold{fi + 1}/5 val_MCC={bm:.4f} ep={eps} ({time.time() - t0:.0f}s)', flush=True)
            del model, Xc, cc
            torch.cuda.empty_cache()
        res.append(cierre(oof, thrs, tps, s))
        guardar('SOTA_MTNet_Classnet', res)

def mehta_copias(k, device, roi, margen=0.25):
    import torch, torch.nn.functional as F, sota_mehta as ME
    x = np.load(os.path.join(SC, f'F{k}', 'x.f16.npy'), mmap_mode='r')
    pm = np.unpackbits(np.load(os.path.join(DP.CACHE, f'F{k}', 'copias_predmask.npy')), axis=1).reshape(-1, 96, 96, 96).astype(bool)
    n = len(x)
    buf = torch.empty((n, 1) + ME.CNN_SHAPE, device=device)
    for i in range(n):
        lo, hi = (np.array([24, 24, 24]), np.array([72, 72, 72]))
        if roi == 'bbox':
            idx = np.argwhere(pm[i])
            if len(idx) >= 8:
                lo, hi = (idx.min(0), idx.max(0) + 1)
                ext = np.maximum((hi - lo) * margen, 2.0)
                lo = np.maximum(np.floor(lo - ext).astype(int), 0)
                hi = np.minimum(np.ceil(hi + ext).astype(int), 96)
        sub = torch.from_numpy(np.asarray(x[i, lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], dtype=np.float32))[None, None].to(device)
        buf[i] = F.interpolate(sub, size=ME.CNN_SHAPE, mode='trilinear', align_corners=False)[0]
    return buf

def run_mehta():
    import torch, sota_mehta as ME
    device = torch.device(a.device)
    hp = {c: json.load(open(os.path.join(SOTA, f'best_hp_{ME.NAME[c]}.json')))['params'] for c in ('C2_cnn', 'C2_rf', 'C3', 'C4', 'C5')}
    roi = hp['C2_cnn'].get('roi', 'bbox')
    lr, wd = (float(hp['C2_cnn']['lr']), float(hp['C2_cnn']['wd']))
    xs = ME.cargar_parches(device, roi=roi)
    XD = torch.cat([xs['train'][:N0], xs['val']])
    XT = xs['test']
    del xs
    f = {s: pd.read_csv(os.path.join(ME.BIO_DIR, f'{s}_bio.csv')) for s in ('train', 'val', 'test')}
    comprueba_pids(f['train']['patient_id'].values, f['val']['patient_id'].values, f['test']['patient_id'].values, 'biomarcadores')
    bio, vol = (list(ME.BIOMARCADORES), list(ME.VOLUMETRICAS))
    Bd, Bt = (orig(f['train'][bio].values, f['val'][bio].values), f['test'][bio].values)
    Vd, Vt = (orig(f['train'][vol].values, f['val'][vol].values), f['test'][vol].values)
    Bc, Vc = ([], [])
    for k in range(5):
        c = pd.read_csv(os.path.join(SC, f'F{k}', 'bio.csv'))
        assert (c['ruta'].astype(str).values == cop[k]['ruta']).all()
        Bc.append(c[bio].values)
        Vc.append(c[vol].values)
    rep = ME.rep
    extra = {'C2_rf': (None, None, None), 'C3': (rep(Bd, 8), rep(Bt, 8), [rep(b, 8) for b in Bc]), 'C4': (rep(Vd, 21), rep(Vt, 21), [rep(v, 21) for v in Vc]), 'C5': (np.hstack([rep(Bd, 8), rep(Vd, 21)]), np.hstack([rep(Bt, 8), rep(Vt, 21)]), [np.hstack([rep(b, 8), rep(v, 21)]) for b, v in zip(Bc, Vc)])}
    Xcop = [mehta_copias(k, device, roi) for k in range(5)]
    res = {ME.NAME[c]: [] for c in ('C2_cnn', 'C2_rf', 'C3', 'C4', 'C5')}
    for s in SEEDS:
        t0 = time.time()
        acc = {k: dict(oof=np.zeros(len(y_dev)), thrs=[], tps=[]) for k in res}
        for fi, (tr, vl) in enumerate(folds):
            itr, ivl = (torch.from_numpy(tr).to(device), torch.from_numpy(vl).to(device))
            Xtr = torch.cat([XD[itr], Xcop[fi]])
            ytr = np.concatenate([y_dev[tr], y_cop[fi]])
            model, bm, eps = ME.train_one(Xtr, ytr, XD[ivl], y_dev[vl], device, lr, wd, s * 100 + fi)
            p_vl, f_vl = ME.predict(model, XD[ivl], device, feats=True)
            _, f_tr = ME.predict(model, Xtr, device, feats=True)
            p_te, f_te = ME.predict(model, XT, device, feats=True)
            A = acc[ME.NAME['C2_cnn']]
            A['oof'][vl] = p_vl
            A['thrs'].append(find_opt_thr(y_dev[vl], p_vl))
            A['tps'].append(p_te)
            for c, (ed, et, ec) in extra.items():
                Xa = f_tr if ed is None else np.hstack([f_tr, np.vstack([ed[tr], ec[fi]])])
                Xv = f_vl if ed is None else np.hstack([f_vl, ed[vl]])
                Xt = f_te if et is None else np.hstack([f_te, et])
                pv, pt = rf(cast_rf(hp[c]), Xa, ytr, Xv, Xt, SEED + s + fi, a.rf_jobs)
                B = acc[ME.NAME[c]]
                B['oof'][vl] = pv
                B['thrs'].append(find_opt_thr(y_dev[vl], pv))
                B['tps'].append(pt)
            print(f'      s{s} fold{fi + 1}/5 val_MCC={bm:.4f} ep={eps} ({time.time() - t0:.0f}s)', flush=True)
            del model, Xtr
            torch.cuda.empty_cache()
        for k in res:
            res[k].append(cierre(acc[k]['oof'], acc[k]['thrs'], acc[k]['tps'], s))
            guardar(k, res[k])

def run_resnet():
    import torch, baseline_3dcnn as B3
    device = torch.device(a.device)
    hpb = json.load(open(os.path.join(BASE, 'B_cnn3d_resnet18_best_hp.json')))['params']
    lr, wd = (float(hpb['lr']), float(hpb['wd']))
    P = lambda s: np.load(os.path.join(B3.CACHE_DIR, f'{s}_x.f16.npy'), mmap_mode='r')
    Xtr0 = np.ascontiguousarray(P('train')[:N0])
    Xva = np.load(os.path.join(B3.CACHE_DIR, 'val_x.f16.npy'))
    Xte = np.load(os.path.join(B3.CACHE_DIR, 'test_x.f16.npy'))
    dev_index = [(0, i) for i in range(N0)] + [(1, i) for i in range(len(Xva))]
    ds_te = B3.PatchDS([Xtr0, Xva, Xte], [(2, i) for i in range(len(Xte))], y_te)
    res = []
    for s in SEEDS:
        t0 = time.time()
        oof = np.zeros(len(y_dev))
        thrs, tps = ([], [])
        seed = s * 100
        for fi, (tr, vl) in enumerate(folds):
            Xc = np.load(os.path.join(SC, f'F{fi}', 'x.f16.npy'))
            arrays = [Xtr0, Xva, Xte, Xc]
            ds_tr = B3.PatchDS(arrays, [dev_index[i] for i in tr] + [(3, j) for j in range(len(Xc))], np.concatenate([y_dev[tr], y_cop[fi]]))
            ds_vl = B3.PatchDS(arrays, [dev_index[i] for i in vl], y_dev[vl])
            model = B3.make_model(device, seed + fi)
            model, bm = B3.train_one(model, ds_tr, ds_vl, y_dev[vl], device, lr, wd, seed + fi)
            p_vl = B3.predict(model, ds_vl, device)
            oof[vl] = p_vl
            thrs.append(find_opt_thr(y_dev[vl], p_vl))
            tps.append(B3.predict(model, ds_te, device))
            print(f'      s{s} fold{fi + 1}/5 val_MCC={bm:.4f} ({time.time() - t0:.0f}s)', flush=True)
            del model, Xc, arrays, ds_tr, ds_vl
            torch.cuda.empty_cache()
        res.append(cierre(oof, thrs, tps, s))
        guardar('B_cnn3d_resnet18', res)

def run_sklearn():
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    hp = lambda n: json.load(open(os.path.join(BASE, f'eval_{n}.json')))['best_params']

    def gap772(d):
        return np.concatenate([d['bn'].astype(np.float32).mean(axis=(2, 3, 4)).astype(np.float64), d['geo'].astype(np.float64)], 1)
    esp = {}
    for p in (os.path.join(DP.LIDC, 'train', 'manifests', 'patch_manifest_originals_only.csv'), os.path.join(DP.LIDC, 'val', 'manifests', 'patch_manifest.csv'), os.path.join(DP.LIDC, 'test', 'manifests', 'patch_manifest.csv')) + tuple((os.path.join(DP.CACHE, f'F{k}', 'manifiesto_copias.csv') for k in range(5))):
        m = pd.read_csv(p)
        for r, v in zip(m['image_path'].astype(str), m['voxel_spacing_mm'].astype(str)):
            if v.startswith('[') and len(json.loads(v)) == 3:
                esp[r] = float(np.prod(json.loads(v)))

    def vol_mm3(d):
        return np.rint(d['geo'][:, 0].astype(np.float64) * 96.0 ** 3) * np.array([esp[str(r)] for r in d['ruta']])
    Rd, Rt, Rc = radiomicas()

    def maker(kind, params, escalar, log=False):

        def fp(Xtr, ytr, Xvl, Xte, sd):
            if log:
                Xtr, Xvl, Xte = (np.log1p(Xtr), np.log1p(Xvl), np.log1p(Xte))
            if escalar:
                sc = StandardScaler().fit(Xtr)
                Xtr, Xvl, Xte = (sc.transform(Xtr), sc.transform(Xvl), sc.transform(Xte))
            if kind == 'lr':
                clf = LogisticRegression(C=float(params['C']), class_weight=_b(params['class_weight']), max_iter=5000, random_state=sd)
            else:
                clf = RandomForestClassifier(**cast_rf(params), n_jobs=a.rf_jobs, random_state=sd)
            clf.fit(Xtr, ytr)
            return (clf.predict_proba(Xvl)[:, 1], clf.predict_proba(Xte)[:, 1])
        return fp

    def imputa(fp):

        def w(Xtr, ytr, Xvl, Xte, sd):
            imp = imputador(Xtr)
            return fp(imp(Xtr), ytr, imp(Xvl), imp(Xte), sd)
        return w
    pv = hp('T0-a2_LR_volumen_fisico')
    TR = [('T0-a_LR_solo_tamano', lambda d: d['geo'][:, [0]].astype(np.float64), maker('lr', hp('T0-a_LR_solo_tamano'), True)), ('T0-b_LR_geo4', lambda d: d['geo'].astype(np.float64), maker('lr', hp('T0-b_LR_geo4'), True)), ('T0-c_RF_geo4', lambda d: d['geo'].astype(np.float64), maker('rf', hp('T0-c_RF_geo4'), False)), ('C_linear_probe_GAP772', gap772, maker('lr', hp('C_linear_probe_GAP772'), True)), ('T0-a2_LR_volumen_fisico', lambda d: vol_mm3(d)[:, None], maker('lr', pv, True, log=str(pv.get('log')) in ('True', 'true', '1'))), ('A_radiomics_RF', None, imputa(maker('rf', hp('A_radiomics_RF'), False)))]
    for nombre, fx, fp in TR:
        if fx is None:
            Xd, Xt, Xc = (Rd, Rt, Rc)
        else:
            Xd, Xt, Xc = (fx(dev), fx(te), [fx(c) for c in cop])
        res = []
        t0 = time.time()
        nt = len(Xt)
        exs = []
        ex = nombre == 'T0-a_LR_solo_tamano' and os.path.exists(os.path.join(DP.CACHE, 'score3', 'LISTO'))
        if ex:
            gex = np.concatenate([np.load(os.path.join(DP.CACHE, 'score3', f's3{sp}_geo.npy')) for sp in ('train', 'val', 'test')])
            Xt = np.vstack([Xt, gex[:, [0]].astype(np.float64)])
        for s in SEEDS:
            oof = np.zeros(len(y_dev))
            thrs, tps, ep = ([], [], [])
            for fi, (tr, vl) in enumerate(folds):
                p_vl, p_te = fp(np.vstack([Xd[tr], Xc[fi]]), np.concatenate([y_dev[tr], y_cop[fi]]), Xd[vl], Xt, s * 100 + fi)
                oof[vl] = p_vl
                thrs.append(find_opt_thr(y_dev[vl], p_vl))
                tps.append(p_te[:nt])
                ep.append(p_te[nt:])
            res.append(cierre(oof, thrs, tps, s))
            guardar(nombre, res)
            exs.append(np.mean(ep, 0))
        if ex:
            np.save(os.path.join(OUT, f'{nombre}_score3.npy'), np.stack(exs))
        print(f'  {nombre}: {len(SEEDS)} semillas en {time.time() - t0:.0f}s', flush=True)
dict(nodulex=run_nodulex, mtnet=run_mtnet, mehta=run_mehta, resnet=run_resnet, sklearn=run_sklearn)[a.metodo]()
print('LISTO', a.metodo, flush=True)
