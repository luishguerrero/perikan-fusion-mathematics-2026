import argparse
import json
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import matthews_corrcoef
from split_utils import load_cache, cv_pool, official_folds, build_group_a_mask, env_provenance, SEED
from stats_paired import find_opt_thr, eval_metrics
OUT_DIR = os.path.join(_DIR, 'runs', 'semillas_principal')
BASE = os.path.join(_DIR, 'runs', 'baselines')
N_SEEDS = 10
SUBSETS = ('grupo_A', 'test_completo', 'grupo_B')

def hp(nombre):
    return json.load(open(os.path.join(BASE, f'eval_{nombre}.json')))['best_params']

def _b(v):
    return None if v in ('None', None) else v

def cv_una_semilla(fit_predict, X_dev, y_dev, folds, X_te, seed):
    oof = np.zeros(len(y_dev))
    thrs, tps = ([], [])
    for fi, (tr, vl) in enumerate(folds):
        p_vl, p_te = fit_predict(X_dev[tr], y_dev[tr], X_dev[vl], X_te, seed * 100 + fi)
        oof[vl] = p_vl
        thrs.append(find_opt_thr(y_dev[vl], p_vl))
        tps.append(p_te)
    return dict(oof_probs=oof, fold_thrs=thrs, thr=float(np.mean(thrs)), test_probs=np.mean(np.stack(tps), axis=0), oof_mcc=float(matthews_corrcoef(y_dev, (oof >= 0.5).astype(int))))

def sk_maker(kind, params, escalar):

    def fit_predict(Xtr, ytr, Xvl, Xte, s):
        if escalar:
            sc = StandardScaler().fit(Xtr)
            Xtr, Xvl, Xte = (sc.transform(Xtr), sc.transform(Xvl), sc.transform(Xte))
        if kind == 'lr':
            clf = LogisticRegression(C=float(params['C']), class_weight=_b(params['class_weight']), max_iter=5000, random_state=s)
        else:
            clf = RandomForestClassifier(n_estimators=int(params['n_estimators']), max_depth=int(params['max_depth']) if _b(params['max_depth']) else None, min_samples_leaf=int(params['min_samples_leaf']), max_features=float(params['max_features']) if str(params['max_features']).replace('.', '').isdigit() else params['max_features'], class_weight=_b(params['class_weight']), n_jobs=-1, random_state=s)
        clf.fit(Xtr, ytr)
        return (clf.predict_proba(Xvl)[:, 1], clf.predict_proba(Xte)[:, 1])
    return fit_predict

def corrida_torch(nombre, C, params, usar_geo, device, n_seeds, folds, y_dev, groups):
    import torch
    import benchmark_pooling_methods as B
    from benchmark_pooling_methods import MHAAdapter, PoolingModel, make_classifier, train_fold_learnable
    B.FIXED.update(dict(max_epochs=200, patience=50, warmup=12, batch=64, clip=10.0, n_splits=5, seed=42))
    dev = torch.device(device)
    bn_dev = torch.cat([C['bn_train'], C['bn_val']], 0)
    bn_te = C['bn_test']
    if usar_geo:
        geo_dev = torch.from_numpy(np.vstack([C['geo_train'], C['geo_val']])).float()
        geo_te = torch.from_numpy(C['geo_test']).float()
    else:
        geo_dev = torch.zeros(len(bn_dev), 0)
        geo_te = torch.zeros(len(bn_te), 0)
    head_cfg = dict(label='opt_KAN', head='KAN', neurons=int(params['neurons']), dropout_p=float(params['dropout_p']), lr=float(params['lr']), wd=float(params['wd']), grid_size=int(params['grid_size']), spline_order=int(params['spline_order']))
    res = []
    for s in range(n_seeds):
        t0 = time.time()
        oof = np.zeros(len(y_dev))
        thrs, tps = ([], [])
        for fi, (tr, vl) in enumerate(folds):
            sf = s * 100 + fi
            torch.manual_seed(sf)
            np.random.seed(sf)
            torch.cuda.manual_seed_all(sf)
            ad = MHAAdapter(heads=int(params['mha_heads']))
            clf = make_classifier(head_cfg, ad.out_dim + geo_dev.shape[1], dev, seed=sf)
            model = PoolingModel(ad.to(dev), clf).to(dev)
            model = train_fold_learnable(model, bn_dev[tr].to(dev), geo_dev[tr].float().to(dev), y_dev[tr], bn_dev[vl].to(dev), geo_dev[vl].float().to(dev), y_dev[vl], head_cfg, dev)
            model.eval()
            with torch.no_grad():
                pv = []
                for i in range(0, len(vl), 64):
                    ix = vl[i:i + 64]
                    pv.extend(torch.softmax(model(bn_dev[ix].float().to(dev), geo_dev[ix].float().to(dev)), 1)[:, 1].cpu().numpy())
                pt = []
                for i in range(0, len(bn_te), 64):
                    nb = len(bn_te[i:i + 64])
                    pt.extend(torch.softmax(model(bn_te[i:i + 64].float().to(dev), geo_te[i:i + 64].float().to(dev)), 1)[:, 1].cpu().numpy())
            pv = np.asarray(pv, dtype=np.float64)
            oof[vl] = pv
            thrs.append(find_opt_thr(y_dev[vl], pv))
            tps.append(np.asarray(pt, dtype=np.float64))
            del ad, clf, model
            torch.cuda.empty_cache()
        r = dict(oof_probs=oof, fold_thrs=thrs, thr=float(np.mean(thrs)), test_probs=np.mean(np.stack(tps), axis=0), oof_mcc=float(matthews_corrcoef(y_dev, (oof >= 0.5).astype(int))))
        res.append(r)
        print(f"    [{nombre}] semilla {s:2d}  CV-MCC={r['oof_mcc']:.4f}  thr={r['thr']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    return res

def cargar_radiomics():
    f = {s: pd.read_csv(os.path.join(BASE, 'radiomics', f'{s}_radiomics.csv')) for s in ('train', 'val', 'test')}
    cols = [c for c in f['train'].columns if c not in ('patient_id', 'nodule_id', 'y')]
    Xd = np.vstack([f['train'][cols].values, f['val'][cols].values])
    Xt = f['test'][cols].values
    return (Xd, Xt)

def imputa_por_fold(fit_predict):

    def wrapped(Xtr, ytr, Xvl, Xte, s):
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isnan(med), 0.0, med)

        def imp(A):
            A = A.copy()
            bad = np.isnan(A)
            if bad.any():
                A[bad] = np.take(med, np.where(bad)[1])
            return A
        return fit_predict(imp(Xtr), ytr, imp(Xvl), imp(Xte), s)
    return wrapped

def gap772(bn, geo):
    return np.concatenate([bn.float().mean(dim=(2, 3, 4)).numpy().astype(np.float64), geo], axis=1)

def guardar(nombre, res, y_te, is_a, C, y_dev, seeds=None, sufijo=''):
    os.makedirs(OUT_DIR, exist_ok=True)
    if seeds is None:
        seeds = list(range(len(res)))
    np.savez(os.path.join(OUT_DIR, f'perseed_{nombre}{sufijo}.npz'), test_probs=np.stack([r['test_probs'] for r in res]), thrs=np.array([r['thr'] for r in res]), oof_mcc=np.array([r['oof_mcc'] for r in res]), seeds=np.array(seeds), y_te=y_te, is_group_a=is_a)
    filas = []
    masks = {'grupo_A': is_a, 'test_completo': np.ones(len(y_te), bool), 'grupo_B': ~is_a}
    for s, r in zip(seeds, res):
        for sub, m in masks.items():
            filas.append(dict(metodo=nombre, seed=s, subset=sub, cv_mcc=r['oof_mcc'], thr=r['thr'], **eval_metrics(y_te[m], r['test_probs'][m], r['thr'])))
    pd.DataFrame(filas).to_csv(os.path.join(OUT_DIR, f'perseed_{nombre}{sufijo}.csv'), index=False, float_format='%.6f')
    d = pd.DataFrame(filas)
    ga = d[d.subset == 'grupo_A']
    print(f"  -> {nombre}: grupo_A F1={ga['f1'].mean():.4f}±{ga['f1'].std(ddof=1):.4f}  CV-MCC={d['cv_mcc'].mean():.4f}±{d['cv_mcc'].std(ddof=1):.4f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metodo', required=False, default='sklearn')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n-seeds', type=int, default=N_SEEDS)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--collect', action='store_true')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.collect:
        collect()
        return
    prov = env_provenance()
    print('=' * 84)
    print(f'TAREA 1 — {args.n_seeds} semillas bajo el PROTOCOLO PRINCIPAL')
    print(f"  metodo={args.metodo}  inicio={prov['started_at']}")
    print('  folds FIJOS; solo varía la semilla de entrenamiento')
    print('=' * 84, flush=True)
    necesita_bn = args.metodo in ('MHA-4h+KAN_final', 'T0bis_solo_latente', 'sklearn')
    C = load_cache(with_bn=necesita_bn)
    geo_dev, y_dev, groups = cv_pool(C)
    folds = official_folds(y_dev, groups)
    y_te = C['y_test']
    is_a = build_group_a_mask('test', C['pid_test'])
    if args.metodo == 'MHA-4h+KAN_final':
        p = json.load(open(os.path.join(_DIR, 'runs', 'pooling_optuna', 'MHA-4h', 'best.json')))['best_params']
        res = corrida_torch(args.metodo, C, p, True, args.device, args.n_seeds, folds, y_dev, groups)
        guardar(args.metodo, res, y_te, is_a, C, y_dev)
    elif args.metodo == 'T0bis_solo_latente':
        p = hp('T0bis_solo_latente_MHA4h_KAN')
        res = corrida_torch(args.metodo, C, p, False, args.device, args.n_seeds, folds, y_dev, groups)
        guardar(args.metodo, res, y_te, is_a, C, y_dev)
    elif args.metodo == 'B_cnn3d_resnet18':
        import baseline_3dcnn as B3
        import torch
        xs = B3.load_patches(in_ram=True)
        hpb = json.load(open(os.path.join(BASE, 'B_cnn3d_resnet18_best_hp.json')))['params']
        seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
        suf = '' if args.seed_start == 0 and args.n_seeds >= N_SEEDS else f'_s{args.seed_start}'
        res = []
        for s in seeds:
            t0 = time.time()
            r = B3.run_cv(xs, C, float(hpb['lr']), float(hpb['wd']), torch.device(args.device), seed=s * 100)
            r['thr'] = r['thr_honesto']
            r['oof_mcc'] = float(matthews_corrcoef(y_dev, (r['oof_probs'] >= 0.5).astype(int)))
            res.append(r)
            print(f"    [B] semilla {s:2d} CV-MCC={r['oof_mcc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
            guardar(args.metodo, res, y_te, is_a, C, y_dev, seeds=seeds[:len(res)], sufijo=suf)
    else:
        Xrad_d, Xrad_t = cargar_radiomics()
        Xc_d = np.vstack([gap772(C['bn_train'], C['geo_train']), gap772(C['bn_val'], C['geo_val'])])
        Xc_t = gap772(C['bn_test'], C['geo_test'])
        geo_te = C['geo_test']
        TR = [('T0-a_LR_solo_tamano', geo_dev[:, [0]], geo_te[:, [0]], sk_maker('lr', hp('T0-a_LR_solo_tamano'), True)), ('T0-b_LR_geo4', geo_dev, geo_te, sk_maker('lr', hp('T0-b_LR_geo4'), True)), ('T0-c_RF_geo4', geo_dev, geo_te, sk_maker('rf', hp('T0-c_RF_geo4'), False)), ('C_linear_probe_GAP772', Xc_d, Xc_t, sk_maker('lr', hp('C_linear_probe_GAP772'), True)), ('A_radiomics_RF', Xrad_d, Xrad_t, imputa_por_fold(sk_maker('rf', hp('A_radiomics_RF'), False)))]
        for nombre, Xd, Xt, fp in TR:
            print(f'\n  ── {nombre} ──', flush=True)
            t0 = time.time()
            res = [cv_una_semilla(fp, Xd, y_dev, folds, Xt, s) for s in range(args.n_seeds)]
            print(f'    {args.n_seeds} semillas en {time.time() - t0:.0f}s')
            guardar(nombre, res, y_te, is_a, C, y_dev)

def collect():
    import glob, re
    from sklearn.metrics import f1_score
    REF = 'MHA-4h+KAN_final'
    csvs = [c for c in sorted(glob.glob(os.path.join(OUT_DIR, 'perseed_*.csv'))) if not c.endswith('perseed_principal_todos.csv')]
    if not csvs:
        raise SystemExit('No hay resultados que juntar.')
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    df.to_csv(os.path.join(OUT_DIR, 'perseed_principal_todos.csv'), index=False, float_format='%.6f')
    probs = {}
    for p in sorted(glob.glob(os.path.join(OUT_DIR, 'perseed_*.npz'))):
        nm = os.path.basename(p)[len('perseed_'):-len('.npz')]
        nm = re.sub('_s\\d+$', '', nm)
        z = np.load(p)
        P = z['test_probs'].astype(np.float64)
        T = z['thrs'].astype(np.float64)
        if nm in probs:
            probs[nm]['P'] = np.vstack([probs[nm]['P'], P])
            probs[nm]['T'] = np.concatenate([probs[nm]['T'], T])
        else:
            probs[nm] = dict(P=P, T=T, y=z['y_te'].astype(int), is_a=z['is_group_a'].astype(bool))
    lines = ['=' * 96, '  TAREA 1 — 10 semillas, PROTOCOLO PRINCIPAL (ensamble 5 folds + umbral calibrado)', '=' * 96]
    for sub in SUBSETS:
        d = df[df['subset'] == sub]
        if d.empty:
            continue
        lines.append(f'\n  [{sub}]')
        g = d.groupby('metodo')
        for m in sorted(g.groups, key=lambda m: -g.get_group(m)['f1'].mean()):
            x = g.get_group(m)
            lines.append(f"    {m:26s} F1={x['f1'].mean():.4f}±{x['f1'].std(ddof=1):.4f}  MCC={x['mcc'].mean():.4f}±{x['mcc'].std(ddof=1):.4f}  AUC={x['auc'].mean():.4f}±{x['auc'].std(ddof=1):.4f}  n={len(x)}")
    filas = []
    if REF in probs:
        y = probs[REF]['y']
        is_a = probs[REF]['is_a']
        masks = {'grupo_A': is_a, 'test_completo': np.ones(len(y), bool), 'grupo_B': ~is_a}
        rng_seed = SEED
        for sub in SUBSETS:
            m = masks[sub]
            ym = y[m]
            if len(set(ym.tolist())) < 2:
                continue
            lines.append(f'\n  [pareado test+semilla · {sub}]  n={int(m.sum())}')
            PA, TA = (probs[REF]['P'][:, m], probs[REF]['T'])
            for nm in sorted(probs):
                if nm == REF:
                    continue
                PB, TB = (probs[nm]['P'][:, m], probs[nm]['T'])
                rng = np.random.default_rng(rng_seed)
                N = len(ym)

                def f1s(yy, pp, tt):
                    return f1_score(yy, (pp >= tt).astype(int), average='macro')
                punto = np.mean([f1s(ym, PA[i], TA[i]) for i in range(len(TA))]) - np.mean([f1s(ym, PB[i], TB[i]) for i in range(len(TB))])
                dd = np.empty(5000)
                for b in range(5000):
                    ix = rng.integers(0, N, N)
                    ia, ib = (rng.integers(0, len(TA)), rng.integers(0, len(TB)))
                    dd[b] = f1s(ym[ix], PA[ia][ix], TA[ia]) - f1s(ym[ix], PB[ib][ix], TB[ib])
                lo, hi = np.percentile(dd, [2.5, 97.5])
                inc = bool(lo <= 0 <= hi)
                filas.append(dict(subset=sub, referencia=REF, metodo=nm, metrica='macro_f1', delta=punto, ci_low=lo, ci_high=hi, p_gt_zero=float((dd > 0).mean()), incluye_cero=inc, n_semillas_a=len(TA), n_semillas_b=len(TB)))
                lines.append(f"    {nm:26s} ΔF1={punto:+.4f} IC95%[{lo:+.4f}, {hi:+.4f}] P(Δ>0)={(dd > 0).mean():.3f}  {('n.s.' if inc else 'SIGNIF.')}")
    lines.append('=' * 96)
    txt = '\n'.join(lines)
    print(txt)
    with open(os.path.join(OUT_DIR, 'resumen_principal.txt'), 'w') as f:
        f.write(txt + '\n')
    if filas:
        pd.DataFrame(filas).to_csv(os.path.join(OUT_DIR, 'pareadas_principal.csv'), index=False, float_format='%.6f')
    print(f"\n  -> {os.path.join(OUT_DIR, 'perseed_principal_todos.csv')}")
if __name__ == '__main__':
    main()
