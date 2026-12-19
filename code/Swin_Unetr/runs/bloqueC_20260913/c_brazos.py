import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
_DIR = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, _DIR)
from sklearn.metrics import matthews_corrcoef
from split_utils import load_cache, cv_pool, official_folds, build_group_a_mask
from stats_paired import find_opt_thr, eval_metrics
OUT = os.path.join(_DIR, 'runs', 'bloqueC_20260913')
CACHE = {'1': 'runs/bn_cache_noaug', '2b': 'runs/bn_cache_noknn_suave', '3': 'runs/bn_cache', '2a': 'runs/bn_cache_noknn'}
MODELO = {'MHA': dict(estudio='MHA-4h', adapter='MHA', head='KAN'), 'NetVLAD': dict(estudio='NetVLAD-K4', adapter='NetVLAD', head='KAN')}

def pid2fold():
    C = load_cache(with_bn=False, cache_dir=os.path.join(_DIR, 'runs', 'bn_cache'))
    _, y, groups = cv_pool(C)
    m = {}
    for k, (_, vl) in enumerate(official_folds(y, groups)):
        for p in np.unique(groups[vl]):
            m[str(p)] = k
    return m

def folds_de(pids, mapa):
    falt = sorted({str(p) for p in pids} - set(mapa))
    if falt:
        raise RuntimeError(f'{len(falt)} pacientes sin pliegue asignado: {falt[:5]}')
    f = np.array([mapa[str(p)] for p in pids])
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(5)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=list(CACHE))
    ap.add_argument('--model', required=True, choices=list(MODELO))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n-seeds', type=int, default=10)
    a = ap.parse_args()
    import benchmark_pooling_methods as B
    from benchmark_pooling_methods import MHAAdapter, NetVLADAdapter, PoolingModel, make_classifier, train_fold_learnable
    B.FIXED.update(dict(max_epochs=200, patience=50, warmup=12, batch=64, clip=10.0, n_splits=5, seed=42))
    dev = torch.device(a.device)
    spec = MODELO[a.model]
    p = json.load(open(os.path.join(_DIR, 'runs', 'pooling_optuna', spec['estudio'], 'best.json')))['best_params']
    C = load_cache(with_bn=True, cache_dir=os.path.join(_DIR, CACHE[a.arm]))
    geo_dev, y_dev, groups = cv_pool(C)
    folds = folds_de(groups, pid2fold())
    bn_dev = torch.cat([C['bn_train'], C['bn_val']], 0)
    geo_t = torch.from_numpy(geo_dev).float()
    bn_te, geo_te = (C['bn_test'], torch.from_numpy(C['geo_test']).float())
    y_te = C['y_test']
    is_a = build_group_a_mask('test', C['pid_test'])
    nombre = f'brazo{a.arm}_{a.model}'
    print(f'== {nombre} · cache {CACHE[a.arm]} · CV n={len(y_dev)} (ben {int((y_dev == 0).sum())} mal {int((y_dev == 1).sum())}) · pacientes {len(set(map(str, groups)))} · test {len(y_te)} · grupo A {int(is_a.sum())}', flush=True)
    print(f'   tamanos de pliegue (val): {[len(v) for _, v in folds]}', flush=True)
    print(f"   hiperparametros {spec['estudio']}/best.json: {p}", flush=True)
    hc = dict(label='opt_KAN', head='KAN', neurons=int(p['neurons']), dropout_p=float(p['dropout_p']), lr=float(p['lr']), wd=float(p['wd']), grid_size=int(p['grid_size']), spline_order=int(p['spline_order']))
    mk = (lambda: MHAAdapter(heads=int(p['mha_heads']))) if spec['adapter'] == 'MHA' else lambda: NetVLADAdapter(K=int(p['vlad_k']))
    filas, probs, thrs_all, oofmcc = ([], [], [], [])
    for s in range(a.n_seeds):
        t0 = time.time()
        oof = np.zeros(len(y_dev))
        thrs, tps = ([], [])
        for fi, (tr, vl) in enumerate(folds):
            sf = s * 100 + fi
            torch.manual_seed(sf)
            np.random.seed(sf)
            torch.cuda.manual_seed_all(sf)
            ad = mk()
            clf = make_classifier(hc, ad.out_dim + 4, dev, seed=sf)
            mdl = PoolingModel(ad.to(dev), clf).to(dev)
            mdl = train_fold_learnable(mdl, bn_dev[tr].to(dev), geo_t[tr].to(dev), y_dev[tr], bn_dev[vl].to(dev), geo_t[vl].to(dev), y_dev[vl], hc, dev)
            mdl.eval()
            with torch.no_grad():
                pv = []
                for i in range(0, len(vl), 64):
                    ix = vl[i:i + 64]
                    pv.extend(torch.softmax(mdl(bn_dev[ix].float().to(dev), geo_t[ix].to(dev)), 1)[:, 1].cpu().numpy())
                q = []
                for i in range(0, len(bn_te), 64):
                    q.extend(torch.softmax(mdl(bn_te[i:i + 64].float().to(dev), geo_te[i:i + 64].to(dev)), 1)[:, 1].cpu().numpy())
            pv = np.asarray(pv, dtype=np.float64)
            oof[vl] = pv
            thrs.append(find_opt_thr(y_dev[vl], pv))
            tps.append(np.asarray(q, dtype=np.float64))
            del mdl, ad, clf
            torch.cuda.empty_cache()
        thr = float(np.mean(thrs))
        pt = np.mean(np.stack(tps), 0)
        mcc_oof = float(matthews_corrcoef(y_dev, (oof >= 0.5).astype(int)))
        probs.append(pt)
        thrs_all.append(thr)
        oofmcc.append(mcc_oof)
        for sub, m in [('grupo_A', is_a), ('test_completo', np.ones(len(y_te), bool))]:
            filas.append(dict(brazo=a.arm, modelo=a.model, metodo=nombre, seed=s, subset=sub, cv_mcc=mcc_oof, thr=thr, **eval_metrics(y_te[m], pt[m], thr)))
        print(f"    semilla {s:2d}  CV-MCC={mcc_oof:.4f} thr={thr:.3f}  test F1={filas[-1]['f1']:.4f}  grupoA F1={filas[-2]['f1']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(filas).to_csv(os.path.join(OUT, f'perseed_{nombre}.csv'), index=False, float_format='%.6f')
        np.savez(os.path.join(OUT, f'perseed_{nombre}.npz'), test_probs=np.stack(probs), thrs=np.array(thrs_all), oof_mcc=np.array(oofmcc), seeds=np.arange(len(probs)), y_te=y_te, is_group_a=is_a)
    print(f'LISTO {nombre}', flush=True)
if __name__ == '__main__':
    main()
