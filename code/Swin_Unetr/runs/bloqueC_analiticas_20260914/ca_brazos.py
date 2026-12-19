import argparse, copy, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
_DIR = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, _DIR)
sys.path.insert(0, os.path.join(_DIR, 'runs', 'bloqueC_20260913'))
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import StandardScaler
from split_utils import load_cache, cv_pool, build_group_a_mask
from stats_paired import find_opt_thr, eval_metrics
from c_brazos import pid2fold, folds_de, CACHE
OUT = os.path.join(_DIR, 'runs', 'bloqueC_analiticas_20260914')
POOL = os.path.join(_DIR, 'runs', 'pooling_optuna')
CELDAS = {'GeM-p3_MLP': 765, 'DWT-LLL_MLP': 576, 'SoftPool_MLP': 339, 'GAP_MLP': 336, 'FCM-K2_MLP': 938, 'Moments-3_KAN': 913, 'Flatten_KAN': 834}

def adapter_de(metodo, p):
    import benchmark_pooling_methods as B
    if metodo == 'GAP':
        return (B.GAPAdapter(), False)
    if metodo == 'Flatten':
        return (B.FlattenAdapter(), False)
    if metodo == 'SoftPool':
        return (B.SoftPoolAdapter(), False)
    if metodo == 'Moments-3':
        return (B.Moments3Adapter(), False)
    if metodo == 'DWT-LLL':
        return (B.DWT_LLLAdapter(), False)
    if metodo == 'GeM-p3':
        return (B.GeMAdapter(p=float(p['gem_p'])), False)
    if metodo == 'FCM-K2':
        return (B.FCMAdapter(K=int(p['fcm_k']), m=float(p['fcm_m'])), True)
    raise ValueError(metodo)

def head_de(p, head):
    cfg = dict(label=f'opt_{head}', head=head, neurons=int(p['neurons']), dropout_p=float(p['dropout_p']), lr=float(p['lr']), wd=float(p['wd']), grid_size=1, spline_order=3, activation='relu')
    if head == 'KAN':
        cfg['grid_size'] = int(p['grid_size'])
        cfg['spline_order'] = int(p['spline_order'])
    else:
        cfg['activation'] = p['activation']
    return cfg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['1', '2b', '3'])
    ap.add_argument('--celda', required=True, choices=list(CELDAS))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n-seeds', type=int, default=10)
    ap.add_argument('--seed-mode', default='protocolo', choices=['protocolo', 'busqueda'])
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    import benchmark_pooling_methods as B
    B.FIXED.update(dict(max_epochs=200, patience=50, warmup=12, batch=64, clip=10.0, n_splits=5, seed=42))
    dev = torch.device(a.device)
    metodo, head = a.celda.rsplit('_', 1)
    bj = json.load(open(os.path.join(POOL, a.celda, 'best.json')))
    p = bj['best_params']
    T = pd.read_csv(os.path.join(POOL, a.celda, 'trials.csv'))
    ens = int(T.loc[T.value.idxmax(), 'number'])
    assert ens == CELDAS[a.celda], (a.celda, ens)
    hc = head_de(p, head)
    C = load_cache(with_bn=True, cache_dir=os.path.join(_DIR, CACHE[a.arm]))
    _, y_dev, groups = cv_pool(C)
    folds = folds_de(groups, pid2fold())
    bn_dev = torch.cat([C['bn_train'], C['bn_val']], 0)
    geo_dev = torch.from_numpy(np.vstack([C['geo_train'], C['geo_val']])).float()
    bn_te, geo_te = (C['bn_test'], torch.from_numpy(C['geo_test']).float())
    y_te = C['y_test']
    is_a = build_group_a_mask('test', C['pid_test'])
    nombre = f'brazo{a.arm}_{a.celda}{a.tag}'
    print(f'== {nombre} · cache {CACHE[a.arm]} · CV n={len(y_dev)} (ben {int((y_dev == 0).sum())} mal {int((y_dev == 1).sum())}) · test {len(y_te)} · grupo A {int(is_a.sum())} · ensayo #{ens} · seed-mode {a.seed_mode}', flush=True)
    print(f'   tamanos de pliegue (val): {[len(v) for _, v in folds]}', flush=True)
    print(f'   hiperparametros {a.celda}/best.json: {p}', flush=True)
    filas, probs, oofs, thrs_all, fthrs, oofmcc, tiempos = ([], [], [], [], [], [], [])
    t_celda = time.time()
    for s in range(a.n_seeds):
        t0 = time.time()
        oof = np.zeros(len(y_dev))
        thrs, tps = ([], [])
        for fi, (tr, vl) in enumerate(folds):
            sf = s * 100 + fi if a.seed_mode == 'protocolo' else 42 + fi
            torch.manual_seed(sf)
            np.random.seed(sf)
            torch.cuda.manual_seed_all(sf)
            adapter, needs_fit = adapter_de(metodo, p)
            adapter = copy.deepcopy(adapter)
            if needs_fit:
                adapter.fit(bn_dev[tr])
            feat_dim = getattr(adapter, 'out_dim', adapter.__class__.out_dim) + 4
            with torch.no_grad():
                X_tr_raw = torch.cat([adapter(bn_dev[tr]), geo_dev[tr]], 1).numpy()
                X_vl_raw = torch.cat([adapter(bn_dev[vl]), geo_dev[vl]], 1).numpy()
                X_te_raw = torch.cat([adapter(bn_te), geo_te], 1).numpy()
            sc = StandardScaler()
            cl = B.FIXED['clip']
            X_tr = torch.from_numpy(np.clip(sc.fit_transform(X_tr_raw), -cl, cl)).float()
            X_vl = torch.from_numpy(np.clip(sc.transform(X_vl_raw), -cl, cl)).float()
            X_te = torch.from_numpy(np.clip(sc.transform(X_te_raw), -cl, cl)).float()
            clf = B.make_classifier(hc, feat_dim, dev, seed=sf)
            clf = B.train_fold_analytical(clf, X_tr, torch.from_numpy(y_dev[tr]).long(), X_vl, torch.from_numpy(y_dev[vl]).long(), hc, dev, fi, nombre)
            clf.eval()
            with torch.no_grad():
                pv = torch.softmax(clf(X_vl.to(dev)), 1)[:, 1].cpu().numpy()
                q = torch.softmax(clf(X_te.to(dev)), 1)[:, 1].cpu().numpy()
            pv = np.asarray(pv, dtype=np.float64)
            oof[vl] = pv
            thrs.append(find_opt_thr(y_dev[vl], pv))
            tps.append(np.asarray(q, dtype=np.float64))
            del adapter, clf
            torch.cuda.empty_cache()
        thr = float(np.mean(thrs))
        pt = np.mean(np.stack(tps), 0)
        mcc_oof = float(matthews_corrcoef(y_dev, (oof >= 0.5).astype(int)))
        probs.append(pt)
        oofs.append(oof)
        thrs_all.append(thr)
        fthrs.append(thrs)
        oofmcc.append(mcc_oof)
        tiempos.append(time.time() - t0)
        for sub, m in [('grupo_A', is_a), ('test_completo', np.ones(len(y_te), bool))]:
            filas.append(dict(brazo=a.arm, celda=a.celda, ensayo=ens, metodo=nombre, seed=s, seed_mode=a.seed_mode, subset=sub, cv_mcc=mcc_oof, thr=thr, t_seg=tiempos[-1], **eval_metrics(y_te[m], pt[m], thr)))
        print(f"    semilla {s:2d}  CV-MCC={mcc_oof:.4f} thr={thr:.3f}  test F1={filas[-1]['f1']:.4f}  grupoA F1={filas[-2]['f1']:.4f}  ({tiempos[-1]:.0f}s)", flush=True)
        pd.DataFrame(filas).to_csv(os.path.join(OUT, f'perseed_{nombre}.csv'), index=False, float_format='%.6f')
        np.savez(os.path.join(OUT, f'perseed_{nombre}.npz'), test_probs=np.stack(probs), oof_probs=np.stack(oofs), y_oof=y_dev, thrs=np.array(thrs_all), fold_thrs=np.array(fthrs), oof_mcc=np.array(oofmcc), seeds=np.arange(len(probs)), t_seg=np.array(tiempos), y_te=y_te, is_group_a=is_a)
    print(f'LISTO {nombre} · {time.time() - t_celda:.0f}s total', flush=True)
if __name__ == '__main__':
    main()
