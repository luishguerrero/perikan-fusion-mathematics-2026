import argparse, copy, hashlib, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, torch
_DIR = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, _DIR)
sys.path.insert(0, os.path.join(_DIR, 'runs', 'bloqueC_20260913'))
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import StandardScaler
from split_utils import load_cache, cv_pool, build_group_a_mask
from stats_paired import find_opt_thr, eval_metrics
from c_brazos import pid2fold, folds_de
REV = os.path.join(_DIR, 'runs', 'revision_R2_20260916')
N_ORIG = 1146
OPS = ('GAP', 'Flatten', 'GeM-p3', 'SoftPool', 'MHA-4h', 'NetVLAD-K4')

def cache_de(arm):
    if arm == 'A':
        return os.path.join(_DIR, 'runs', 'bn_cache_noaug')
    if arm == 'P':
        return os.path.join(_DIR, 'runs', 'bn_cache')
    return os.path.join(_DIR, 'runs', f'bn_cache_R2_{arm}')

def adapter_de(op, p):
    import benchmark_pooling_methods as B
    if op == 'GAP':
        return B.GAPAdapter()
    if op == 'Flatten':
        return B.FlattenAdapter()
    if op == 'SoftPool':
        return B.SoftPoolAdapter()
    if op == 'GeM-p3':
        return B.GeMAdapter(p=float(p['gem_p']))
    raise ValueError(op)

def head_de(p, head):
    cfg = dict(label=f'opt_{head}', head=head, neurons=int(p['neurons']), dropout_p=float(p['dropout_p']), lr=float(p['lr']), wd=float(p['wd']), grid_size=1, spline_order=3, activation='relu')
    if head == 'KAN':
        cfg['grid_size'] = int(p['grid_size'])
        cfg['spline_order'] = int(p['spline_order'])
    else:
        cfg['activation'] = p.get('activation', 'relu')
    return cfg

def gap(bn):
    assert bn.ndim == 5 and bn.shape[1] == 768, bn.shape
    return bn.float().mean(dim=(2, 3, 4))

def comprobar_originales(C, solo_pids=False):
    ref = torch.load(os.path.join(_DIR, 'runs', 'bn_cache_noaug', 'train_bn.pt'), weights_only=False)
    d = float((gap(C['bn_train'][:N_ORIG]) - gap(ref)).abs().max())
    pids_ref = np.load(os.path.join(_DIR, 'runs', 'bn_cache_noaug', 'train_pids.npy'), allow_pickle=True)
    mismo_pid = (C['pid_train'][:N_ORIG].astype(str) == pids_ref.astype(str)).all()
    assert mismo_pid and (solo_pids or d < 0.001), f'las {N_ORIG} primeras filas de train no son los originales (max|ΔGAP|={d}, pids_ok={mismo_pid})'
    return d

def ya_hechas(path, clave):
    if not os.path.exists(path):
        return set()
    out = set()
    for ln in open(path):
        try:
            r = json.loads(ln)
            if r.get('clave') == clave:
                out.add(int(r['seed']))
        except Exception:
            pass
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--op', required=True, choices=OPS)
    ap.add_argument('--head', required=True, choices=['KAN', 'MLP'])
    ap.add_argument('--params-json', required=True, help='JSON inline o ruta a un .json con los hiperparámetros')
    ap.add_argument('--cand-id', default='', help='identificador del candidato (para el JSONL)')
    ap.add_argument('--seeds', default='0,1,2,3,4,5,6,7,8,9')
    ap.add_argument('--out-jsonl', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--verif-publicado', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    import benchmark_pooling_methods as B
    from benchmark_pooling_methods import MHAAdapter, PoolingModel, make_classifier, train_fold_learnable
    B.FIXED.update(dict(max_epochs=200, patience=50, warmup=12, batch=64, clip=10.0, n_splits=5, seed=42))
    if a.smoke:
        B.FIXED.update(dict(max_epochs=2, patience=1, warmup=1))
        a.seeds = a.seeds.split(',')[0]
        a.out_jsonl = os.path.join(REV, 'smoke', os.path.basename(a.out_jsonl))
    pj = a.params_json
    p = json.load(open(pj)) if os.path.exists(pj) else json.loads(pj)
    p = p.get('best_params', p)
    seeds = [int(s) for s in a.seeds.split(',') if s.strip()]
    clave = '|'.join([a.arm, a.op, a.head, a.cand_id, hashlib.md5(json.dumps(p, sort_keys=True).encode()).hexdigest()[:10], 'verif' if a.verif_publicado else 'prot', 'smoke' if a.smoke else 'full'])
    hechas = ya_hechas(a.out_jsonl, clave)
    pend = [s for s in seeds if s not in hechas]
    if not pend:
        print(f'SALTADO (ya en {a.out_jsonl}): {clave}', flush=True)
        return
    dev = torch.device(a.device if a.device.startswith(('cuda', 'cpu')) else f'cuda:{a.device}')
    hc = head_de(p, a.head)
    C = load_cache(with_bn=True, cache_dir=cache_de(a.arm))
    dgap = comprobar_originales(C, solo_pids=a.arm.startswith('ZOOM'))
    _, y_dev, groups = cv_pool(C)
    folds = folds_de(groups, pid2fold())
    n_tr = len(C['y_train'])
    es_orig = np.ones(len(y_dev), bool)
    es_orig[N_ORIG:n_tr] = False
    bn_dev = torch.cat([C['bn_train'], C['bn_val']], 0)
    geo_dev = torch.from_numpy(np.vstack([C['geo_train'], C['geo_val']])).float()
    bn_te, geo_te = (C['bn_test'], torch.from_numpy(C['geo_test']).float())
    y_te = C['y_test']
    is_a = build_group_a_mask('test', C['pid_test'])
    if a.smoke:
        folds = folds[:1]
    print(f'== {clave} · {os.path.basename(cache_de(a.arm))} · dev n={len(y_dev)} (originales {es_orig.sum()}, copias {(~es_orig).sum()}) · max|ΔGAP| orig={dgap:.2e} · semillas pendientes {pend}', flush=True)
    os.makedirs(os.path.dirname(a.out_jsonl), exist_ok=True)
    npz_dir = os.path.join(os.path.dirname(a.out_jsonl), 'npz')
    os.makedirs(npz_dir, exist_ok=True)
    for s in pend:
        t0 = time.time()
        oof = np.full(len(y_dev), np.nan)
        thrs, tps = ([], [])
        for fi, (tr, vl) in enumerate(folds):
            sf = 42 + fi if a.verif_publicado else s * 100 + fi
            torch.manual_seed(sf)
            np.random.seed(sf)
            torch.cuda.manual_seed_all(sf)
            if a.op in ('MHA-4h', 'NetVLAD-K4'):
                if a.op == 'MHA-4h':
                    ad = MHAAdapter(heads=int(p.get('mha_heads', 4)))
                else:
                    from adaptadores_r2 import NetVLADAdapter
                    ad = NetVLADAdapter(K=int(p.get('vlad_k', 4)))
                clf = make_classifier(hc, ad.out_dim + geo_dev.shape[1], dev, seed=sf)
                model = PoolingModel(ad.to(dev), clf).to(dev)
                model = train_fold_learnable(model, bn_dev[tr].to(dev), geo_dev[tr].to(dev), y_dev[tr], bn_dev[vl].to(dev), geo_dev[vl].to(dev), y_dev[vl], hc, dev)
                model.eval()
                pv, q = ([], [])
                with torch.no_grad():
                    for i in range(0, len(vl), 64):
                        ix = vl[i:i + 64]
                        pv.extend(torch.softmax(model(bn_dev[ix].float().to(dev), geo_dev[ix].to(dev)), 1)[:, 1].cpu().numpy())
                    for i in range(0, len(bn_te), 64):
                        q.extend(torch.softmax(model(bn_te[i:i + 64].float().to(dev), geo_te[i:i + 64].to(dev)), 1)[:, 1].cpu().numpy())
                del ad, clf, model
            else:
                adapter = copy.deepcopy(adapter_de(a.op, p))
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
                clf = make_classifier(hc, feat_dim, dev, seed=sf)
                clf = B.train_fold_analytical(clf, X_tr, torch.from_numpy(y_dev[tr]).long(), X_vl, torch.from_numpy(y_dev[vl]).long(), hc, dev, fi, clave)
                clf.eval()
                with torch.no_grad():
                    pv = torch.softmax(clf(X_vl.to(dev)), 1)[:, 1].cpu().numpy()
                    q = torch.softmax(clf(X_te.to(dev)), 1)[:, 1].cpu().numpy()
                del adapter, clf
            torch.cuda.empty_cache()
            pv = np.asarray(pv, dtype=np.float64)
            oof[vl] = pv
            m = np.ones(len(vl), bool) if a.verif_publicado else es_orig[vl]
            thrs.append(find_opt_thr(y_dev[vl][m], pv[m]))
            tps.append(np.asarray(q, dtype=np.float64))
        thr = float(np.mean(thrs))
        pt = np.mean(np.stack(tps), 0)
        punt = ~np.isnan(oof) & (np.ones(len(y_dev), bool) if a.verif_publicado else es_orig)
        mcc05 = float(matthews_corrcoef(y_dev[punt], (oof[punt] >= 0.5).astype(int)))
        mcct = float(matthews_corrcoef(y_dev[punt], (oof[punt] >= thr).astype(int)))
        fila = dict(clave=clave, arm=a.arm, op=a.op, head=a.head, cand_id=a.cand_id, params=p, seed=s, verif_publicado=a.verif_publicado, n_oof=int(punt.sum()), oof_mcc=mcc05, oof_mcc_thr=mcct, thr=thr, fold_thrs=thrs, t_seg=time.time() - t0, test=eval_metrics(y_te, pt, thr), grupo_A=eval_metrics(y_te[is_a], pt[is_a], thr))
        with open(a.out_jsonl, 'a') as f:
            f.write(json.dumps(fila, default=float) + '\n')
            f.flush()
        np.savez(os.path.join(npz_dir, f"{clave.replace('|', '__')}__s{s}.npz"), test_p=pt, oof_p=oof, es_orig=es_orig, y_dev=y_dev, y_te=y_te, is_group_a=is_a, thr=thr)
        print(f"    semilla {s}  OOF-MCC(orig)={mcc05:.4f}  thr={thr:.3f}  test F1={fila['test']['f1']:.4f}  grupoA F1={fila['grupo_A']['f1']:.4f}  ({fila['t_seg']:.0f}s)", flush=True)
if __name__ == '__main__':
    main()
