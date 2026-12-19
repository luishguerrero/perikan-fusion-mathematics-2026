import json
import os
import numpy as np
_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(_DIR, 'runs', 'baselines')
from split_utils import load_final_model_test_probs, env_provenance, SEED
from stats_paired import bootstrap_ci, compare_methods, assert_same_test, eval_metrics, N_BOOT_DEFAULT
SUBSETS_ORDEN = ('grupo_A', 'test_completo', 'grupo_B')
ETIQUETA_SUBSET = {'grupo_A': 'Grupo A — consenso por pluralidad (PRIMARIO)', 'test_completo': 'Test completo (secundario)', 'grupo_B': 'Grupo B — etiqueta por densidad gaussiana del diámetro (aparte, limitación)'}
REFERENCIAS = (('factorial', 'MHA-4h+KAN_factorial'), ('restart', 'MHA-4h+KAN_rearranque'))

def mascaras(is_group_a):
    is_group_a = np.asarray(is_group_a, dtype=bool)
    return {'grupo_A': is_group_a, 'test_completo': np.ones(len(is_group_a), dtype=bool), 'grupo_B': ~is_group_a}

def evaluar_y_guardar(nombre, test_probs, thr, y_te, is_group_a, descripcion='', cv_mcc=None, best_params=None, fold_thrs=None, oof_probs=None, oof_metrics=None, n_boot=N_BOOT_DEFAULT, seed=SEED, extra=None, out_dir=OUT_DIR, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    y_te = np.asarray(y_te).astype(int)
    test_probs = np.asarray(test_probs, dtype=np.float64)
    M = mascaras(is_group_a)
    prov = env_provenance()
    res = dict(nombre=nombre, descripcion=descripcion, provenance=prov, cv_mcc_oof=cv_mcc, best_params=best_params, fold_thrs=list(fold_thrs) if fold_thrs is not None else None, thr_honesto=float(thr), oof=oof_metrics, subconjuntos={}, pareado={})
    if extra:
        res.update(extra)
    if verbose:
        print(f'\n  ── evaluación de {nombre} ──')
    for s in SUBSETS_ORDEN:
        m = M[s]
        ci = bootstrap_ci(y_te[m], test_probs[m], thr, n_boot=n_boot, seed=seed)
        res['subconjuntos'][s] = ci
        if verbose:
            p = ci['point']
            print(f"    {s:14s} n={ci['n']:3d}  F1={p['f1']:.4f} IC95%[{ci['ci95']['f1'][0]:.4f}, {ci['ci95']['f1'][1]:.4f}]  MCC={p['mcc']:.4f}  AUC={p['auc']:.4f}")
    for src, tag in REFERENCIAS:
        ref = load_final_model_test_probs(src)
        assert_same_test(y_te, ref['y_te'], nombre, ref['name'])
        for s in SUBSETS_ORDEN:
            m = M[s]
            if len(set(y_te[m].tolist())) < 2:
                continue
            rows, det = compare_methods(y_te[m], ref['p_te'][m], ref['thr'], test_probs[m], thr, tag, nombre, n_boot=n_boot, seed=seed)
            for r in rows:
                r['subset'] = s
            res['pareado'][f'{tag}|{s}'] = dict(filas=rows, detalle=det)
            if verbose and s == 'grupo_A':
                bf = det['bootstrap_f1']
                print(f"    pareado[grupo_A] vs {tag}: ΔF1={bf['delta']:+.4f} IC95%[{bf['ci_low']:+.4f}, {bf['ci_high']:+.4f}] P(Δ>0)={bf['p_gt_zero']:.3f} {('signif.' if not bf['includes_zero'] else 'NO signif.')}")
    path = os.path.join(out_dir, f'eval_{nombre}.json')
    if os.path.exists(path):
        from datetime import datetime
        os.rename(path, path.replace('.json', f'_{datetime.now():%Y%m%d_%H%M}.json'))
    with open(path, 'w') as f:
        json.dump(res, f, indent=2, default=str)
    if oof_probs is not None:
        np.savez(os.path.join(out_dir, f'probs_{nombre}.npz'), oof_probs=np.asarray(oof_probs), test_probs=test_probs, y_te=y_te, is_group_a=np.asarray(is_group_a, dtype=bool), thr_honesto=float(thr), fold_thrs=np.asarray(fold_thrs if fold_thrs is not None else []))
    if verbose:
        print(f'    -> {path}')
    return res

def evaluar_referencias(y_te, is_group_a, n_boot=N_BOOT_DEFAULT, seed=SEED, out_dir=OUT_DIR):
    salidas = {}
    for src, tag in REFERENCIAS:
        ref = load_final_model_test_probs(src)
        assert_same_test(y_te, ref['y_te'], 'cache', ref['name'])
        M = mascaras(is_group_a)
        prov = env_provenance()
        res = dict(nombre=tag, descripcion=ref['name'], provenance=prov, cv_mcc_oof=None, best_params=None, fold_thrs=ref['fold_thrs'], thr_honesto=ref['thr'], oof=None, subconjuntos={}, pareado={}, es_referencia=True)
        for s in SUBSETS_ORDEN:
            m = M[s]
            res['subconjuntos'][s] = bootstrap_ci(y_te[m], ref['p_te'][m], ref['thr'], n_boot=n_boot, seed=seed)
        path = os.path.join(out_dir, f'eval_{tag}.json')
        with open(path, 'w') as f:
            json.dump(res, f, indent=2, default=str)
        salidas[tag] = res
    return salidas
