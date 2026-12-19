import os, sys, json, glob
import numpy as np
import torch
from sklearn.metrics import f1_score
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
from benchmark_pooling_methods import GAPAdapter, FlattenAdapter, GeMAdapter, SoftPoolAdapter, Moments3Adapter, DWT_LLLAdapter, FCMAdapter, MHAAdapter, NetVLADAdapter, make_classifier
IN_DIR = os.path.join(_DIR, 'runs', 'pooling_optuna')
N_BOOT = 5000
SEED = 42
DEVICE = torch.device('cpu')
METHODS = ['GAP', 'Flatten', 'GeM-p3', 'SoftPool', 'Moments-3', 'DWT-LLL', 'FCM-K2', 'MHA-4h', 'NetVLAD-K4']
DIR_FOR = {('GAP', 'MLP'): 'GAP_MLP', ('GAP', 'KAN'): 'GAP_KAN', ('Flatten', 'MLP'): 'Flatten_MLP', ('Flatten', 'KAN'): 'Flatten_KAN', ('GeM-p3', 'MLP'): 'GeM-p3_MLP', ('GeM-p3', 'KAN'): 'GeM-p3_KAN', ('SoftPool', 'MLP'): 'SoftPool_MLP', ('SoftPool', 'KAN'): 'SoftPool_KAN', ('Moments-3', 'MLP'): 'Moments-3_MLP', ('Moments-3', 'KAN'): 'Moments-3_KAN', ('DWT-LLL', 'MLP'): 'DWT-LLL_MLP', ('DWT-LLL', 'KAN'): 'DWT-LLL_KAN', ('FCM-K2', 'MLP'): 'FCM-K2_MLP', ('FCM-K2', 'KAN'): 'FCM-K2_KAN', ('MHA-4h', 'MLP'): 'MHA-4h_MLP', ('MHA-4h', 'KAN'): 'MHA-4h', ('NetVLAD-K4', 'MLP'): 'NetVLAD-K4_MLP', ('NetVLAD-K4', 'KAN'): 'NetVLAD-K4'}
CONTROL = {'MHA-4h_KAN': 0.8908, 'NetVLAD-K4_KAN': 0.8831, 'GeM-p3_MLP': 0.7861, 'GAP_MLP': 0.7532, 'Moments-3_KAN': 0.7178, 'Flatten_KAN': 0.6591, 'Flatten_MLP': 0.6477}

def make_adapter(method, p):
    if method == 'GAP':
        return GAPAdapter()
    if method == 'Flatten':
        return FlattenAdapter()
    if method == 'GeM-p3':
        return GeMAdapter(p=p.get('gem_p', 3))
    if method == 'SoftPool':
        return SoftPoolAdapter()
    if method == 'Moments-3':
        return Moments3Adapter()
    if method == 'DWT-LLL':
        return DWT_LLLAdapter()
    if method == 'FCM-K2':
        return FCMAdapter(K=p.get('fcm_k', 2), m=p.get('fcm_m', 2.0))
    if method == 'MHA-4h':
        return MHAAdapter(heads=p.get('mha_heads', 4))
    if method == 'NetVLAD-K4':
        return NetVLADAdapter(K=p.get('vlad_k', 4))
    raise ValueError(method)

def count_params_and_dim(method, head, best_params):
    ad = make_adapter(method, best_params)
    feat_dim = ad.out_dim + 4
    head_cfg = dict(head=head, neurons=best_params['neurons'], dropout_p=best_params['dropout_p'], grid_size=best_params.get('grid_size', 1), spline_order=best_params.get('spline_order', 3), activation=best_params.get('activation', 'relu'))
    clf = make_classifier(head_cfg, feat_dim, DEVICE)
    n_pool = int(sum((x.numel() for x in ad.parameters() if x.requires_grad)))
    n_head = int(sum((x.numel() for x in clf.parameters() if x.requires_grad)))
    return (n_pool, n_head, feat_dim)

def f1_at(y, p, thr):
    pred = (p >= thr).astype(int)
    return f1_score(y, pred, average='macro')

def load_cell(method, head):
    study = DIR_FOR[method, head]
    d = os.path.join(IN_DIR, study)
    bj = json.load(open(os.path.join(d, 'best.json')))
    z = np.load(os.path.join(d, 'best_probs.npz'))
    thr = float(np.mean(bj['fold_thrs']))
    from sklearn.metrics import roc_curve
    y_oof, p_oof = (z['y_oof'], z['oof_probs'])
    _, _, ths = roc_curve(y_oof, p_oof)
    best_f1, thr_pooled = (-1.0, 0.5)
    for t in ths:
        f1 = f1_at(y_oof, p_oof, t)
        if f1 > best_f1:
            best_f1, thr_pooled = (f1, float(t))
    return dict(study=study, bj=bj, y_te=z['y_te'].astype(int), p_te=z['test_probs'].astype(np.float64), thr_honesto=thr, thr_pooled_oof=thr_pooled, n_pool_params=None)

def main():
    print(f"{'=' * 100}\nPASO 0: cargar 18 celdas + guarda de seguridad (reproducir tab:factorial)\n{'=' * 100}")
    cells = {}
    mismatches = []
    for method in METHODS:
        for head in ['MLP', 'KAN']:
            c = load_cell(method, head)
            cells[method, head] = c
            f1_point = f1_at(c['y_te'], c['p_te'], c['thr_honesto'])
            published = c['bj']['test_opt']['f1']
            ok = abs(f1_point - published) < 1e-06
            key = f'{method}_{head}'
            ctrl = CONTROL.get(key)
            ctrl_ok = '' if ctrl is None else 'OK' if abs(round(f1_point, 4) - ctrl) < 0.0001 else '**MISMATCH**'
            print(f"  {key:22s} thr_honesto={c['thr_honesto']:.4f}  thr_pooled_oof={c['thr_pooled_oof']:.4f}  F1_recalc={f1_point:.6f}  F1_best.json={published:.6f}  match={ok}  {('ctrl=' + str(ctrl) + ' ' + ctrl_ok if ctrl is not None else '')}")
            if not ok:
                mismatches.append(key)
            if ctrl is not None and ctrl_ok == '**MISMATCH**':
                mismatches.append(key + '_CONTROL')
    if mismatches:
        print(f'\n!!! DETENIDO: hay {len(mismatches)} celdas que NO reproducen la tabla publicada: {mismatches}')
        print('No se calcula nada más (ver instrucción de guarda de seguridad).')
        sys.exit(1)
    print('\n>>> Guarda de seguridad OK: las 18 celdas reproducen exactamente tab:factorial (y los 7 controles).\n')
    print(f"{'=' * 100}\nPASO 1: CI marginal por celda (18), bootstrap n={N_BOOT}, umbral fijo\n{'=' * 100}")
    rng = np.random.default_rng(SEED)
    marginal = {}
    N = 225
    for (method, head), c in cells.items():
        y, p, thr = (c['y_te'], c['p_te'], c['thr_honesto'])
        point = f1_at(y, p, thr)
        boots = np.empty(N_BOOT)
        rng_cell = np.random.default_rng(SEED)
        for b in range(N_BOOT):
            idx = rng_cell.integers(0, N, N)
            boots[b] = f1_at(y[idx], p[idx], thr)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        marginal[method, head] = dict(point=point, lo=float(lo), hi=float(hi))
        print(f'  {method:12s} {head:3s}  F1={point:.4f}  CI95=[{lo:.4f}, {hi:.4f}]')
    print('\n  Cross-check contra CIs ya publicados (Tabla tab:ci):')
    for study, key in [('MHA-4h', ('MHA-4h', 'KAN')), ('NetVLAD-K4', ('NetVLAD-K4', 'KAN'))]:
        wpath = os.path.join(IN_DIR, f'winner_{study}_ci_confusion.json')
        if os.path.exists(wpath):
            w = json.load(open(wpath))
            mine = marginal[key]
            print(f"    {study}: publicado F1 CI95=[{w['ci95']['f1'][0]:.4f}, {w['ci95']['f1'][1]:.4f}]  mío=[{mine['lo']:.4f}, {mine['hi']:.4f}]  {('OK' if abs(mine['lo'] - w['ci95']['f1'][0]) < 0.005 and abs(mine['hi'] - w['ci95']['f1'][1]) < 0.005 else 'DIFIERE')}")
    print(f"\n{'=' * 100}\nPASO 2: test bootstrap PAREADO KAN vs MLP por método (9), n={N_BOOT}\n{'=' * 100}")
    paired = {}
    for method in METHODS:
        c_kan = cells[method, 'KAN']
        c_mlp = cells[method, 'MLP']
        assert np.array_equal(c_kan['y_te'], c_mlp['y_te']), f'{method}: y_te difiere entre KAN y MLP!'
        y = c_kan['y_te']
        p_kan, thr_kan = (c_kan['p_te'], c_kan['thr_honesto'])
        p_mlp, thr_mlp = (c_mlp['p_te'], c_mlp['thr_honesto'])
        f1_kan_point = f1_at(y, p_kan, thr_kan)
        f1_mlp_point = f1_at(y, p_mlp, thr_mlp)
        delta_point = f1_kan_point - f1_mlp_point
        rng_pair = np.random.default_rng(SEED)
        deltas = np.empty(N_BOOT)
        for b in range(N_BOOT):
            idx = rng_pair.integers(0, N, N)
            f1k = f1_at(y[idx], p_kan[idx], thr_kan)
            f1m = f1_at(y[idx], p_mlp[idx], thr_mlp)
            deltas[b] = f1k - f1m
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        frac_pos = float((deltas > 0).mean())
        includes_zero = bool(lo <= 0 <= hi)
        paired[method] = dict(delta_point=delta_point, lo=float(lo), hi=float(hi), frac_pos=frac_pos, includes_zero=includes_zero, f1_kan=f1_kan_point, f1_mlp=f1_mlp_point)
        flag = '  <-- CI incluye 0 (NO distinguible del ruido)' if includes_zero else ''
        print(f'  {method:12s}  KAN={f1_kan_point:.4f}  MLP={f1_mlp_point:.4f}  Δ={delta_point:+.4f}  CI95(Δ)=[{lo:+.4f}, {hi:+.4f}]  frac(Δ>0)={frac_pos:.3f}{flag}')
    print(f"\n{'=' * 100}\nPASO 3+4: parámetros entrenables y dimensión real del descriptor (18 celdas)\n{'=' * 100}")
    params_dim = {}
    for method in METHODS:
        for head in ['MLP', 'KAN']:
            c = cells[method, head]
            bp = c['bj']['best_params']
            n_pool, n_head, feat_dim = count_params_and_dim(method, head, bp)
            params_dim[method, head] = dict(n_pool=n_pool, n_head=n_head, feat_dim=feat_dim, total=n_pool + n_head)
            extra = ''
            if method == 'NetVLAD-K4':
                extra = f" (vlad_k={bp.get('vlad_k')})"
            if method == 'FCM-K2':
                extra = f" (fcm_k={bp.get('fcm_k')})"
            if method == 'MHA-4h':
                extra = f" (mha_heads={bp.get('mha_heads')})"
            print(f'  {method:12s} {head:3s}  dim={feat_dim:6d}  n_pool={n_pool:8,d}  n_head={n_head:8,d}  total={n_pool + n_head:8,d}{extra}')
    out = {'n_boot': N_BOOT, 'seed': SEED, 'n_test': N, 'methods': {}}
    for method in METHODS:
        out['methods'][method] = {'MLP': {**marginal[method, 'MLP'], **params_dim[method, 'MLP'], 'thr_honesto': cells[method, 'MLP']['thr_honesto']}, 'KAN': {**marginal[method, 'KAN'], **params_dim[method, 'KAN'], 'thr_honesto': cells[method, 'KAN']['thr_honesto']}, 'paired_delta_kan_minus_mlp': paired[method]}
    out_path = os.path.join(IN_DIR, 'bootstrap_factorial_ci.json')
    json.dump(out, open(out_path, 'w'), indent=2)
    print(f'\nGuardado: {os.path.relpath(out_path, _DIR)}')
    md_path = os.path.join(IN_DIR, 'bootstrap_factorial_ci.md')
    with open(md_path, 'w') as f:
        f.write('### Tabla factorial con CIs bootstrap (95%, 5000 remuestreos) + test pareado KAN-MLP\n\n')
        f.write('| Método | Dim | F1 MLP [CI95%] | F1 KAN [CI95%] | Δ(KAN-MLP) | CI95(Δ) | frac(Δ>0) | ¿CI incluye 0? | Params MLP | Params KAN |\n')
        f.write('|---|---|---|---|---|---|---|---|---|---|\n')
        for method in METHODS:
            mlp, kan, pr = (marginal[method, 'MLP'], marginal[method, 'KAN'], paired[method])
            pd_mlp, pd_kan = (params_dim[method, 'MLP'], params_dim[method, 'KAN'])
            dim_str = f"{pd_mlp['feat_dim']}" if pd_mlp['feat_dim'] == pd_kan['feat_dim'] else f"{pd_mlp['feat_dim']}(MLP)/{pd_kan['feat_dim']}(KAN)"
            f.write(f"| {method} | {dim_str} | {mlp['point']:.4f} [{mlp['lo']:.4f},{mlp['hi']:.4f}] | {kan['point']:.4f} [{kan['lo']:.4f},{kan['hi']:.4f}] | {pr['delta_point']:+.4f} | [{pr['lo']:+.4f},{pr['hi']:+.4f}] | {pr['frac_pos']:.3f} | {('SI' if pr['includes_zero'] else 'no')} | {pd_mlp['total']:,} | {pd_kan['total']:,} |\n")
    print(f'Guardado: {os.path.relpath(md_path, _DIR)}')
if __name__ == '__main__':
    main()
