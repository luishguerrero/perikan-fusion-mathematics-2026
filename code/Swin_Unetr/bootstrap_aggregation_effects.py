import os, sys, json
import numpy as np
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
from bootstrap_factorial_ci import load_cell, f1_at, METHODS, IN_DIR, N_BOOT, SEED
N = 225
ANALYTIC = ['GAP', 'Flatten', 'GeM-p3', 'SoftPool', 'Moments-3', 'DWT-LLL', 'FCM-K2']
LEARNABLE = ['MHA-4h', 'NetVLAD-K4']

def load_all_cells():
    cells = {}
    for method in METHODS:
        for head in ['MLP', 'KAN']:
            cells[method, head] = load_cell(method, head)
    return cells

def paired(cellA, cellB, seed=SEED, n_boot=N_BOOT):
    y = cellA['y_te']
    assert np.array_equal(y, cellB['y_te']), 'y_te difiere entre celdas!'
    pA, thrA = (cellA['p_te'], cellA['thr_honesto'])
    pB, thrB = (cellB['p_te'], cellB['thr_honesto'])
    f1A = f1_at(y, pA, thrA)
    f1B = f1_at(y, pB, thrB)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, N, N)
        deltas[b] = f1_at(y[idx], pA[idx], thrA) - f1_at(y[idx], pB[idx], thrB)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return dict(f1A=f1A, f1B=f1B, delta=f1A - f1B, lo=float(lo), hi=float(hi), frac_pos=float((deltas > 0).mean()), includes_zero=bool(lo <= 0 <= hi))

def main():
    cells = load_all_cells()
    results = {}
    print(f"{'=' * 112}\nOBJETIVO 1: MHA-4h+KAN (0.8908) y NetVLAD-K4+KAN (0.8831) vs las 14 celdas analiticas\n{'=' * 112}")
    obj1 = {}
    for m in ANALYTIC:
        for h in ['MLP', 'KAN']:
            key = f'{m}_{h}'
            r_mha = paired(cells['MHA-4h', 'KAN'], cells[m, h])
            r_net = paired(cells['NetVLAD-K4', 'KAN'], cells[m, h])
            obj1[key] = {'vs_mha': r_mha, 'vs_netvlad': r_net}
            star = "   <== sostiene el 'about ten macro-F1 points'" if key == 'GeM-p3_MLP' else ''
            print(f"  vs {key:14s} | MHA-KAN  D={r_mha['delta']:+.4f} CI=[{r_mha['lo']:+.4f},{r_mha['hi']:+.4f}] frac={r_mha['frac_pos']:.3f} {('incl0' if r_mha['includes_zero'] else 'EXCL0')} || NetVLAD-KAN D={r_net['delta']:+.4f} CI=[{r_net['lo']:+.4f},{r_net['hi']:+.4f}] frac={r_net['frac_pos']:.3f} {('incl0' if r_net['includes_zero'] else 'EXCL0')}{star}")
    n_mha_excl = sum((1 for v in obj1.values() if not v['vs_mha']['includes_zero']))
    n_net_excl = sum((1 for v in obj1.values() if not v['vs_netvlad']['includes_zero']))
    print(f'\n  Resumen: MHA-4h+KAN excluye 0 en {n_mha_excl}/14 comparaciones analiticas.  NetVLAD-K4+KAN excluye 0 en {n_net_excl}/14.')
    results['obj1_vs_analytic'] = obj1
    print(f"\n{'=' * 112}\nOBJETIVO 2: MHA-4h+KAN vs NetVLAD-K4+KAN  ('statistical tie'?)\n{'=' * 112}")
    r_tie = paired(cells['MHA-4h', 'KAN'], cells['NetVLAD-K4', 'KAN'])
    verdict = "CI incluye 0 -> 'tie' se sostiene" if r_tie['includes_zero'] else "CI EXCLUYE 0 -> 'tie' es FALSO, hay diferencia significativa"
    print(f"  D(MHA-NetVLAD)={r_tie['delta']:+.4f}  CI95=[{r_tie['lo']:+.4f},{r_tie['hi']:+.4f}]  frac(D>0)={r_tie['frac_pos']:.3f}\n  >> {verdict}")
    results['obj2_tie'] = r_tie
    print(f"\n{'=' * 112}\nOBJETIVO 3: tamano efecto AGREGACION (cabeza fija) vs efecto CABEZA (agregacion fija)\n{'=' * 112}")
    r_agg_kan = paired(cells['MHA-4h', 'KAN'], cells['GAP', 'KAN'])
    r_agg_mlp = paired(cells['NetVLAD-K4', 'MLP'], cells['GAP', 'MLP'])
    print(f"  KAN fija: MHA-4h+KAN vs GAP+KAN     D={r_agg_kan['delta']:+.4f}  CI95=[{r_agg_kan['lo']:+.4f},{r_agg_kan['hi']:+.4f}]  frac={r_agg_kan['frac_pos']:.3f}")
    print(f"  MLP fija: NetVLAD-K4+MLP vs GAP+MLP D={r_agg_mlp['delta']:+.4f}  CI95=[{r_agg_mlp['lo']:+.4f},{r_agg_mlp['hi']:+.4f}]  frac={r_agg_mlp['frac_pos']:.3f}")
    results['obj3_agg_kan'] = r_agg_kan
    results['obj3_agg_mlp'] = r_agg_mlp
    print('\n  Estadistico conjunto (UN solo remuestreo de indices compartido en las 18 celdas por b):')
    rng = np.random.default_rng(SEED)
    head_effect_boot = np.empty(N_BOOT)
    agg_effect_boot = np.empty(N_BOOT)
    diff_boot = np.empty(N_BOOT)
    Y = cells['GAP', 'MLP']['y_te']
    for b in range(N_BOOT):
        idx = rng.integers(0, N, N)
        y_b = Y[idx]
        f1c = {}
        for method in METHODS:
            for head in ['MLP', 'KAN']:
                c = cells[method, head]
                f1c[method, head] = f1_at(y_b, c['p_te'][idx], c['thr_honesto'])
        head_deltas = [abs(f1c[m, 'KAN'] - f1c[m, 'MLP']) for m in METHODS]
        head_effect_boot[b] = float(np.mean(head_deltas))
        d_kan = f1c['MHA-4h', 'KAN'] - f1c['GAP', 'KAN']
        d_mlp = f1c['NetVLAD-K4', 'MLP'] - f1c['GAP', 'MLP']
        agg_effect_boot[b] = float(np.mean([d_kan, d_mlp]))
        diff_boot[b] = agg_effect_boot[b] - head_effect_boot[b]
    f1c_point = {(method, head): f1_at(cells[method, head]['y_te'], cells[method, head]['p_te'], cells[method, head]['thr_honesto']) for method in METHODS for head in ['MLP', 'KAN']}
    head_effect_point = float(np.mean([abs(f1c_point[m, 'KAN'] - f1c_point[m, 'MLP']) for m in METHODS]))
    agg_effect_point = float(np.mean([f1c_point['MHA-4h', 'KAN'] - f1c_point['GAP', 'KAN'], f1c_point['NetVLAD-K4', 'MLP'] - f1c_point['GAP', 'MLP']]))
    diff_point = agg_effect_point - head_effect_point
    lo_d, hi_d = np.percentile(diff_boot, [2.5, 97.5])
    frac_d = float((diff_boot > 0).mean())
    print(f'    mean|D_cabeza|   (9 metodos)  = {head_effect_point:.4f}')
    print(f'    mean(D_agregacion) (2 cabezas) = {agg_effect_point:.4f}')
    print(f'    diff (agregacion - cabeza)     = {diff_point:+.4f}  CI95=[{lo_d:+.4f},{hi_d:+.4f}]  frac(diff>0)={frac_d:.3f}')
    results['obj3_joint'] = dict(head_effect_point=head_effect_point, agg_effect_point=agg_effect_point, diff_point=diff_point, lo=float(lo_d), hi=float(hi_d), frac_pos=frac_d)
    print(f"\n{'=' * 112}\nOBJETIVO 4: hiperparametro propio del metodo, celda por celda (18)\n{'=' * 112}")
    hp_key = {'GeM-p3': 'gem_p', 'FCM-K2': 'fcm_k', 'MHA-4h': 'mha_heads', 'NetVLAD-K4': 'vlad_k'}
    obj4 = {}
    for method in METHODS:
        k = hp_key.get(method)
        if k is None:
            print(f'  {method:12s}  sin hiperparametro de metodo (confirmado en optuna_pooling_search.py::build_adapter_cfg)')
            obj4[method] = None
            continue
        v_mlp = cells[method, 'MLP']['bj']['best_params'].get(k)
        v_kan = cells[method, 'KAN']['bj']['best_params'].get(k)
        same = v_mlp == v_kan if not isinstance(v_mlp, float) else abs(v_mlp - v_kan) < 1e-09
        flag = 'mismo valor' if same else '****DIFERENTE ENTRE CABEZAS (misma etiqueta, dos configs distintas)****'
        print(f'  {method:12s}  {k:10s}  MLP={v_mlp!r:>10}  KAN={v_kan!r:>10}   -> {flag}')
        obj4[method] = dict(param=k, mlp=v_mlp, kan=v_kan, same=bool(same))
    results['obj4_hp'] = obj4
    out_path = os.path.join(IN_DIR, 'bootstrap_aggregation_effects.json')
    json.dump(results, open(out_path, 'w'), indent=2)
    print(f'\nGuardado: {os.path.relpath(out_path, _DIR)}')
if __name__ == '__main__':
    main()
