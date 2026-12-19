import os, sys, json, argparse
from functools import partial
import numpy as np
import torch
import optuna
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
import benchmark_pooling_methods as B
from benchmark_pooling_methods import run_method, run_method_fixval, GAPAdapter, FlattenAdapter, GeMAdapter, SoftPoolAdapter, Moments3Adapter, DWT_LLLAdapter, FCMAdapter, MHAAdapter, NetVLADAdapter
B.FIXED.update(dict(max_epochs=200, patience=50, warmup=12, batch=64, clip=10.0, n_splits=5, seed=42))
LEARNABLE = {'MHA-4h', 'NetVLAD-K4'}
VALID_METHODS = ['GAP', 'Flatten', 'GeM-p3', 'SoftPool', 'Moments-3', 'DWT-LLL', 'FCM-K2', 'MHA-4h', 'NetVLAD-K4']

def build_head_cfg(trial, allow_mlp, force_head=None):
    if force_head in ('KAN', 'MLP'):
        head = force_head
    elif allow_mlp:
        head = trial.suggest_categorical('head', ['KAN', 'MLP'])
    else:
        head = 'KAN'
    cfg = dict(label=f'opt_{head}', head=head, neurons=trial.suggest_int('neurons', 3, 32), dropout_p=trial.suggest_float('dropout_p', 0.0, 0.5), lr=trial.suggest_float('lr', 0.0001, 0.005, log=True), wd=trial.suggest_float('wd', 1e-05, 0.01, log=True), grid_size=1, spline_order=3, activation='relu')
    if head == 'KAN':
        cfg['grid_size'] = trial.suggest_int('grid_size', 1, 15)
        cfg['spline_order'] = trial.suggest_int('spline_order', 2, 3)
    else:
        cfg['activation'] = trial.suggest_categorical('activation', ['relu', 'gelu'])
    return cfg

def build_adapter_cfg(trial, method):
    if method == 'GAP':
        return {'inst': GAPAdapter(), 'table': 1, 'needs_fit': False}
    if method == 'Flatten':
        return {'inst': FlattenAdapter(), 'table': 1, 'needs_fit': False}
    if method == 'SoftPool':
        return {'inst': SoftPoolAdapter(), 'table': 1, 'needs_fit': False}
    if method == 'Moments-3':
        return {'inst': Moments3Adapter(), 'table': 1, 'needs_fit': False}
    if method == 'DWT-LLL':
        return {'inst': DWT_LLLAdapter(), 'table': 1, 'needs_fit': False}
    if method == 'GeM-p3':
        p = trial.suggest_float('gem_p', 1.0, 5.0)
        return {'inst': GeMAdapter(p=p), 'table': 1, 'needs_fit': False}
    if method == 'FCM-K2':
        K = trial.suggest_categorical('fcm_k', [2, 3, 4, 5])
        m = trial.suggest_float('fcm_m', 1.5, 3.0)
        return {'inst': FCMAdapter(K=K, m=m), 'table': 1, 'needs_fit': True}
    if method == 'MHA-4h':
        h = trial.suggest_categorical('mha_heads', [2, 4, 8, 16])
        return {'cls': partial(MHAAdapter, heads=h), 'table': 2}
    if method == 'NetVLAD-K4':
        K = trial.suggest_categorical('vlad_k', [2, 4, 8, 16])
        return {'cls': partial(NetVLADAdapter, K=K), 'table': 2}
    raise ValueError(f'Método desconocido: {method}')

def load_cache(cache_dir, geo3_voxel=False):

    def L(f):
        t = torch.load(os.path.join(cache_dir, f), weights_only=False)
        if geo3_voxel and f.endswith('_geo.pt'):
            from geo_options import geo3_voxel as _g3v
            t = _g3v(t.float())
        return t
    bn_tr = L('train_bn.pt').float()
    geo_tr = L('train_geo.pt').float()
    y_tr = L('train_y.pt').long().numpy()
    pid_tr = np.load(os.path.join(cache_dir, 'train_pids.npy'), allow_pickle=True)
    bn_vl = L('val_bn.pt').float()
    geo_vl = L('val_geo.pt').float()
    y_vl = L('val_y.pt').long().numpy()
    pid_vl = np.load(os.path.join(cache_dir, 'val_pids.npy'), allow_pickle=True)
    bn_te = L('test_bn.pt').float()
    geo_te = L('test_geo.pt').float()
    y_te = L('test_y.pt').long().numpy()
    return dict(bn_tr=bn_tr, geo_tr=geo_tr, y_tr=y_tr, pid_tr=pid_tr, bn_vl=bn_vl, geo_vl=geo_vl, y_vl=y_vl, pid_vl=pid_vl, bn_te=bn_te, geo_te=geo_te, y_te=y_te)

def maybe_baseline(method, cache_dir):
    jp = os.path.join(_DIR, 'runs', 'pooling_benchmark_k5', 'results_pooling_benchmark.json') if 'k5' in cache_dir else os.path.join(_DIR, 'runs', 'pooling_benchmark', 'results_pooling_benchmark.json')
    try:
        with open(jp) as f:
            data = json.load(f)
        heads = data[method]
        best = max(heads.values(), key=lambda h: h['test05']['f1'])
        return (best['oof']['f1'], best['test05']['f1'])
    except Exception:
        return (None, None)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=VALID_METHODS)
    ap.add_argument('--mode', default='cv', choices=['cv', 'fixval'], help='cv = 5-fold patient-disjoint (optuna_cv.py); fixval = val fijo sin CV (optuna_fixval.py)')
    ap.add_argument('--n-trials', type=int, default=1000)
    ap.add_argument('--cache-dir', default=os.path.join(_DIR, 'runs', 'bn_cache'))
    ap.add_argument('--out-dir', default=os.path.join(_DIR, 'runs', 'pooling_optuna'))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--select-metric', default='oof_mcc', choices=['oof_f1', 'oof_mcc'])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--geo3-voxel', action='store_true', help='asimetría en unidades de vóxel (geo_options.py); por defecto desactivado')
    ap.add_argument('--head', default='auto', choices=['auto', 'KAN', 'MLP'], help='auto = cabeza categórica KAN/MLP en analíticos (comportamiento previo); KAN|MLP = cabeza FIJA para el factorial operador×cabeza (anula la lógica LEARNABLE; DB en <op>_<HEAD>/).')
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    method = args.method
    mode = args.mode
    sub = method.replace('/', '_')
    if args.head != 'auto':
        sub = f'{sub}_{args.head}'
    m_dir = os.path.join(args.out_dir, sub)
    os.makedirs(m_dir, exist_ok=True)
    print('=' * 70)
    print(f'  OPTUNA · {method}  |  cabeza={args.head}  |  modo={mode}  |  selección={args.select_metric}  |  device={device}')
    print(f'  cache={os.path.relpath(args.cache_dir, _DIR)}  n_trials={args.n_trials}')
    print('=' * 70)
    C = load_cache(args.cache_dir, geo3_voxel=args.geo3_voxel)
    bn_te, geo_te, y_te = (C['bn_te'], C['geo_te'], C['y_te'])
    if mode == 'cv':
        bn_all = torch.cat([C['bn_tr'], C['bn_vl']], dim=0)
        geo_all = torch.cat([C['geo_tr'], C['geo_vl']], dim=0)
        y_all = np.concatenate([C['y_tr'], C['y_vl']])
        groups = np.concatenate([C['pid_tr'], C['pid_vl']])
        y_sel = y_all
        print(f'  CV  : {tuple(bn_all.shape)}  Ben={(y_all == 0).sum()} Mal={(y_all == 1).sum()}')
    else:
        bn_tr, geo_tr, y_tr = (C['bn_tr'], C['geo_tr'], C['y_tr'])
        bn_vl, geo_vl, y_vl = (C['bn_vl'], C['geo_vl'], C['y_vl'])
        y_sel = y_vl
        print(f'  Train: {tuple(bn_tr.shape)}  |  Val(fijo): {tuple(bn_vl.shape)}  Ben={(y_vl == 0).sum()} Mal={(y_vl == 1).sum()}')
    print(f'  Test: {tuple(bn_te.shape)}   Ben={(y_te == 0).sum()} Mal={(y_te == 1).sum()}')
    base_oof, base_test = maybe_baseline(method, args.cache_dir)
    if base_test is not None:
        print(f'  Baseline HP-fijo: OOF F1={base_oof:.3f}  Test F1={base_test:.3f}')
    allow_mlp = method not in LEARNABLE
    force_head = None if args.head == 'auto' else args.head
    last = {}

    def objective(trial):
        a_cfg = build_adapter_cfg(trial, method)
        h_cfg = build_head_cfg(trial, allow_mlp, force_head=force_head)
        if mode == 'cv':
            res = run_method(method, a_cfg, h_cfg, bn_all, geo_all, y_all, groups, bn_te, geo_te, y_te, device, trial=trial, keep_models=True)
        else:
            res = run_method_fixval(method, a_cfg, h_cfg, bn_tr, geo_tr, y_tr, bn_vl, geo_vl, y_vl, bn_te, geo_te, y_te, device, keep_models=True)
        trial.set_user_attr('oof', res['oof'])
        trial.set_user_attr('test05', res['test05'])
        trial.set_user_attr('test_opt', res['test_opt'])
        trial.set_user_attr('fold_thrs', res['fold_thrs'])
        last['oof_probs'] = res['oof_probs']
        last['test_probs'] = res['test_probs']
        last['fold_artifacts'] = res['fold_artifacts']
        return res['oof']['f1'] if args.select_metric == 'oof_f1' else res['oof']['mcc']

    def save_best_probs(study, trial):
        if trial.state.name == 'COMPLETE' and study.best_trial.number == trial.number and last:
            np.savez(os.path.join(m_dir, 'best_probs.npz'), oof_probs=np.asarray(last['oof_probs'], dtype=np.float32), test_probs=np.asarray(last['test_probs'], dtype=np.float32), y_oof=y_sel.astype(np.int64), y_te=y_te.astype(np.int64))
            if last.get('fold_artifacts'):
                torch.save({'method': method, 'params': study.best_trial.params, 'select_metric': args.select_metric, 'best_value': float(study.best_value), 'folds': last['fold_artifacts']}, os.path.join(m_dir, 'best_model.pt'))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = f"sqlite:///{os.path.join(m_dir, 'study.db')}"
    pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=2, interval_steps=1) if mode == 'cv' else optuna.pruners.NopPruner()
    study = optuna.create_study(study_name=sub, storage=storage, load_if_exists=True, direction='maximize', sampler=optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=15), pruner=pruner)
    _done = len(study.trials)
    _remaining = max(0, args.n_trials - _done)
    print(f'  resume: {_done} trials en SQLite → faltan {_remaining} para {args.n_trials}', flush=True)
    if _remaining > 0:
        study.optimize(objective, n_trials=_remaining, show_progress_bar=False, callbacks=[save_best_probs])
    best = study.best_trial
    out = dict(method=method, mode=mode, select_metric=args.select_metric, cache=os.path.relpath(args.cache_dir, _DIR), n_trials=len(study.trials), best_value=best.value, best_params=best.params, oof=best.user_attrs['oof'], test05=best.user_attrs['test05'], test_opt=best.user_attrs['test_opt'], fold_thrs=best.user_attrs['fold_thrs'], baseline_oof_f1=base_oof, baseline_test_f1=base_test)
    with open(os.path.join(m_dir, 'best.json'), 'w') as f:
        json.dump(out, f, indent=2, default=str)
    try:
        study.trials_dataframe().to_csv(os.path.join(m_dir, 'trials.csv'), index=False)
    except Exception:
        pass
    sel_lbl = 'OOF' if mode == 'cv' else 'VAL'
    print('\n' + '─' * 70)
    print(f'  MEJOR {method}  [{mode}]  ({len(study.trials)} trials, sel={args.select_metric})')
    print(f"    {sel_lbl} : F1={out['oof']['f1']:.4f}  MCC={out['oof']['mcc']:.4f}  AUC={out['oof']['auc']:.4f}")
    print(f"    Test: F1={out['test05']['f1']:.4f}  MCC={out['test05']['mcc']:.4f}  AUC={out['test05']['auc']:.4f}")
    if base_test is not None:
        print(f"    Δ Test F1 vs HP-fijo: {out['test05']['f1'] - base_test:+.4f}")
    print(f'    Params: {best.params}')
    print(f"  JSON → {os.path.relpath(os.path.join(m_dir, 'best.json'), _DIR)}")
    print('─' * 70)
if __name__ == '__main__':
    main()
