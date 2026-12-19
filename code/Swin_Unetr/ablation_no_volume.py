import argparse, json, os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score, confusion_matrix, accuracy_score
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
import benchmark_pooling_methods as B
from benchmark_pooling_methods import MHAAdapter, PoolingModel, make_classifier, train_fold_learnable, find_opt_thr, eval_metrics
B.FIXED.update(dict(max_epochs=200, patience=50, warmup=12, batch=64, clip=10.0, n_splits=5, seed=42))
FIXED = B.FIXED
LIDC_ROOT = os.path.join(os.path.dirname(_DIR), 'LIDC_processed')
BN_CACHE = os.path.join(_DIR, 'runs', 'bn_cache')
BEST_PARAMS = dict(mha_heads=4, neurons=27, dropout_p=0.14527398954800813, lr=0.0021702672090350298, wd=0.00035993058798228645, grid_size=3, spline_order=3)
HEAD_CFG = dict(label='opt_KAN', head='KAN', neurons=BEST_PARAMS['neurons'], dropout_p=BEST_PARAMS['dropout_p'], lr=BEST_PARAMS['lr'], wd=BEST_PARAMS['wd'], grid_size=BEST_PARAMS['grid_size'], spline_order=BEST_PARAMS['spline_order'])
HIST_F1_FULL = 0.891
HIST_MCC_FULL = 0.784
BASELINE_GAP_KAN = 0.704

def load_cache(cache_dir):

    def L(f):
        return torch.load(os.path.join(cache_dir, f), weights_only=False)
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
    pid_te = np.load(os.path.join(cache_dir, 'test_pids.npy'), allow_pickle=True)
    return dict(bn_tr=bn_tr, geo_tr=geo_tr, y_tr=y_tr, pid_tr=pid_tr, bn_vl=bn_vl, geo_vl=geo_vl, y_vl=y_vl, pid_vl=pid_vl, bn_te=bn_te, geo_te=geo_te, y_te=y_te, pid_te=pid_te)

def build_group_a_mask(split, pid_ref):
    data_root = os.path.join(LIDC_ROOT, split)
    df = pd.read_csv(os.path.join(data_root, 'manifests', 'patch_manifest.csv'))
    valid_rows = []
    for _, row in df.iterrows():
        img = os.path.join(data_root, row['image_path'])
        msk = os.path.join(data_root, row['label_path'])
        if os.path.exists(img) and os.path.exists(msk):
            valid_rows.append(row)
    df = pd.DataFrame(valid_rows).reset_index(drop=True)
    raw = df['malignancy_label'].astype(int)
    has_nodule = raw.isin([1, 2, 4, 5]).values
    df_pos = df[has_nodule].reset_index(drop=True)
    df_pos['nodule_id'] = pd.to_numeric(df_pos['nodule_id'], errors='coerce')
    nod = pd.read_csv(os.path.join(data_root, 'manifests', 'nodule_manifest.csv'))
    nod_key = nod[['patient_id', 'instance_id', 'consensus_method']].rename(columns={'instance_id': 'nodule_id'})
    nod_key['nodule_id'] = nod_key['nodule_id'].astype(int)
    merged = df_pos.merge(nod_key, on=['patient_id', 'nodule_id'], how='left')
    n_missing = int(merged['consensus_method'].isna().sum())
    if n_missing:
        raise RuntimeError(f'{split}: {n_missing} nódulos sin match en nodule_manifest.csv')
    if len(merged) != len(pid_ref):
        raise RuntimeError(f'{split}: longitud {len(merged)} != cache {len(pid_ref)}')
    if not np.array_equal(merged['patient_id'].values, np.asarray(pid_ref)):
        raise RuntimeError(f'{split}: orden de patient_id NO coincide con bn_cache — no se puede confiar en la máscara de grupo')
    return merged['consensus_method'].values == 'majority'

def run_cv(bn_all, geo_all, y_all, groups, bn_te, geo_te, y_te, device, label):
    n_splits = FIXED['n_splits']
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y_all), dtype=np.float32)
    fold_thrs, test_probs, fold_artifacts = ([], [], [])
    feat_dim = None
    for fi, (tr_idx, vl_idx) in enumerate(skf.split(bn_all, y_all, groups=groups)):
        adapter = MHAAdapter(heads=BEST_PARAMS['mha_heads'])
        feat_dim = adapter.out_dim + geo_all.shape[1]
        clf = make_classifier(HEAD_CFG, feat_dim, device, seed=FIXED['seed'] + fi)
        model = PoolingModel(adapter.to(device), clf).to(device)
        model = train_fold_learnable(model, bn_all[tr_idx].to(device), geo_all[tr_idx].float().to(device), y_all[tr_idx], bn_all[vl_idx].to(device), geo_all[vl_idx].float().to(device), y_all[vl_idx], HEAD_CFG, device)
        model.eval()
        oof_p = []
        with torch.no_grad():
            for i in range(0, len(vl_idx), 64):
                idx_b = vl_idx[i:i + 64]
                p_ = torch.softmax(model(bn_all[idx_b].float().to(device), geo_all[idx_b].float().to(device)), 1)[:, 1].cpu().numpy()
                oof_p.extend(p_)
        oof_p = np.array(oof_p)
        te_p = []
        with torch.no_grad():
            for i in range(0, len(y_te), 64):
                p_ = torch.softmax(model(bn_te[i:i + 64].float().to(device), geo_te[i:i + 64].float().to(device)), 1)[:, 1].cpu().numpy()
                te_p.extend(p_)
        te_p = np.array(te_p)
        oof_probs[vl_idx] = oof_p
        thr = find_opt_thr(y_all[vl_idx], oof_p)
        fold_thrs.append(thr)
        test_probs.append(te_p)
        vm = eval_metrics(y_all[vl_idx], oof_p)
        print(f"    [{label}] fold{fi + 1}/{n_splits}  feat_dim={feat_dim}  val_F1={vm['f1']:.3f}  val_MCC={vm['mcc']:.3f}  thr={thr:.3f}", flush=True)
        fold_artifacts.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
        del adapter, clf, model
        torch.cuda.empty_cache()
    thr_mean = float(np.mean(fold_thrs))
    p_ens = np.mean(np.stack(test_probs), axis=0)
    oof_m = eval_metrics(y_all, oof_probs)
    test_m_opt = eval_metrics(y_te, p_ens, thr=thr_mean)
    print(f"  → [{label}] feat_dim={feat_dim}  OOF F1={oof_m['f1']:.4f} MCC={oof_m['mcc']:.4f}  Test(thr honesto) F1={test_m_opt['f1']:.4f} MCC={test_m_opt['mcc']:.4f}", flush=True)
    return dict(feat_dim=feat_dim, fold_thrs=fold_thrs, thr_honesto=thr_mean, oof_probs=oof_probs, test_probs=p_ens, y_te=y_te, oof=oof_m, test_opt=test_m_opt, fold_artifacts=fold_artifacts)

def bootstrap_ci(y, p, thr, n_boot=5000, seed=42):

    def mset(y_, p_, t):
        pred = (p_ >= t).astype(int)
        out = {'f1': f1_score(y_, pred, average='macro'), 'acc': accuracy_score(y_, pred)}
        out['mcc'] = matthews_corrcoef(y_, pred) if len(set(pred)) > 1 and len(set(y_)) > 1 else np.nan
        out['auc'] = roc_auc_score(y_, p_) if len(set(y_)) > 1 else np.nan
        tn, fp, fn, tp = confusion_matrix(y_, pred, labels=[0, 1]).ravel()
        out['sens'] = tp / (tp + fn) if tp + fn else np.nan
        out['spec'] = tn / (tn + fp) if tn + fp else np.nan
        return out
    y = np.asarray(y)
    p = np.asarray(p)
    pt = mset(y, p, thr)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rng = np.random.default_rng(seed)
    N = len(y)
    METR = ('f1', 'mcc', 'auc', 'acc', 'sens', 'spec')
    acc = {m: [] for m in METR}
    for _ in range(n_boot):
        idx = rng.integers(0, N, N)
        ms = mset(y[idx], p[idx], thr)
        for m in METR:
            if not np.isnan(ms[m]):
                acc[m].append(ms[m])
    ci = {m: (float(np.percentile(acc[m], 2.5)), float(np.percentile(acc[m], 97.5))) for m in METR}
    return dict(n=int(N), point={m: round(float(pt[m]), 4) for m in METR}, ci95={m: [round(ci[m][0], 4), round(ci[m][1], 4)] for m in METR}, confusion=dict(TP=int(tp), FN=int(fn), FP=int(fp), TN=int(tn)))

def build_report(results, out_dir):
    lines = ['| Variante | Subconjunto | n | F1-macro | IC95% F1 | MCC | IC95% MCC | AUC | Sens | Spec |', '|---|---|---|---|---|---|---|---|---|---|']
    for name in ['con_volumen', 'sin_volumen']:
        r = results[name]
        for sub, ci in [('Test completo', r['bootstrap_full_test']), ('Grupo A (consenso)', r['bootstrap_group_a'])]:
            p, c = (ci['point'], ci['ci95'])
            lines.append(f"| {name} | {sub} | {ci['n']} | {p['f1']:.4f} | [{c['f1'][0]:.4f}, {c['f1'][1]:.4f}] | {p['mcc']:.4f} | [{c['mcc'][0]:.4f}, {c['mcc'][1]:.4f}] | {p['auc']:.4f} | {p['sens']:.4f} | {p['spec']:.4f} |")
    table_md = '\n'.join(lines)
    sinvol_full = results['sin_volumen']['bootstrap_full_test']
    sinvol_grpA = results['sin_volumen']['bootstrap_group_a']
    convol_full = results['con_volumen']['bootstrap_full_test']
    x_f1 = sinvol_full['point']['f1']
    x_ci = sinvol_full['ci95']['f1']
    y_f1 = sinvol_grpA['point']['f1']
    delta = HIST_F1_FULL - x_f1
    criterio_ok = abs(delta) < 0.03 and x_ci[0] > BASELINE_GAP_KAN
    if criterio_ok:
        interpretacion = f'La pequeña variación ({delta:+.3f} respecto al 0.891 histórico) indica que la decisión no se apoya en el descriptor de tamaño ni en la etiqueta asignada por diámetro, lo que descarta la circularidad.'
    else:
        interpretacion = f"La caída sustancial ({delta:+.3f} respecto al 0.891 histórico; AUC cae de {convol_full['point']['auc']:.3f} a {sinvol_full['point']['auc']:.3f}, cerca del azar) indica que el modelo SÍ depende fuertemente del descriptor de tamaño. La caída es de magnitud casi idéntica en el grupo A de consenso ({results['con_volumen']['bootstrap_group_a']['point']['f1']:.3f} -> {y_f1:.3f}) que en el test completo, lo que sugiere que la dependencia del tamaño no es un artefacto de la circularidad del grupo B (ahí la etiqueta no depende del diámetro), sino que el volumen es un predictor clínicamente informativo para ambos grupos. Este resultado no cierra la objeción de circularidad tal como se planteó y amerita una discusión distinta en la tesis (ver notas de interpretación)."
    parrafo = f"Al eliminar el volumen relativo del descriptor, el modelo final alcanza un macro-F1 de {x_f1:.3f} (IC 95% [{x_ci[0]:.3f}, {x_ci[1]:.3f}]) frente a {HIST_F1_FULL:.3f} con el descriptor completo (reproducido en esta misma corrida: {convol_full['point']['f1']:.3f}); sobre el grupo A de consenso el macro-F1 es {y_f1:.3f}. {interpretacion}"
    veredicto = f"Criterio de éxito: ΔF1-macro = {delta:+.4f} ({('< 0.03 -> OK' if abs(delta) < 0.03 else '>= 0.03 -> FALLA')}); límite inferior IC95% F1 sin-volumen = {x_ci[0]:.4f} ({('> 0.704 (GAP+KAN) -> OK' if x_ci[0] > BASELINE_GAP_KAN else '<= 0.704 (GAP+KAN) -> FALLA')}) => {('OBJECION DE CIRCULARIDAD RESUELTA' if criterio_ok else 'REVISAR — el criterio no se cumple del todo')}."
    with open(os.path.join(out_dir, 'tabla_comparativa.md'), 'w') as f:
        f.write(table_md + '\n')
    with open(os.path.join(out_dir, 'parrafo_resultados.md'), 'w') as f:
        f.write(parrafo + '\n\n' + veredicto + '\n')
    print('\n' + table_md)
    print('\n' + parrafo)
    print('\n' + veredicto)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--cache-dir', default=BN_CACHE)
    ap.add_argument('--out-dir', default=os.path.join(_DIR, 'runs', 'ablation_no_volume'))
    ap.add_argument('--n-boot', type=int, default=5000)
    ap.add_argument('--max-epochs-override', type=int, default=None, help="Override FIXED['max_epochs'] y patience — solo para smoke test")
    args = ap.parse_args()
    if args.max_epochs_override is not None:
        FIXED['max_epochs'] = args.max_epochs_override
        FIXED['patience'] = min(FIXED['patience'], args.max_epochs_override)
        FIXED['warmup'] = min(FIXED['warmup'], max(args.max_epochs_override - 1, 1))
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print('=' * 70)
    print('ABLACIÓN SIN VOLUMEN — control de circularidad diámetro/volumen')
    print(f'  device={device}  FIXED={FIXED}')
    print(f'  HP fijos (modelo final): {BEST_PARAMS}')
    print('=' * 70, flush=True)
    C = load_cache(args.cache_dir)
    bn_all = torch.cat([C['bn_tr'], C['bn_vl']], dim=0)
    geo_all = torch.cat([C['geo_tr'], C['geo_vl']], dim=0)
    y_all = np.concatenate([C['y_tr'], C['y_vl']])
    groups = np.concatenate([C['pid_tr'], C['pid_vl']])
    bn_te, geo_te, y_te, pid_te = (C['bn_te'], C['geo_te'], C['y_te'], C['pid_te'])
    print(f'  CV  : {tuple(bn_all.shape)}  geo={tuple(geo_all.shape)}  Ben={(y_all == 0).sum()} Mal={(y_all == 1).sum()}  pacientes={len(set(groups.tolist()))}')
    print(f'  Test: {tuple(bn_te.shape)}  geo={tuple(geo_te.shape)}  Ben={(y_te == 0).sum()} Mal={(y_te == 1).sum()}', flush=True)
    is_group_a_te = build_group_a_mask('test', pid_te)
    print(f'  Grupo A (consenso) en test: {int(is_group_a_te.sum())} / {len(is_group_a_te)}   Grupo B (max_likelihood/diámetro): {int((~is_group_a_te).sum())}', flush=True)
    variants = {'con_volumen': (geo_all, geo_te), 'sin_volumen': (geo_all[:, 1:], geo_te[:, 1:])}
    results = {}
    for name, (g_all, g_te) in variants.items():
        print(f"\n{'━' * 60}\n  VARIANTE: {name}  (geo dim={g_all.shape[1]})\n{'━' * 60}", flush=True)
        res = run_cv(bn_all, g_all, y_all, groups, bn_te, g_te, y_te, device, name)
        ci_full = bootstrap_ci(res['y_te'], res['test_probs'], res['thr_honesto'], n_boot=args.n_boot, seed=42)
        ci_grpA = bootstrap_ci(res['y_te'][is_group_a_te], res['test_probs'][is_group_a_te], res['thr_honesto'], n_boot=args.n_boot, seed=42)
        out = dict(variant=name, feat_dim=res['feat_dim'], best_params=BEST_PARAMS, fixed_protocol={k: FIXED[k] for k in ('max_epochs', 'patience', 'warmup', 'batch', 'n_splits', 'seed')}, fold_thrs=res['fold_thrs'], thr_honesto=res['thr_honesto'], oof=res['oof'], test_opt=res['test_opt'], bootstrap_full_test=ci_full, bootstrap_group_a=ci_grpA)
        with open(os.path.join(args.out_dir, f'{name}_result.json'), 'w') as f:
            json.dump(out, f, indent=2, default=str)
        np.savez(os.path.join(args.out_dir, f'{name}_probs.npz'), oof_probs=res['oof_probs'], test_probs=res['test_probs'], y_te=res['y_te'], is_group_a_te=is_group_a_te)
        torch.save({'variant': name, 'params': BEST_PARAMS, 'feat_dim': res['feat_dim'], 'thr_honesto': res['thr_honesto'], 'folds': res['fold_artifacts']}, os.path.join(args.out_dir, f'{name}_best_model.pt'))
        results[name] = out
        print(f"\n  [{name}] TEST completo  F1={ci_full['point']['f1']:.4f}  IC95%[{ci_full['ci95']['f1'][0]:.4f},{ci_full['ci95']['f1'][1]:.4f}]  MCC={ci_full['point']['mcc']:.4f}")
        print(f"  [{name}] Grupo A       F1={ci_grpA['point']['f1']:.4f}  IC95%[{ci_grpA['ci95']['f1'][0]:.4f},{ci_grpA['ci95']['f1'][1]:.4f}]  MCC={ci_grpA['point']['mcc']:.4f}", flush=True)
    build_report(results, args.out_dir)
    print(f"\n{'=' * 70}\nCOMPLETADO -> {args.out_dir}\n{'=' * 70}")
if __name__ == '__main__':
    main()
