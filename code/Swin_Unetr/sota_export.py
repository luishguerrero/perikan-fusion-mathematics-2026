import glob
import json
import os
import re
import sys
from datetime import datetime
import numpy as np
import pandas as pd
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
from sklearn.metrics import f1_score
OUT_DIR = os.path.join(_DIR, 'runs', 'sota')
PRINCIPAL = os.path.join(_DIR, 'runs', 'semillas_principal')
SUBSETS = ('grupo_A', 'test_completo', 'grupo_B')
REF_SEMILLAS = 'MHA-4h+KAN_final'
N_BOOT = 5000
SEED = 42

def _respaldar(path):
    if os.path.exists(path):
        nuevo = path.replace('.csv', f'_{datetime.now():%Y%m%d_%H%M}.csv')
        os.rename(path, nuevo)
        print(f'  respaldo: {os.path.basename(nuevo)}')

def cargar_evals(directorio=OUT_DIR):
    out = {}
    for p in sorted(glob.glob(os.path.join(directorio, 'eval_*.json'))):
        nm = os.path.basename(p)[len('eval_'):-len('.json')]
        if re.search('_2026\\d{4}_\\d{4}$', nm):
            continue
        out[nm] = json.load(open(p))
    return out

def cargar_perseed(directorio=OUT_DIR):
    tabla, probs = ([], {})
    for p in sorted(glob.glob(os.path.join(directorio, 'perseed_*.csv'))):
        tabla.append(pd.read_csv(p))
    for p in sorted(glob.glob(os.path.join(directorio, 'perseed_*.npz'))):
        nm = re.sub('_s\\d+$', '', os.path.basename(p)[len('perseed_'):-len('.npz')])
        z = np.load(p)
        P, T = (z['test_probs'].astype(np.float64), z['thrs'].astype(np.float64))
        if nm in probs:
            probs[nm]['P'] = np.vstack([probs[nm]['P'], P])
            probs[nm]['T'] = np.concatenate([probs[nm]['T'], T])
        else:
            probs[nm] = dict(P=P, T=T, y=z['y_te'].astype(int), is_a=z['is_group_a'].astype(bool))
    df = pd.concat(tabla, ignore_index=True) if tabla else pd.DataFrame()
    if len(df):
        df = df.drop_duplicates(subset=['metodo', 'seed', 'subset'], keep='last')
    return (df, probs)

def build_replication(evals, perseed):
    rows = []
    for nm in sorted(evals):
        e = evals[nm]
        ps = perseed[perseed['metodo'] == nm] if len(perseed) else pd.DataFrame()
        for s in SUBSETS:
            ci = e.get('subconjuntos', {}).get(s)
            if not ci:
                continue
            p, c = (ci['point'], ci['ci95'])
            d = ps[ps['subset'] == s] if len(ps) else pd.DataFrame()
            row = dict(method=nm, etiqueta=e.get('descripcion', '')[:60], subset=s, n=ci['n'], macro_f1=p['f1'], ci_low=c['f1'][0], ci_high=c['f1'][1], mcc=p['mcc'], mcc_ci_low=c['mcc'][0], mcc_ci_high=c['mcc'][1], auc=p['auc'], sens=p['sens'], spec=p['spec'], accuracy=p['acc'], TP=ci['confusion']['TP'], FN=ci['confusion']['FN'], FP=ci['confusion']['FP'], TN=ci['confusion']['TN'], cv_mcc_oof=e.get('cv_mcc_oof'), thr=e.get('thr_honesto'), seed=e.get('provenance', {}).get('seed'), search_budget=e.get('search_budget'), notes=e.get('descripcion', ''))
            if len(d):
                cv = ps.drop_duplicates(subset=['seed'])['cv_mcc']
                row.update(n_seeds=len(d), f1_mean_seeds=d['f1'].mean(), f1_sd_seeds=d['f1'].std(ddof=1), mcc_mean_seeds=d['mcc'].mean(), mcc_sd_seeds=d['mcc'].std(ddof=1), auc_mean_seeds=d['auc'].mean(), auc_sd_seeds=d['auc'].std(ddof=1), cv_mcc_mean_seeds=cv.mean(), cv_mcc_sd_seeds=cv.std(ddof=1))
            rows.append(row)
    return pd.DataFrame(rows)

def build_paired(evals, probs):
    rows = []
    for nm in sorted(evals):
        for key, blk in evals[nm].get('pareado', {}).items():
            for r in blk.get('filas', []):
                rows.append(dict(r, alcance='corrida_unica'))
    if REF_SEMILLAS in probs:
        y = probs[REF_SEMILLAS]['y']
        is_a = probs[REF_SEMILLAS]['is_a']
        masks = {'grupo_A': is_a, 'test_completo': np.ones(len(y), bool), 'grupo_B': ~is_a}
        for sub in SUBSETS:
            m = masks[sub]
            ym = y[m]
            if len(set(ym.tolist())) < 2:
                continue
            PA, TA = (probs[REF_SEMILLAS]['P'][:, m], probs[REF_SEMILLAS]['T'])
            for nm in sorted(probs):
                if nm == REF_SEMILLAS:
                    continue
                PB, TB = (probs[nm]['P'][:, m], probs[nm]['T'])
                rng = np.random.default_rng(SEED)
                N = len(ym)

                def f1s(yy, pp, tt):
                    return f1_score(yy, (pp >= tt).astype(int), average='macro')
                punto = np.mean([f1s(ym, PA[i], TA[i]) for i in range(len(TA))]) - np.mean([f1s(ym, PB[i], TB[i]) for i in range(len(TB))])
                dd = np.empty(N_BOOT)
                for b in range(N_BOOT):
                    ix = rng.integers(0, N, N)
                    ia, ib = (rng.integers(0, len(TA)), rng.integers(0, len(TB)))
                    dd[b] = f1s(ym[ix], PA[ia][ix], TA[ia]) - f1s(ym[ix], PB[ib][ix], TB[ib])
                lo, hi = np.percentile(dd, [2.5, 97.5])
                rows.append(dict(method_a=REF_SEMILLAS, method_b=nm, metric='macro_f1', delta=punto, ci_low=lo, ci_high=hi, p_gt_zero=float((dd > 0).mean()), test_name=f'paired_bootstrap_{N_BOOT}_semillas', p_value='', subset=sub, alcance=f'10_semillas (A={len(TA)}, B={len(TB)})'))
    return pd.DataFrame(rows)

def main(args=None):
    evals = cargar_evals()
    if not evals:
        raise SystemExit('No hay eval_*.json en runs/sota todavía.')
    perseed, probs = cargar_perseed()
    _, probs_ref = cargar_perseed(PRINCIPAL)
    if REF_SEMILLAS in probs_ref:
        probs[REF_SEMILLAS] = probs_ref[REF_SEMILLAS]
    df = build_replication(evals, perseed)
    dfp = build_paired(evals, probs)
    for path, d in ((os.path.join(OUT_DIR, 'sota_replication.csv'), df), (os.path.join(OUT_DIR, 'paired_tests_sota.csv'), dfp)):
        _respaldar(path)
        d.to_csv(path, index=False, float_format='%.6f')
        print(f'  -> {os.path.relpath(path, _DIR)}  ({len(d)} filas)')
    print('\n  Resumen rápido (grupo A):')
    ga = df[df['subset'] == 'grupo_A']
    cols = [c for c in ('method', 'macro_f1', 'f1_mean_seeds', 'f1_sd_seeds', 'mcc', 'auc', 'cv_mcc_oof', 'search_budget') if c in ga.columns]
    print(ga[cols].to_string(index=False))
    return (df, dfp)
if __name__ == '__main__':
    main()
