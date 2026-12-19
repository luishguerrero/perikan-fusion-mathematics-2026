import numpy as np
from scipy import stats
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score, confusion_matrix, accuracy_score, roc_curve
N_BOOT_DEFAULT = 5000
SEED_DEFAULT = 42

def f1_at(y, p, thr):
    return f1_score(y, (np.asarray(p) >= thr).astype(int), average='macro')

def find_opt_thr(y, p):
    _, _, thrs = roc_curve(y, p)
    bm, bt = (-2.0, 0.5)
    for t in thrs:
        pd_ = (np.asarray(p) >= t).astype(int)
        if len(set(pd_)) < 2:
            continue
        try:
            m = matthews_corrcoef(y, pd_)
        except Exception:
            continue
        if m > bm:
            bm, bt = (m, float(t))
    return bt

def eval_metrics(y, p, thr=0.5):
    y = np.asarray(y)
    pd_ = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pd_, labels=[0, 1]).ravel()
    mcc = float(matthews_corrcoef(y, pd_)) if len(set(pd_)) > 1 else 0.0
    return dict(f1=float(f1_score(y, pd_, average='macro')), mcc=mcc, auc=float(roc_auc_score(y, p)) if len(set(y)) > 1 else 0.0, sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), acc=float((pd_ == y).mean()))

def assert_same_test(y_a, y_b, name_a='A', name_b='B'):
    ya, yb = (np.asarray(y_a).astype(int), np.asarray(y_b).astype(int))
    if ya.shape != yb.shape or not np.array_equal(ya, yb):
        raise RuntimeError(f"Los vectores de etiquetas de test de '{name_a}' y '{name_b}' no coinciden ({ya.shape} vs {yb.shape}). No se puede comparar de forma pareada: los parches no están en el mismo orden.")

def bootstrap_ci(y, p, thr, n_boot=N_BOOT_DEFAULT, seed=SEED_DEFAULT):

    def mset(y_, p_, t):
        pred = (p_ >= t).astype(int)
        out = {'f1': f1_score(y_, pred, average='macro'), 'acc': accuracy_score(y_, pred)}
        out['mcc'] = matthews_corrcoef(y_, pred) if len(set(pred)) > 1 and len(set(y_)) > 1 else np.nan
        out['auc'] = roc_auc_score(y_, p_) if len(set(y_)) > 1 else np.nan
        tn, fp, fn, tp = confusion_matrix(y_, pred, labels=[0, 1]).ravel()
        out['sens'] = tp / (tp + fn) if tp + fn else np.nan
        out['spec'] = tn / (tn + fp) if tn + fp else np.nan
        return out
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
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
    return dict(n=int(N), point={m: float(pt[m]) for m in METR}, ci95={m: [float(ci[m][0]), float(ci[m][1])] for m in METR}, confusion=dict(TP=int(tp), FN=int(fn), FP=int(fp), TN=int(tn)))

def paired_bootstrap_f1(y, p_a, thr_a, p_b, thr_b, n_boot=N_BOOT_DEFAULT, seed=SEED_DEFAULT):
    y = np.asarray(y).astype(int)
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)
    N = len(y)
    f1_a, f1_b = (f1_at(y, p_a, thr_a), f1_at(y, p_b, thr_b))
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, N, N)
        deltas[b] = f1_at(y[idx], p_a[idx], thr_a) - f1_at(y[idx], p_b[idx], thr_b)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return dict(n=int(N), f1_a=float(f1_a), f1_b=float(f1_b), delta=float(f1_a - f1_b), ci_low=float(lo), ci_high=float(hi), p_gt_zero=float((deltas > 0).mean()), includes_zero=bool(lo <= 0 <= hi))

def paired_bootstrap_metric(y, p_a, thr_a, p_b, thr_b, metric='mcc', n_boot=N_BOOT_DEFAULT, seed=SEED_DEFAULT):
    y = np.asarray(y).astype(int)
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)
    N = len(y)

    def val(y_, p_, t):
        if metric == 'auc':
            return roc_auc_score(y_, p_) if len(set(y_)) > 1 else np.nan
        pred = (p_ >= t).astype(int)
        if metric == 'mcc':
            return matthews_corrcoef(y_, pred) if len(set(pred)) > 1 and len(set(y_)) > 1 else np.nan
        if metric == 'acc':
            return accuracy_score(y_, pred)
        if metric == 'f1':
            return f1_score(y_, pred, average='macro')
        raise ValueError(metric)
    v_a, v_b = (val(y, p_a, thr_a), val(y, p_b, thr_b))
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, N, N)
        d = val(y[idx], p_a[idx], thr_a) - val(y[idx], p_b[idx], thr_b)
        if not np.isnan(d):
            deltas.append(d)
    deltas = np.asarray(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return dict(n=int(N), metric=metric, val_a=float(v_a), val_b=float(v_b), delta=float(v_a - v_b), ci_low=float(lo), ci_high=float(hi), p_gt_zero=float((deltas > 0).mean()), includes_zero=bool(lo <= 0 <= hi))

def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=np.float64)
    T2[J] = T
    return T2

def _fast_delong(preds_sorted_transposed, label_1_count):
    m = label_1_count
    n = preds_sorted_transposed.shape[1] - m
    pos = preds_sorted_transposed[:, :m]
    neg = preds_sorted_transposed[:, m:]
    k = preds_sorted_transposed.shape[0]
    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return (aucs, np.atleast_2d(delongcov))

def delong_test(y, p_a, p_b):
    y = np.asarray(y).astype(int)
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)
    if len(set(y.tolist())) < 2:
        raise RuntimeError('DeLong necesita ambas clases presentes.')
    order = (-y).argsort(kind='mergesort')
    label_1_count = int(y.sum())
    preds = np.vstack((p_a[order], p_b[order]))
    aucs, cov = _fast_delong(preds, label_1_count)
    var_diff = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    diff = float(aucs[0] - aucs[1])
    if var_diff <= 0:
        z = 0.0 if diff == 0 else np.inf * np.sign(diff)
        pval = 1.0 if diff == 0 else 0.0
        se = 0.0
    else:
        se = float(np.sqrt(var_diff))
        z = diff / se
        pval = float(2 * stats.norm.sf(abs(z)))
    return dict(auc_a=float(aucs[0]), auc_b=float(aucs[1]), delta=diff, se=se, z=float(z), p_value=pval, ci_low=float(diff - 1.959963985 * se), ci_high=float(diff + 1.959963985 * se))

def mcnemar_test(y, pred_a, pred_b):
    y = np.asarray(y).astype(int)
    a_ok = np.asarray(pred_a).astype(int) == y
    b_ok = np.asarray(pred_b).astype(int) == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    n_disc = b + c
    if n_disc == 0:
        return dict(b=b, c=c, n_discordant=0, statistic=0.0, p_exact=1.0, p_chi2=1.0, p_value=1.0, method='sin discordantes')
    try:
        p_exact = float(stats.binomtest(b, n_disc, 0.5).pvalue)
    except AttributeError:
        p_exact = float(stats.binom_test(b, n_disc, 0.5))
    chi2 = (abs(b - c) - 1) ** 2 / n_disc
    p_chi2 = float(stats.chi2.sf(chi2, 1))
    use_exact = n_disc < 25
    return dict(b=b, c=c, n_discordant=n_disc, statistic=float(chi2), p_exact=p_exact, p_chi2=p_chi2, p_value=p_exact if use_exact else p_chi2, method='binomial exacta' if use_exact else 'chi2 con corrección de continuidad')

def compare_methods(y, p_a, thr_a, p_b, thr_b, name_a, name_b, n_boot=N_BOOT_DEFAULT, seed=SEED_DEFAULT):
    boot_f1 = paired_bootstrap_f1(y, p_a, thr_a, p_b, thr_b, n_boot, seed)
    boot_mcc = paired_bootstrap_metric(y, p_a, thr_a, p_b, thr_b, 'mcc', n_boot, seed)
    dl = delong_test(y, p_a, p_b)
    mc = mcnemar_test(y, (np.asarray(p_a) >= thr_a).astype(int), (np.asarray(p_b) >= thr_b).astype(int))
    rows = [dict(method_a=name_a, method_b=name_b, metric='macro_f1', delta=boot_f1['delta'], ci_low=boot_f1['ci_low'], ci_high=boot_f1['ci_high'], p_gt_zero=boot_f1['p_gt_zero'], test_name='paired_bootstrap_5000', p_value=''), dict(method_a=name_a, method_b=name_b, metric='mcc', delta=boot_mcc['delta'], ci_low=boot_mcc['ci_low'], ci_high=boot_mcc['ci_high'], p_gt_zero=boot_mcc['p_gt_zero'], test_name='paired_bootstrap_5000', p_value=''), dict(method_a=name_a, method_b=name_b, metric='auc', delta=dl['delta'], ci_low=dl['ci_low'], ci_high=dl['ci_high'], p_gt_zero='', test_name='delong', p_value=dl['p_value']), dict(method_a=name_a, method_b=name_b, metric='accuracy_binarizada', delta=(mc['b'] - mc['c']) / len(y), ci_low='', ci_high='', p_gt_zero='', test_name=f"mcnemar[{mc['method']}]", p_value=mc['p_value'])]
    detail = dict(bootstrap_f1=boot_f1, bootstrap_mcc=boot_mcc, delong=dl, mcnemar=mc)
    return (rows, detail)
