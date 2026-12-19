import os, json, argparse
import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score, confusion_matrix, accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ap = argparse.ArgumentParser()
ap.add_argument('--study', default='MHA-4h')
ap.add_argument('--in-dir', default='runs/pooling_optuna')
ap.add_argument('--out-dir', default='figs_pooling_doc')
ap.add_argument('--n-boot', type=int, default=5000)
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
d = os.path.join(a.in_dir, a.study)
z = np.load(os.path.join(d, 'best_probs.npz'))
p = z['test_probs'].astype(np.float64)
y = z['y_te'].astype(int)
bj = json.load(open(os.path.join(d, 'best.json')))
thr = float(np.mean(bj['fold_thrs']))

def mset(y_, p_, t):
    pred = (p_ >= t).astype(int)
    out = {'f1': f1_score(y_, pred, average='macro'), 'acc': accuracy_score(y_, pred)}
    out['mcc'] = matthews_corrcoef(y_, pred) if len(set(pred)) > 1 and len(set(y_)) > 1 else np.nan
    out['auc'] = roc_auc_score(y_, p_) if len(set(y_)) > 1 else np.nan
    tn, fp, fn, tp = confusion_matrix(y_, pred, labels=[0, 1]).ravel()
    out['sens'] = tp / (tp + fn) if tp + fn else np.nan
    out['spec'] = tn / (tn + fp) if tn + fp else np.nan
    return out
pt = mset(y, p, thr)
pred = (p >= thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
rng = np.random.default_rng(a.seed)
N = len(y)
METR = ('f1', 'mcc', 'auc', 'acc', 'sens', 'spec')
acc = {m: [] for m in METR}
for _ in range(a.n_boot):
    idx = rng.integers(0, N, N)
    ms = mset(y[idx], p[idx], thr)
    for m in METR:
        if not np.isnan(ms[m]):
            acc[m].append(ms[m])
ci = {m: (float(np.percentile(acc[m], 2.5)), float(np.percentile(acc[m], 97.5))) for m in METR}
res = {'study': a.study, 'trial_1_params': bj['best_params'], 'thr_honesto': round(thr, 4), 'n_test': int(N), 'n_boot': a.n_boot, 'point': {m: round(float(pt[m]), 4) for m in METR}, 'ci95': {m: [round(ci[m][0], 4), round(ci[m][1], 4)] for m in METR}, 'confusion': {'TP': int(tp), 'FN': int(fn), 'FP': int(fp), 'TN': int(tn)}}
with open(os.path.join(a.in_dir, f'winner_{a.study}_ci_confusion.json'), 'w') as f:
    json.dump(res, f, indent=2)
print(f'=== GANADOR {a.study}  (umbral honesto={thr:.4f}, test N={N}, {a.n_boot} boots) ===')
LBL = {'f1': 'F1-macro', 'mcc': 'MCC', 'auc': 'AUC', 'acc': 'Exactitud', 'sens': 'Sensibilidad', 'spec': 'Especificidad'}
for m in METR:
    print(f'  {LBL[m]:<14} {pt[m]:.4f}  IC95% [{ci[m][0]:.4f}, {ci[m][1]:.4f}]')
print(f'  Matriz confusión: TP={tp} FN={fn} FP={fp} TN={tn}')
cm = np.array([[tp, fn], [fp, tn]])
fig, ax = plt.subplots(figsize=(4.2, 4.0))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Pred. Maligno', 'Pred. Benigno'])
ax.set_yticklabels(['Real Maligno', 'Real Benigno'])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=15, fontweight='bold')
ax.set_title(f'Matriz de confusión — {a.study}\n(test @ umbral honesto {thr:.3f})', fontsize=10)
fig.tight_layout()
base = os.path.join(a.out_dir, f'pool_confusion_{a.study}')
fig.savefig(base + '.pdf', dpi=300)
fig.savefig(base + '.png', dpi=300)
print(f'  figura -> {base}.{{pdf,png}}')
print(f"  json   -> {os.path.join(a.in_dir, f'winner_{a.study}_ci_confusion.json')}")
