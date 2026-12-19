import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sota_test_ensemble_r2 as S
R2 = S.R2
y = S.y
rng = np.random.default_rng(7)
I = [rng.integers(0, len(y), len(y)) for _ in range(5000)]
I = [i for i in I if 0 < y[i].sum() < len(i)]
f = []
for n, P in S.M.items():
    E = np.mean(P, 0)
    b = [A(y[i], E[i]) for i in I]
    f.append(dict(metodo=n, auc=round(A(y, E), 4), ic_lo=round(np.percentile(b, 2.5), 4), ic_hi=round(np.percentile(b, 97.5), 4)))
pd.DataFrame(f).to_csv(f'{R2}/S16/sota_test_ensemble_ic.csv', index=False)
print(pd.DataFrame(f).to_string())
