import numpy as np
from sklearn.metrics import roc_auc_score
pct = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
pval = lambda v: float(min(1.0, 2 * min((np.asarray(v) <= 0).mean(), (np.asarray(v) >= 0).mean())))
NB = 5000

def evalua(y, pid, d, PC3, PMT, tol=1.0, tol_s=0.5):
    y = np.asarray(y).astype(int)
    pid = np.asarray(pid).astype(str)
    d = np.asarray(d, float)
    N = len(y)
    S = {'C3': PC3.mean((0, 1)), 'MT-Net': PMT.mean((0, 1)), 'diámetro': d}
    ok = np.isfinite(d)
    todos = np.ones(N, bool)
    mfull = {'C3': todos, 'MT-Net': todos, 'diámetro': ok}
    up, inv = np.unique(pid, return_inverse=True)
    rng = np.random.default_rng(11)
    W = [np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up))[inv].astype(float) for _ in range(NB)]

    def pares(t):
        return np.where((y[:, None] == 1) & (y[None, :] == 0) & ok[:, None] & ok[None, :] & (np.abs(d[:, None] - d[None, :]) <= t))

    def ind(s, CI, CJ):
        x = s[CI] - s[CJ]
        return (x > 0) + 0.5 * (x == 0)

    def auc_w(s, w, m):
        m = m & (w > 0)
        return roc_auc_score(y[m], s[m], sample_weight=w[m]) if 0 < y[m].sum() < m.sum() else np.nan
    CI, CJ = pares(tol)
    IND = {n: ind(s, CI, CJ) for n, s in S.items()}
    BW = [b for b in (w[CI] * w[CJ] for w in W) if b.sum() > 0]
    BP = {n: np.array([np.average(IND[n], weights=b) for b in BW]) for n in S}
    BF = {n: np.array([auc_w(S[n], w, mfull[n]) for w in W]) for n in S}
    filas, difs, sens = ([], [], [])
    for n, s in S.items():
        m = mfull[n]
        bf = BF[n][np.isfinite(BF[n])]
        filas.append(dict(metodo=n, n=int(m.sum()), malignos=int(y[m].sum()), auc=float(roc_auc_score(y[m], s[m])), lo=pct(bf)[0], hi=pct(bf)[1], pares=int(len(CI)), auc_pares=float(IND[n].mean()), lo_pares=pct(BP[n])[0], hi_pares=pct(BP[n])[1]))
    for a, b in (('C3', 'MT-Net'), ('C3', 'diámetro'), ('MT-Net', 'diámetro')):
        dp = BP[a] - BP[b]
        lo, hi = pct(dp)
        mm = mfull[a] & mfull[b]
        dfu = np.array([auc_w(S[a], w, mm) - auc_w(S[b], w, mm) for w in W])
        dfu = dfu[np.isfinite(dfu)]
        difs.append(dict(metodo=a, frente_a=b, d_pares=float(IND[a].mean() - IND[b].mean()), lo_pares=lo, hi_pares=hi, p_pares=pval(dp), veredicto_pares='superior' if lo > 0 else 'inferior' if hi < 0 else 'comparable', d_completo=float(roc_auc_score(y[mm], S[a][mm]) - roc_auc_score(y[mm], S[b][mm])), lo_completo=pct(dfu)[0], hi_completo=pct(dfu)[1], p_completo=pval(dfu), primaria=bool((a, b) == ('C3', 'MT-Net'))))
    CI5, CJ5 = pares(tol_s)
    BW5 = [b for b in (w[CI5] * w[CJ5] for w in W) if b.sum() > 0]
    x5 = ind(S['C3'], CI5, CJ5) - ind(S['MT-Net'], CI5, CJ5)
    b5 = np.array([np.average(x5, weights=b) for b in BW5])
    sens.append(dict(analisis=f'pares |Δd| <= {tol_s} mm', pares=int(len(CI5)), auc_C3=float(ind(S['C3'], CI5, CJ5).mean()), auc_MTNet=float(ind(S['MT-Net'], CI5, CJ5).mean()), d=float(x5.mean()), lo=pct(b5)[0], hi=pct(b5)[1]))
    mal = sorted(np.where((y == 1) & ok)[0], key=lambda i: d[i])
    ben = list(np.where((y == 0) & ok)[0])
    PO = []
    for i in mal:
        if not ben:
            break
        j = min(ben, key=lambda q: abs(d[q] - d[i]))
        if abs(d[j] - d[i]) <= tol_s:
            PO.append((i, j))
            ben.remove(j)
    PO = np.array(PO)
    IO = PO.ravel()
    r11 = np.random.default_rng(11)
    BO = [PO[r11.integers(0, len(PO), len(PO))].ravel() for _ in range(NB)]
    aO = lambda s, q: roc_auc_score(y[q], s[q])
    dO = np.array([aO(S['C3'], q) - aO(S['MT-Net'], q) for q in BO])
    sens.append(dict(analisis=f'1:1 voraz <= {tol_s} mm', pares=int(len(PO)), auc_C3=float(aO(S['C3'], IO)), auc_MTNet=float(aO(S['MT-Net'], IO)), d=float(aO(S['C3'], IO) - aO(S['MT-Net'], IO)), lo=pct(dO)[0], hi=pct(dO)[1]))
    for s in range(PC3.shape[0]):
        c, m_ = (PC3[s].mean(0), PMT[s].mean(0))
        sens.append(dict(analisis=f'semilla {s}', pares=int(len(CI)), auc_C3=float(ind(c, CI, CJ).mean()), auc_MTNet=float(ind(m_, CI, CJ).mean()), d=float((ind(c, CI, CJ) - ind(m_, CI, CJ)).mean())))
    res = dict(nodulos=int(N), malignos=int(y.sum()), pacientes=int(len(up)), sin_diametro=int((~ok).sum()), pares=int(len(CI)), malignos_en_pares=int(len(np.unique(CI))), benignos_en_pares=int(len(np.unique(CJ))), remuestreos_pares=len(BW), primaria=difs[0])
    return (filas, difs, sens, res)
