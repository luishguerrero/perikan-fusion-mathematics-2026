import argparse, json, math, os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
R2 = os.path.join(SW, 'runs', 'revision_R2_20260916')
sys.path.insert(0, os.path.join(R2, 'code'))
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
ap = argparse.ArgumentParser()
ap.add_argument('--device', default='cuda:1')
ap.add_argument('--variantes', default='stats,margen,sectores,orden_sup,blanda')
ap.add_argument('--seeds', default='0,1,2')
ap.add_argument('--humo', action='store_true')
a = ap.parse_args()
import comun_r5 as K
from celdas_r2 import head_de
from benchmark_pooling_methods import make_classifier
from run_top5_benchmark import BSplineKANLayer
from sklearn.metrics import matthews_corrcoef, roc_auc_score
yd, folds = (K.yd, K.folds)
D_ = torch.device(a.device)
AT0 = os.path.join(K.S20, 'attn')
AT = os.path.join(AT0, 'pool')
os.makedirs(AT, exist_ok=True)
p181 = json.load(open(os.path.join(R2, 'S16', 'ganador.json')))
p181 = p181.get('best_params', p181)
hc = head_de(p181, 'KAN')
CA = {}
for s in ('dev', 'test', 'luna'):
    CA[s] = {k: np.load(os.path.join(AT0, f'{s}_{k}.npy'), mmap_mode='r') for k in ('L1', 'L2', 'M1', 'M2', 'C', 'O1')}
GD = {k: torch.from_numpy(np.asarray(CA['dev'][k])).to(D_) for k in ('L1', 'L2', 'M1', 'M2')}
GD['C'] = torch.from_numpy(np.asarray(CA['dev']['C'], np.float32)).to(D_)
GD['O1'] = torch.from_numpy(np.asarray(CA['dev']['O1'], np.float32)).to(D_)
IX = torch.stack(torch.meshgrid(*[torch.arange(12, dtype=torch.float32)] * 3, indexing='ij'), -1).reshape(-1, 3).to(D_)

def centra(mod, R=3.0):
    for m in mod.modules():
        if isinstance(m, BSplineKANLayer):
            G, k = (m.grid_size, m.spline_order)
            h = 2.0 * R / G
            m.grid.copy_((torch.arange(-k, G + k + 1, dtype=torch.float32) * h - R).unsqueeze(0).expand(m.input_dim, -1).to(m.grid.device))
        elif hasattr(m, '_kan'):
            centra(m._kan, R)

def st(v, m):
    den = m.sum(dim=(2, 3, 4)).clamp(min=1.0)
    mu = (v * m).sum(dim=(2, 3, 4)) / den
    return (mu, ((v * v * m).sum(dim=(2, 3, 4)) / den - mu * mu).clamp(min=1e-10).sqrt())

def lote(B, aug, g=None):
    L1, L2, M1, M2 = (B['L1'].float(), B['L2'].float(), B['M1'].float().unsqueeze(1), B['M2'].float().unsqueeze(1))
    P1 = ((B['O1'].unsqueeze(1) + IX.unsqueeze(0)) * 4 + 1.5 - B['C'].unsqueeze(1)) / 48.0
    P2 = (IX.unsqueeze(0) * 8 + 3.5 - B['C'].unsqueeze(1)) / 48.0
    if aug:
        for ax in range(3):
            if torch.rand(1, generator=g).item() < 0.5:
                L1, L2, M1, M2 = (t.flip(ax + 2) for t in (L1, L2, M1, M2))
                s_ = torch.ones(3, device=D_)
                s_[ax] = -1
                P1 = (P1.reshape(-1, 12, 12, 12, 3).flip(ax + 1) * s_).reshape(-1, 1728, 3)
                P2 = (P2.reshape(-1, 12, 12, 12, 3).flip(ax + 1) * s_).reshape(-1, 1728, 3)
    return (L1, L2, M1, M2, P1, P2)
_PM = np.load(os.path.join(K.S20, 'parches', 'dev_pm.npy'), mmap_mode='r')
S1, S2 = ([], [])
for i0 in range(0, len(_PM), 64):
    m = torch.from_numpy(np.asarray(_PM[i0:i0 + 64], np.float32)).unsqueeze(1)
    a1 = F.avg_pool3d(m, 4)
    a2 = F.avg_pool3d(m, 8)
    O = np.asarray(CA['dev']['O1'][i0:i0 + 64], int)
    S1.append(torch.stack([a1[b, 0, o[0]:o[0] + 12, o[1]:o[1] + 12, o[2]:o[2] + 12] for b, o in enumerate(O)]))
    S2.append(a2[:, 0])
GD['S1'], GD['S2'] = (torch.cat(S1).to(D_), torch.cat(S2).to(D_))
del _PM
_ok = ((GD['S1'] > 0).float() == GD['M1'].float()).float().mean().item()
print(f'control: máscara blanda > 0 coincide con la binaria del nivel 1 en {_ok:.4f} de las celdas', flush=True)
assert _ok > 0.99, 'la máscara blanda no coincide con la binaria'

def er(M):
    return 1 - F.max_pool3d(1 - M, 3, 1, 1)

def sect(L, ring, cen):
    yy, xx = (IX[:, 1].reshape(12, 12, 12), IX[:, 2].reshape(12, 12, 12))
    ang = torch.atan2(yy.unsqueeze(0) - cen[:, 1, None, None, None], xx.unsqueeze(0) - cen[:, 2, None, None, None])
    sec = ((ang + math.pi) / (2 * math.pi) * 8).long().clamp(0, 7)
    out = []
    for q in range(8):
        w = ring * (sec == q).float().unsqueeze(1)
        den = w.sum(dim=(2, 3, 4)).clamp(min=1.0)
        out.append((L * w).sum(dim=(2, 3, 4)) / den)
    S = torch.stack(out, -1)
    return (S.std(-1), S.max(-1).values - S.min(-1).values)

def cuant(L, M):
    b, c = L.shape[:2]
    X = L.flatten(2)
    W = M.flatten(2).expand(b, c, -1) > 0
    Xn = torch.where(W, X, torch.full_like(X, float('nan')))
    q = torch.nanquantile(Xn, torch.tensor([0.1, 0.9], device=X.device), dim=2)
    mx = torch.where(W, X, torch.full_like(X, -10000.0)).max(2).values
    return [torch.nan_to_num(q[0]), torch.nan_to_num(q[1]), torch.where(mx < -1000.0, torch.zeros_like(mx), mx)]
DIM = {'stats': 4, 'margen': 6, 'sectores': 6, 'orden_sup': 10, 'blanda': 4}

class Cabeza(nn.Module):

    def __init__(self, var, sf):
        super().__init__()
        torch.manual_seed(sf)
        self.var = var
        n = DIM[var] * (96 + 192)
        self.bn = nn.BatchNorm1d(n, affine=False)
        self.kan = make_classifier(hc, n, torch.device('cpu'), seed=sf)
        centra(self)

    def forward(self, L1, L2, M1, M2, P1, P2, S1=None, S2=None, C1=None, C2=None):
        fe = []
        for L, M, Sb, cen in ((L1, M1, S1, C1), (L2, M2, S2, C2)):
            if self.var == 'blanda':
                M = Sb.unsqueeze(1)
            ring = (F.max_pool3d(M, 3, 1, 1) - M).clamp(min=0)
            if self.var == 'margen':
                E = er(M)
                fe += [*st(L, E), *st(L, (M - E).clamp(min=0)), *st(L, ring)]
            else:
                fe += [*st(L, M), *st(L, ring)]
            if self.var == 'sectores':
                fe += [*sect(L, ring, cen)]
            if self.var == 'orden_sup':
                fe += cuant(L, M) + cuant(L, ring)
        return self.kan(self.bn(torch.cat(fe, 1)))

def lote2(B, aug, g=None):
    L1, L2, M1, M2, P1, P2 = lote(B, False)
    S1, S2 = (B['S1'].float(), B['S2'].float())
    C2 = (B['C'] - 3.5) / 8.0
    C1 = (B['C'] - 1.5) / 4.0 - B['O1']
    if aug:
        for ax in range(3):
            if torch.rand(1, generator=g).item() < 0.5:
                L1, L2, M1, M2 = (t.flip(ax + 2) for t in (L1, L2, M1, M2))
                S1, S2 = (S1.flip(ax + 1), S2.flip(ax + 1))
                C1 = C1.clone()
                C2 = C2.clone()
                C1[:, ax] = 11 - C1[:, ax]
                C2[:, ax] = 11 - C2[:, ax]
    return (L1, L2, M1, M2, P1, P2, S1, S2, C1, C2)

@torch.no_grad()
def predice(model, idx, bs=32):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        j = torch.from_numpy(idx[i:i + bs]).to(D_)
        B = {k: v[j] for k, v in GD.items()}
        out.append(torch.softmax(model(*lote2(B, False)).float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out).astype(np.float64)

def entrena(var, sf, k):
    torch.manual_seed(sf)
    np.random.seed(sf)
    kn = (k + 1) % 5
    es_idx = folds[kn][1]
    tr_idx = np.sort(np.setdiff1d(folds[k][0], es_idx))
    ytr = yd[tr_idx]
    model = Cabeza(var, sf).to(D_)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=float(p181['wd']))
    pw = torch.tensor([1.0, float((ytr == 0).sum() / max((ytr == 1).sum(), 1))], dtype=torch.float32, device=D_)
    g = torch.Generator()
    g.manual_seed(sf)
    bs = 64
    spe = max(len(tr_idx) // bs, 1)
    best, be, bst, sin, paso = (-2.0, 0, None, 0, 0)
    for ep in range(1, 121):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), generator=g).numpy()]
        for bi in range(spe):
            e = paso / spe
            mult = 0.1 + 0.9 * e / 5 if e < 5 else 0.5 * (1 + math.cos(math.pi * min(e - 5, 115) / 115))
            for gr in opt.param_groups:
                gr['lr'] = 0.001 * mult
            j = torch.from_numpy(perm[bi * bs:(bi + 1) * bs]).to(D_)
            B = {kk: v[j] for kk, v in GD.items()}
            loss = F.cross_entropy(model(*lote2(B, True, g)).float(), torch.from_numpy(yd[perm[bi * bs:(bi + 1) * bs]]).long().to(D_), weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            paso += 1
            if a.humo and paso >= 5:
                return (model, 0)
        pv = predice(model, es_idx)
        pr = (pv >= 0.5).astype(int)
        mcc = float(matthews_corrcoef(yd[es_idx], pr)) if len(set(pr)) > 1 else 0.0
        if mcc > best:
            best, be, sin = (mcc, ep, 0)
            bst = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        else:
            sin += 1
        if sin >= 15:
            break
    model.load_state_dict(bst)
    return (model, be)
if a.humo:
    for var in a.variantes.split(','):
        t = time.time()
        m_, _ = entrena(var, 0, 0)
        p = predice(m_, np.arange(8))
        print(f'  humo {var}: {time.time() - t:.1f}s · memoria pico {torch.cuda.max_memory_allocated(D_) / 2 ** 30:.1f} GiB · p={np.round(p[:3], 3)}', flush=True)
    sys.exit(0)
seeds = [int(x) for x in a.seeds.split(',')]
t00 = time.time()
for var in a.variantes.split(','):
    f_out = os.path.join(AT, f'pred_{var}.npz')
    if os.path.exists(f_out):
        print(f'  ya existe {f_out}', flush=True)
        continue
    O = np.full((len(seeds), len(yd)), np.nan)
    EP = []
    for i, s in enumerate(seeds):
        for k in range(5):
            m_, be = entrena(var, 1000 * s + k, k)
            EP.append(be)
            O[i, folds[k][1]] = predice(m_, folds[k][1])
            del m_
            torch.cuda.empty_cache()
        print(f'  {var} semilla {s} lista ({(time.time() - t00) / 60:.1f} min)', flush=True)
    np.savez(f_out, oof=O, seeds=np.array(seeds), best_ep=np.array(EP))
import pandas as pd
from stats_paired import find_opt_thr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
umbral = lambda o: float(np.mean([find_opt_thr(yd[vl], o[vl]) for _, vl in folds]))
logit = lambda p: np.log(np.clip(p, 1e-06, 1 - 1e-06) / (1 - np.clip(p, 1e-06, 1 - 1e-06)))
CT = np.load(os.path.join(K.S20, 'reenvio', 'ctfm_aug', 'sonda_aug32_oof.npz'))['oof']
RA = K.referencia('A_radiomics_RF')['oof'].mean(0)

def fusion(pk):
    X = np.column_stack([logit(pk), logit(CT), logit(RA)])
    o = np.zeros(len(yd))
    for trn, vl in folds:
        o[vl] = make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2, extrapolation='linear'), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced')).fit(X[trn], yd[trn]).predict_proba(X[vl])[:, 1]
    return o
P = {v: np.load(os.path.join(AT, f'pred_{v}.npz'))['oof'].mean(0) for v in a.variantes.split(',')}
met = lambda o, th, b=slice(None): np.array([matthews_corrcoef(yd[b], (o[b] >= th).astype(int)), roc_auc_score(yd[b], o[b])])
rng = np.random.default_rng(0)
BB = [rng.integers(0, len(yd), len(yd)) for _ in range(2000)]
filas = []
for nivel in ('cabeza_sola', 'fusion'):
    V = P if nivel == 'cabeza_sola' else {v: fusion(o) for v, o in P.items()}
    o0 = V['stats']
    t0 = umbral(o0)
    m0 = met(o0, t0)
    a0 = roc_auc_score(yd[K.IO], o0[K.IO])
    for v, o in V.items():
        th = umbral(o)
        m = met(o, th)
        f = dict(nivel=nivel, variante=v, mcc_oof=m[0], auc_oof=m[1], auc144=roc_auc_score(yd[K.IO], o[K.IO]))
        if v != 'stats':
            d = np.array([met(o, th, b) - met(o0, t0, b) for b in BB])
            d144 = [roc_auc_score(yd[b], o[b]) - roc_auc_score(yd[b], o0[b]) for b in K.BO[:2000]]
            f.update(d_mcc=m[0] - m0[0], d_mcc_ic=np.round(np.percentile(d[:, 0], [2.5, 97.5]), 3).tolist(), d_auc=m[1] - m0[1], d_auc_ic=np.round(np.percentile(d[:, 1], [2.5, 97.5]), 3).tolist(), d_144=f['auc144'] - a0, d_144_ic=np.round(np.percentile(d144, [2.5, 97.5]), 3).tolist())
        filas.append(f)
T = pd.DataFrame(filas)
T.to_csv(os.path.join(AT, 'cribado.csv'), index=False)
pd.set_option('display.width', 260)
print(T.round(3).to_string(index=False), flush=True)
print('POOL_CRIBADO_LISTO', flush=True)
