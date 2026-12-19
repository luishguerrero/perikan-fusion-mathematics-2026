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
ap.add_argument('--variantes', default='stats,attn,attnkan')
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
AT = os.path.join(K.S20, 'attn')
p181 = json.load(open(os.path.join(R2, 'S16', 'ganador.json')))
p181 = p181.get('best_params', p181)
hc = head_de(p181, 'KAN')
CA = {}
for s in ('dev', 'test', 'luna'):
    CA[s] = {k: np.load(os.path.join(AT, f'{s}_{k}.npy'), mmap_mode='r') for k in ('L1', 'L2', 'M1', 'M2', 'C', 'O1')}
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

class Cabeza(nn.Module):

    def __init__(self, var, sf, d=64, q=4):
        super().__init__()
        torch.manual_seed(sf)
        self.var = var
        if var == 'stats':
            self.bn = nn.BatchNorm1d(4 * (96 + 192), affine=False)
            self.kan = make_classifier(hc, 4 * (96 + 192), torch.device('cpu'), seed=sf)
        else:
            if var == 'attn':
                self.p1, self.p2 = (nn.Linear(96, d), nn.Linear(192, d))
            else:
                self.p1, self.p2 = (nn.Sequential(nn.LayerNorm(96), BSplineKANLayer(96, d, 1, 2)), nn.Sequential(nn.LayerNorm(192), BSplineKANLayer(192, d, 1, 2)))
            self.pe = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, d))
            self.qs = nn.Parameter(torch.randn(q, d) * 0.02)
            self.mha = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
            self.kan = make_classifier(hc, q * d, torch.device('cpu'), seed=sf)
        centra(self)

    def forward(self, L1, L2, M1, M2, P1, P2, drop=0.0):
        if self.var == 'stats':
            fe = []
            for L, M in ((L1, M1), (L2, M2)):
                ring = (F.max_pool3d(M, 3, 1, 1) - M).clamp(min=0)
                fe += [*st(L, M), *st(L, ring)]
            return self.kan(self.bn(torch.cat(fe, 1)))
        b = L1.shape[0]
        toks = []
        for L, M, P, proj, lv in ((L1, M1, P1, self.p1, 0), (L2, M2, P2, self.p2, 1)):
            ring = (F.max_pool3d(M, 3, 1, 1) - M).clamp(min=0)
            reg = torch.stack([M, ring, 1 - M - ring], -1).reshape(b, 1728, 3)
            lvl = torch.zeros(b, 1728, 2, device=D_)
            lvl[..., lv] = 1
            f = L.flatten(2).transpose(1, 2)
            toks.append(proj(f.reshape(-1, f.shape[-1])).reshape(b, 1728, -1) + self.pe(torch.cat([P, reg, lvl], -1)))
        T = torch.cat(toks, 1)
        kpm = None
        if drop > 0:
            kpm = torch.rand(b, T.shape[1], device=D_) < drop
        o, _ = self.mha(self.qs.unsqueeze(0).expand(b, -1, -1), T, T, key_padding_mask=kpm)
        return self.kan(o.reshape(b, -1))

def a_gpu(s, idx):
    c = CA[s]
    return {k: torch.from_numpy(np.asarray(c[k][idx], np.float32 if k in ('C', 'O1') else None)).to(D_) for k in ('L1', 'L2', 'M1', 'M2', 'C', 'O1')}

@torch.no_grad()
def predice(model, s, idx, bs=32):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        B = {k: v[torch.from_numpy(j).to(D_)] for k, v in GD.items()} if s == 'dev' else a_gpu(s, j)
        out.append(torch.softmax(model(*lote(B, False)).float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out).astype(np.float64)

def entrena(var, sf, k):
    torch.manual_seed(sf)
    np.random.seed(sf)
    kn = (k + 1) % 5
    es_idx = folds[kn][1]
    tr_idx = np.sort(np.setdiff1d(folds[k][0], es_idx))
    ytr = yd[tr_idx]
    model = Cabeza(var, sf).to(D_)
    kan_ids = {id(p) for p in model.kan.parameters()}
    opt = torch.optim.AdamW([dict(params=[p for p in model.parameters() if id(p) not in kan_ids], lr=0.001, weight_decay=0.01, base=0.001), dict(params=list(model.kan.parameters()), lr=0.001, weight_decay=float(p181['wd']), base=0.001)])
    pw = torch.tensor([1.0, float((ytr == 0).sum() / max((ytr == 1).sum(), 1))], dtype=torch.float32, device=D_)
    g = torch.Generator()
    g.manual_seed(sf)
    bs = 32 if var == 'attnkan' else 64
    spe = max(len(tr_idx) // bs, 1)
    best, be, bst, sin, paso = (-2.0, 0, None, 0, 0)
    for ep in range(1, 121):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), generator=g).numpy()]
        for bi in range(spe):
            e = paso / spe
            mult = 0.1 + 0.9 * e / 5 if e < 5 else 0.5 * (1 + math.cos(math.pi * min(e - 5, 115) / 115))
            for gr in opt.param_groups:
                gr['lr'] = gr['base'] * mult
            j = torch.from_numpy(perm[bi * bs:(bi + 1) * bs]).to(D_)
            B = {kk: v[j] for kk, v in GD.items()}
            loss = F.cross_entropy(model(*lote(B, True, g), drop=0.15).float(), torch.from_numpy(yd[perm[bi * bs:(bi + 1) * bs]]).long().to(D_), weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            paso += 1
            if a.humo and paso >= 5:
                return (model, 0)
        pv = predice(model, 'dev', es_idx)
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
        p = predice(m_, 'test', np.arange(8))
        print(f'  humo {var}: {time.time() - t:.1f}s · memoria pico {torch.cuda.max_memory_allocated(D_) / 2 ** 30:.1f} GiB · p={np.round(p[:3], 3)}', flush=True)
    sys.exit(0)
seeds = [int(x) for x in a.seeds.split(',')]
NL = len(CA['luna']['C'])
t00 = time.time()
for var in a.variantes.split(','):
    f_out = os.path.join(AT, f'pred_{var}.npz')
    if os.path.exists(f_out):
        print(f'  ya existe {f_out}', flush=True)
        continue
    O = np.full((len(seeds), len(yd)), np.nan)
    T = np.zeros((len(seeds), 225))
    L = np.zeros((len(seeds), NL))
    EP = []
    for i, s in enumerate(seeds):
        for k in range(5):
            m_, be = entrena(var, 1000 * s + k, k)
            EP.append(be)
            O[i, folds[k][1]] = predice(m_, 'dev', folds[k][1])
            T[i] += predice(m_, 'test', np.arange(225)) / 5
            L[i] += predice(m_, 'luna', np.arange(NL)) / 5
            del m_
            torch.cuda.empty_cache()
        print(f'  {var} semilla {s} lista ({(time.time() - t00) / 60:.1f} min)', flush=True)
    np.savez(f_out, oof=O, test=T, luna=L, seeds=np.array(seeds), best_ep=np.array(EP))
from stats_paired import find_opt_thr
umbral = lambda o: float(np.mean([find_opt_thr(yd[vl], o[vl]) for _, vl in folds]))
P = {v: np.load(os.path.join(AT, f'pred_{v}.npz'))['oof'].mean(0) for v in a.variantes.split(',')}
met = lambda o, th, b=slice(None): np.array([matthews_corrcoef(yd[b], (o[b] >= th).astype(int)), roc_auc_score(yd[b], o[b])])
rng = np.random.default_rng(0)
BB = [rng.integers(0, len(yd), len(yd)) for _ in range(2000)]
filas = []
for v, o in P.items():
    th = umbral(o)
    m = met(o, th)
    f = dict(variante=v, mcc_oof=m[0], auc_oof=m[1], auc144=roc_auc_score(yd[K.IO], o[K.IO]))
    if v != 'stats' and 'stats' in P:
        o0 = P['stats']
        t0 = umbral(o0)
        d = np.array([met(o, th, b) - met(o0, t0, b) for b in BB])
        d144 = [roc_auc_score(yd[b], o[b]) - roc_auc_score(yd[b], o0[b]) for b in K.BO[:2000]]
        f.update(d_mcc=m[0] - met(o0, t0)[0], d_mcc_ic=np.round(np.percentile(d[:, 0], [2.5, 97.5]), 3).tolist(), d_auc=m[1] - met(o0, t0)[1], d_auc_ic=np.round(np.percentile(d[:, 1], [2.5, 97.5]), 3).tolist(), d_144=f['auc144'] - roc_auc_score(yd[K.IO], o0[K.IO]), d_144_ic=np.round(np.percentile(d144, [2.5, 97.5]), 3).tolist())
    filas.append(f)
import pandas as pd
T = pd.DataFrame(filas)
T.to_csv(os.path.join(AT, 'cribado.csv'), index=False)
pd.set_option('display.width', 220)
print(T.round(4).to_string(index=False), flush=True)
print('ATTN_CRIBADO_LISTO', flush=True)
