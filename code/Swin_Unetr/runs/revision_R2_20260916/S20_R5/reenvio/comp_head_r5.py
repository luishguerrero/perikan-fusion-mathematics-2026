import argparse, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('--device', default='cuda:1')
ap.add_argument('--seeds', default='0,1,2')
ap.add_argument('--brazos', default='stats,complementaria,parcial')
ap.add_argument('--humo', action='store_true')
A = ap.parse_args()
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
R2 = os.path.join(SW, 'runs', 'revision_R2_20260916')
sys.argv = [sys.argv[0], '--device', A.device, '--variantes', 'stats', '--seeds', A.seeds]
src = open(os.path.join(R2, 'S20_R5', 'reenvio', 'pool_head_r5.py'), encoding='utf-8').read()
exec(compile(src.split('if a.humo:')[0], 'pool_head_defs', 'exec'))
LAM = {'stats': 0.0, 'complementaria': 1.0, 'parcial': 0.5}
OUTC = os.path.join(K.S20, 'attn', 'comp')
OFF = np.load(os.path.join(OUTC, 'offsets.npz'))['off']
OFFT = torch.from_numpy(np.nan_to_num(OFF)).float().to(D_)

@torch.no_grad()
def predice_c(model, idx, off=None, bs=32):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        j = torch.from_numpy(idx[i:i + bs]).to(D_)
        B = {k: v[j] for k, v in GD.items()}
        z = model(*lote2(B, False)).float()
        if off is not None:
            z = z.clone()
            z[:, 1] = z[:, 1] + off[j]
        out.append(torch.softmax(z, 1)[:, 1].cpu().numpy())
    return np.concatenate(out).astype(np.float64)

def entrena_c(lam, sf, k):
    torch.manual_seed(sf)
    np.random.seed(sf)
    kn = (k + 1) % 5
    es_idx = folds[kn][1]
    tr_idx = np.sort(np.setdiff1d(folds[k][0], es_idx))
    ytr = yd[tr_idx]
    assert np.isfinite(OFF[k, tr_idx]).all() and np.isfinite(OFF[k, es_idx]).all()
    off = lam * OFFT[k] if lam > 0 else None
    model = Cabeza('stats', sf).to(D_)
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
            jn = perm[bi * bs:(bi + 1) * bs]
            j = torch.from_numpy(jn).to(D_)
            B = {kk: v[j] for kk, v in GD.items()}
            z = model(*lote2(B, True, g)).float()
            if off is not None:
                z = torch.stack([z[:, 0], z[:, 1] + off[j]], 1)
            loss = F.cross_entropy(z, torch.from_numpy(yd[jn]).long().to(D_), weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            paso += 1
            if A.humo and paso >= 5:
                return (model, 0)
        pv = predice_c(model, es_idx, off)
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
if A.humo:
    for b in A.brazos.split(','):
        t = time.time()
        m_, _ = entrena_c(LAM[b], 0, 0)
        p = predice_c(m_, np.arange(8))
        print(f'  humo {b}: {time.time() - t:.1f}s · memoria pico {torch.cuda.max_memory_allocated(D_) / 2 ** 30:.1f} GiB · p={np.round(p[:3], 3)}', flush=True)
    sys.exit(0)
seeds = [int(x) for x in A.seeds.split(',')]
t00 = time.time()
for b in A.brazos.split(','):
    f_out = os.path.join(OUTC, f'pred_{b}.npz')
    if os.path.exists(f_out):
        print(f'  ya existe {f_out}', flush=True)
        continue
    O = np.full((len(seeds), len(yd)), np.nan)
    EP = []
    for i, s in enumerate(seeds):
        for k in range(5):
            m_, be = entrena_c(LAM[b], 1000 * s + k, k)
            EP.append(be)
            O[i, folds[k][1]] = predice_c(m_, folds[k][1])
            del m_
            torch.cuda.empty_cache()
        print(f'  {b} semilla {s} lista ({(time.time() - t00) / 60:.1f} min) mejores épocas {EP[-5:]}', flush=True)
    np.savez(f_out, oof=O, seeds=np.array(seeds), best_ep=np.array(EP), lam=LAM[b])
import pandas as pd
from scipy.stats import spearmanr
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
P = {b: np.load(os.path.join(OUTC, f'pred_{b}.npz'))['oof'].mean(0) for b in A.brazos.split(',')}
ps = np.load(os.path.join(K.S20, 'attn', 'pool', 'pred_stats.npz'))['oof'].mean(0)
print(f"control: stats de este cribado frente a pool/pred_stats.npz, Spearman {spearmanr(P['stats'], ps)[0]:.3f}", flush=True)
PK = np.full(len(yd), np.nan)
for k in range(5):
    z = np.load(os.path.join(K.S20, 'ft', 'C2_rc_dosisbaja', 's0_solo', f'fin_s0_f{k}.npz'))
    PK[z['idx_k']] = z['pred_k']
met = lambda o, th, b=slice(None): np.array([matthews_corrcoef(yd[b], (o[b] >= th).astype(int)), roc_auc_score(yd[b], o[b])])
rng = np.random.default_rng(0)
BB = [rng.integers(0, len(yd), len(yd)) for _ in range(2000)]
filas = []
for nivel in ('cabeza_sola', 'fusion'):
    V = dict(P) if nivel == 'cabeza_sola' else {b: fusion(o) for b, o in P.items()}
    V['PeriKAN dosis baja s0 (fine-tuning, contexto)'] = PK if nivel == 'cabeza_sola' else fusion(PK)
    o0 = V['stats']
    t0 = umbral(o0)
    m0 = met(o0, t0)
    a0 = roc_auc_score(yd[K.IO], o0[K.IO])
    for b, o in V.items():
        th = umbral(o)
        m = met(o, th)
        p = (o >= th).astype(int)
        f = dict(nivel=nivel, brazo=b, mcc_oof=m[0], auc_oof=m[1], sens=p[yd == 1].mean(), espec=1 - p[yd == 0].mean(), auc144=roc_auc_score(yd[K.IO], o[K.IO]))
        if b != 'stats':
            d = np.array([met(o, th, bb) - met(o0, t0, bb) for bb in BB])
            d144 = [roc_auc_score(yd[bb], o[bb]) - roc_auc_score(yd[bb], o0[bb]) for bb in K.BO[:2000]]
            f.update(d_mcc=m[0] - m0[0], d_mcc_ic=np.round(np.percentile(d[:, 0], [2.5, 97.5]), 3).tolist(), d_auc=m[1] - m0[1], d_auc_ic=np.round(np.percentile(d[:, 1], [2.5, 97.5]), 3).tolist(), d_144=f['auc144'] - a0, d_144_ic=np.round(np.percentile(d144, [2.5, 97.5]), 3).tolist())
        filas.append(f)
T = pd.DataFrame(filas)
T.to_csv(os.path.join(OUTC, 'cribado.csv'), index=False)
err = lambda o: (o >= umbral(o)).astype(int) != yd
ECT, ERA = (err(CT), err(RA))
dg = []
for b, o in {**P, 'PeriKAN dosis baja s0': PK}.items():
    E = err(o)
    dg.append(dict(fuente=b, rho_ctfm=spearmanr(o, CT)[0], rho_radiomica=spearmanr(o, RA)[0], rho_logdiam=spearmanr(o, np.log(K.dd))[0], errores=int(E.sum()), comunes_a_los_3=int((E & ECT & ERA).sum()), rescata=int((~E & ECT & ERA).sum())))
DG = pd.DataFrame(dg)
DG.to_csv(os.path.join(OUTC, 'diagnostico.csv'), index=False)
pd.set_option('display.width', 280)
print(T.round(3).to_string(index=False))
print(DG.round(3).to_string(index=False), flush=True)
print('COMP_CRIBADO_LISTO', flush=True)
