import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
CODE = os.path.join(SW, 'runs', 'revision_R2_20260916', 'code')
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler
from stats_paired import find_opt_thr
ap = argparse.ArgumentParser()
ap.add_argument('--variantes', default='V0,V1,V2,V3,V4,V5,F0,F2')
ap.add_argument('--device', default='1')
ap.add_argument('--seeds', default='0,1,2,3,4')
a = ap.parse_args()
torch.set_num_threads(2)
import comun_r5 as K
from celdas_r2 import head_de
from benchmark_pooling_methods import make_classifier
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
FIX = dict(max_epochs=200, patience=50, warmup=12, batch=64, clip=10.0)
S20 = K.S20
OUT = os.path.join(S20, 'reenvio', 'rejilla_perikan')
os.makedirs(OUT, exist_ok=True)
dev_ = torch.device(f'cuda:{a.device}')
torch.cuda.set_device(dev_)
R = np.load(os.path.join(S20, 'ft_cabeza', 'C2', 'rasgos.npz'))
Z, y, fold_of = (R['Z_dev'].astype(np.float64), R['y_dev'].astype(int), R['fold_of'])
assert (y == K.yd).all() and all(((np.where(fold_of == k)[0] == np.sort(K.folds[k][1])).all() for k in range(5)))
P181 = json.load(open(os.path.join(S20, '..', 'S16', 'ganador.json')))
P181 = P181.get('best_params', P181)
VAR = {'V0': (None, P181['grid_size'], P181['spline_order'], 'ce'), 'V1': (1.0, P181['grid_size'], P181['spline_order'], 'ce'), 'V2': (3.0, P181['grid_size'], P181['spline_order'], 'ce'), 'V3': (3.0, 3, 2, 'ce'), 'V4': (3.0, 5, 3, 'ce'), 'V5': (3.0, 8, 3, 'ce'), 'F0': (None, P181['grid_size'], P181['spline_order'], 'focal'), 'F2': (3.0, P181['grid_size'], P181['spline_order'], 'focal')}

def centra(clf, Rg):
    n = 0
    for m in clf.modules():
        if hasattr(m, '_kan'):
            L = m._kan
            G, k = (L.grid_size, L.spline_order)
            h = 2.0 * Rg / G
            g = (torch.arange(-k, G + k + 1, dtype=torch.float32) * h - Rg).unsqueeze(0).expand(L.input_dim, -1)
            L.grid.copy_(g.to(L.grid.device))
            n += 1
    assert n == 1, n

def escala(tr, *X):
    sc = StandardScaler().fit(Z[tr])
    return [np.clip(sc.transform(x), -FIX['clip'], FIX['clip']) for x in X]

def entrena(hc, Rg, perd, sf, Xtr, ytr, n_ep, Xes=None, yes=None):
    torch.manual_seed(sf)
    np.random.seed(sf)
    torch.cuda.manual_seed_all(sf)
    clf = make_classifier(hc, Xtr.shape[1], dev_, seed=sf)
    if Rg is not None:
        centra(clf, Rg)
    Xg = torch.from_numpy(Xtr).float().to(dev_)
    yg = torch.from_numpy(ytr).long().to(dev_)
    Xe = torch.from_numpy(Xes).float().to(dev_) if Xes is not None else None
    pw = torch.tensor([1.0, (ytr == 0).sum() / max((ytr == 1).sum(), 1)], device=dev_)
    opt = AdamW(clf.parameters(), lr=hc['lr'], weight_decay=hc['wd'])
    sch = SequentialLR(opt, [LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=FIX['warmup']), CosineAnnealingLR(opt, T_max=FIX['max_epochs'] - FIX['warmup'], eta_min=1e-07)], milestones=[FIX['warmup']])
    g = torch.Generator()
    g.manual_seed(sf)
    n = len(ytr)
    nb = n // FIX['batch']
    best, best_ep, best_state, pc = (-1.0, 0, None, 0)
    for ep in range(1, n_ep + 1):
        clf.train()
        perm = torch.randperm(n, generator=g).to(dev_)
        for b in range(nb):
            ib = perm[b * FIX['batch']:(b + 1) * FIX['batch']]
            yb = yg[ib]
            opt.zero_grad()
            cw = pw[yb]
            lo = clf(Xg[ib])
            ce = F.cross_entropy(lo, yb, reduction='none')
            if perd == 'focal':
                ce = (1 - torch.exp(-ce)) ** 2 * ce
            ((cw * ce).sum() / cw.sum()).backward()
            nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
            opt.step()
        sch.step()
        if Xe is not None:
            clf.eval()
            with torch.no_grad():
                pr = (torch.softmax(clf(Xe), 1)[:, 1] >= 0.5).int().cpu().numpy()
            mcc = float(matthews_corrcoef(yes, pr)) if len(set(pr)) > 1 else 0.0
            if mcc > best:
                best, best_ep, pc = (mcc, ep, 0)
            else:
                pc += 1
                if pc >= FIX['patience']:
                    break
    clf.eval()
    return (clf, best_ep)

def predice(clf, X):
    with torch.no_grad():
        return torch.softmax(clf(torch.from_numpy(X).float().to(dev_)), 1)[:, 1].cpu().numpy().astype(np.float64)

def metricas(o):
    th = float(np.mean([find_opt_thr(y[vl], o[vl]) for _, vl in K.folds]))
    p = (o >= th).astype(int)
    return dict(mcc_oof=float(matthews_corrcoef(y, p)), auc_oof=float(roc_auc_score(y, o)), auc144_oof=float(roc_auc_score(y[K.IO], o[K.IO])), sens_oof=float(p[y == 1].mean()), spec_oof=float(1 - p[y == 0].mean()), umbral=th)
seeds = [int(s) for s in a.seeds.split(',')]
for v in a.variantes.split(','):
    Rg, G, kk, perd = VAR[v]
    q = dict(P181, grid_size=G, spline_order=kk)
    hc = head_de(q, 'KAN')
    t0 = time.time()
    O = np.full((len(seeds), len(y)), np.nan)
    EK = []
    for k in range(5):
        j = (k + 1) % 5
        tr = np.where((fold_of != k) & (fold_of != j))[0]
        es = np.where(fold_of == j)[0]
        Dk = np.where(fold_of != k)[0]
        vl = np.where(fold_of == k)[0]
        Xtr, Xes = escala(tr, Z[tr], Z[es])
        XD, Xvl = escala(Dk, Z[Dk], Z[vl])
        for i, s in enumerate(seeds):
            _, E = entrena(hc, Rg, perd, 1000 * s + k, Xtr, y[tr], FIX['max_epochs'], Xes, y[es])
            E = max(E, 1)
            EK.append(E)
            clf, _ = entrena(hc, Rg, perd, 1000 * s + k, XD, y[Dk], E)
            O[i, vl] = predice(clf, Xvl)
            del clf
    assert np.isfinite(O).all()
    res = dict(variante=v, R=Rg, G=G, orden=kk, perdida=perd, **metricas(O.mean(0)), mcc_por_semilla=[metricas(O[i])['mcc_oof'] for i in range(len(seeds))], E_k=EK, segundos=round(time.time() - t0))
    np.savez(os.path.join(OUT, f'oof_{v}.npz'), oof=O, seeds=np.array(seeds))
    json.dump(res, open(os.path.join(OUT, f'resumen_{v}.json'), 'w'), indent=1)
    print(f"{v} R={Rg} G={G} k={kk} {perd}: MCC OOF {res['mcc_oof']:.4f} AUC {res['auc_oof']:.4f} 144p {res['auc144_oof']:.4f} | MCC por semilla {np.mean(res['mcc_por_semilla']):.4f} ± {np.std(res['mcc_por_semilla']):.4f} ({res['segundos']} s)", flush=True)
print('REJILLA_PERIKAN_LISTA', flush=True)
