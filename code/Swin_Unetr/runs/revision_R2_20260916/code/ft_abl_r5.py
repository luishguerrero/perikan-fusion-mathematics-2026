import argparse, json, math, os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
CODE = os.path.join(SW, 'runs', 'revision_R2_20260916', 'code')
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
from sklearn.metrics import matthews_corrcoef, roc_auc_score
ap = argparse.ArgumentParser()
ap.add_argument('--cand', required=True, choices=['C2', 'C3'])
ap.add_argument('--fase', required=True, choices=['es', 'final', 'verif', 'humo'])
ap.add_argument('--seeds', default='0,1,2,3,4')
ap.add_argument('--folds', default='0,1,2,3,4')
ap.add_argument('--device', default='0')
ap.add_argument('--max-ep', type=int, default=40)
ap.add_argument('--paciencia', type=int, default=10)
ap.add_argument('--warmup', type=int, default=3)
ap.add_argument('--micro', type=int, default=2)
ap.add_argument('--lote', type=int, default=16)
ap.add_argument('--lr-enc', type=float, default=1e-05)
ap.add_argument('--wd-enc', type=float, default=0.01)
ap.add_argument('--lr-head', type=float, default=0.001)
ap.add_argument('--lambda-seg', type=float, default=0.5)
ap.add_argument('--guardar-estado', default='0', help='semillas cuyo estado final (fp16) se guarda, para la figura de la KAN')
ap.add_argument('--R', type=float, default=3.0, help='semiancho de la rejilla centrada de la KAN: [-R, R]; 0 = rejilla original')
ap.add_argument('--ablacion', required=True, choices=['sin_aumento', 'sin_intensidad', 'sin_geo'])
a = ap.parse_args()
from monai.networks.nets import SwinUNETR
from monai.losses import DiceCELoss
import datos_pliegue_r3 as DP
from celdas_r2 import head_de
from benchmark_pooling_methods import make_classifier
S20 = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5')
PAR = os.path.join(S20, 'parches')
OUT = os.path.join(S20, 'ft', f"{a.cand}{('_rc' if a.R > 0 else '')}_{a.ablacion}")
os.makedirs(OUT, exist_ok=True)
CKPT = os.path.join(SW, 'runs', 'stage1_lr_6e-4_hd_0.5_no_last', 'best_model.pt')
dev_ = torch.device(f'cuda:{a.device}')
torch.cuda.set_device(dev_)
_tf32 = a.fase != 'verif'
torch.backends.cuda.matmul.allow_tf32 = _tf32
torch.backends.cudnn.allow_tf32 = _tf32
dev, te, cop, folds, bl, is_a = DP.cargar(('geo',))
y_dev = dev['y'].astype(int)
y_te = te['y'].astype(int)
p = json.load(open(os.path.join(S20, '..', 'S16', 'ganador.json')))
p = p.get('best_params', p)
hc = head_de(p, 'KAN')
WD_HEAD = float(p['wd'])
t0 = time.time()
IMG_D = torch.from_numpy(np.load(os.path.join(PAR, 'dev_img.npy')))
IMG_T = torch.from_numpy(np.load(os.path.join(PAR, 'test_img.npy')))
REF_D = torch.from_numpy(np.load(os.path.join(PAR, 'dev_ref.npy')))
PM_D = torch.from_numpy(np.load(os.path.join(PAR, 'dev_pm.npy')))
PM_T = torch.from_numpy(np.load(os.path.join(PAR, 'test_pm.npy')))
EX_D = np.load(os.path.join(PAR, 'dev_extra.npy'))
EX_T = np.load(os.path.join(PAR, 'test_extra.npy'))
NIV_D = np.load(os.path.join(PAR, 'dev_msgfull.npy'))
assert len(IMG_D) == len(y_dev) == len(EX_D) and len(IMG_T) == len(y_te)
X0_D = np.hstack([NIV_D, EX_D])
assert X0_D.shape[1] == 2892, X0_D.shape
QUITA = {'sin_aumento': [], 'sin_intensidad': list(range(2880, 2888)), 'sin_geo': list(range(2888, 2892))}[a.ablacion]
KEEP = np.array([j for j in range(2892) if j not in QUITA])
X0_D = X0_D[:, KEEP]
D = X0_D.shape[1]
print(f'ablación {a.ablacion}: {len(QUITA)} columnas quitadas, D = {D}', flush=True)
print(f"== {a.cand} ablación {a.ablacion} · rejilla {('[-%g, %g]' % (a.R, a.R) if a.R > 0 else 'original')} · fase {a.fase} · datos en memoria {time.time() - t0:.0f}s · dev {len(y_dev)} test {len(y_te)} · D={D}", flush=True)
if a.cand == 'C3':
    dd, _ = DP.diametros(dev, cop)
    ld = np.log(dd)
AMP = F.adaptive_max_pool3d

def st(v, m):
    den = m.sum(dim=(2, 3, 4)).clamp(min=1.0)
    mu = (v * m).sum(dim=(2, 3, 4)) / den
    var = (v * v * m).sum(dim=(2, 3, 4)) / den - mu * mu
    return (mu, var.clamp(min=1e-10).sqrt())

class Modelo(nn.Module):

    def __init__(self, s, head, mu, sd):
        super().__init__()
        self.s = s
        self.head = head
        self.register_buffer('mu', torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer('sd', torch.as_tensor(sd, dtype=torch.float32))
        self.register_buffer('keep', torch.as_tensor(KEEP, dtype=torch.long))

    def descriptor(self, hs, pm, extra):
        fe = []
        for l in range(4):
            f = hs[l].float()
            mk = AMP(pm, f.shape[2:])
            ring = (F.max_pool3d(mk, 3, 1, 1) - mk).clamp(min=0)
            fe += [*st(f, mk), *st(f, ring)]
        return torch.cat(fe + [extra], 1)

    def forward(self, x, pm, extra, seg=True):
        s = self.s
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hs = s.swinViT(x, s.normalize)
        z = self.descriptor(hs, pm, extra)[:, self.keep]
        with torch.autocast('cuda', enabled=False):
            logit = self.head(((z - self.mu) / self.sd).clamp(-10, 10))
        if not seg:
            return (logit, None)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            enc0 = s.encoder1(x)
            enc1 = s.encoder2(hs[0])
            enc2 = s.encoder3(hs[1])
            enc3 = s.encoder4(hs[2])
            dec4 = s.encoder10(hs[4])
            dec3 = s.decoder5(dec4, hs[3])
            dec2 = s.decoder4(dec3, enc3)
            dec1 = s.decoder3(dec2, enc2)
            dec0 = s.decoder2(dec1, enc1)
            out = s.out(s.decoder1(dec0, enc0))
        return (logit, out)

def swin(check=True):
    try:
        s = SwinUNETR(img_size=(96, 96, 96), in_channels=1, out_channels=2, feature_size=48, use_checkpoint=check)
    except TypeError:
        s = SwinUNETR(in_channels=1, out_channels=2, feature_size=48, use_checkpoint=check)
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    sd = ck.get('model_state', ck.get('model_state_dict', ck))
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    sd = {k[len('swin_unetr.'):] if k.startswith('swin_unetr.') else k: v for k, v in sd.items()}
    r = s.load_state_dict({k: v for k, v in sd.items() if k in s.state_dict()}, strict=False)
    assert not r.missing_keys, r.missing_keys[:5]
    return s

def centra_rejilla(head, R):
    n = 0
    for m in head.modules():
        if hasattr(m, '_kan'):
            L = m._kan
            G, k = (L.grid_size, L.spline_order)
            h = 2.0 * R / G
            L.grid.copy_((torch.arange(-k, G + k + 1, dtype=torch.float32) * h - R).unsqueeze(0).expand(L.input_dim, -1))
            n += 1
    assert n == 1, n

def construye(sf, tr_idx, check=True):
    torch.manual_seed(sf)
    np.random.seed(sf)
    torch.cuda.manual_seed_all(sf)
    s = swin(check)
    mu = X0_D[tr_idx].mean(0)
    sd = X0_D[tr_idx].std(0)
    sd[sd < 10 * np.finfo(np.float64).eps] = 1.0
    head = make_classifier(hc, D, torch.device('cpu'), seed=sf)
    if a.R > 0:
        centra_rejilla(head, a.R)
    return Modelo(s, head, mu, sd).to(dev_)

def lote(IMG, PM, EXT, idx, REF=None):
    x = IMG[idx].to(dev_, non_blocking=True).float().unsqueeze(1)
    pm = PM[idx].to(dev_, non_blocking=True).float().unsqueeze(1)
    ex = torch.from_numpy(EXT[idx]).float().to(dev_)
    ref = REF[idx].to(dev_, non_blocking=True).long().unsqueeze(1) if REF is not None else None
    return (x, pm, ex, ref)

def aumenta(x, pm, ref, g):
    xs, ps, rs = ([], [], [])
    for b in range(x.shape[0]):
        xb, pb, rb = (x[b:b + 1], pm[b:b + 1], ref[b:b + 1])
        for ax in (2, 3, 4):
            if torch.rand(1, generator=g).item() < 0.5:
                xb, pb, rb = (xb.flip(ax), pb.flip(ax), rb.flip(ax))
        k = int(torch.randint(0, 4, (1,), generator=g).item())
        if k:
            xb, pb, rb = (torch.rot90(t, k, dims=(3, 4)) for t in (xb, pb, rb))
        xs.append(xb)
        ps.append(pb)
        rs.append(rb)
    return (torch.cat(xs), torch.cat(ps), torch.cat(rs))

def mult_lr(e):
    if e < a.warmup:
        return 0.1 + 0.9 * e / a.warmup
    return 0.5 * (1 + math.cos(math.pi * min(e - a.warmup, a.max_ep - a.warmup) / (a.max_ep - a.warmup)))

@torch.no_grad()
def predice(model, IMG, PM, EXT, idx, bs=8):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        x, pm, ex, _ = lote(IMG, PM, EXT, idx[i:i + bs])
        lg, _ = model(x, pm, ex, seg=False)
        out.append(torch.softmax(lg.float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out).astype(np.float64)
dice = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False)

def ruta_ckpt(sf, es):
    return os.path.join(OUT, f"ckpt_{('es' if es else 'fin')}_s{sf // 100}_f{sf % 100}.pt")

def borra_ckpt(sf, es):
    f = ruta_ckpt(sf, es)
    if os.path.exists(f):
        os.remove(f)

def entrena(sf, tr_idx, n_ep, es_idx=None, limite_pasos=None):
    model = construye(sf, tr_idx)
    y_tr = y_dev[tr_idx]
    pw = np.array([1.0, (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)])
    wc = pw[y_tr].copy()
    if a.cand == 'C3':
        wc *= DP.pesos_tamano(ld[tr_idx], y_tr, ld[tr_idx], y_tr)
    opt = torch.optim.AdamW([dict(params=model.s.parameters(), lr=a.lr_enc, weight_decay=a.wd_enc, base=a.lr_enc), dict(params=model.head.parameters(), lr=a.lr_head, weight_decay=WD_HEAD, base=a.lr_head)])
    g = torch.Generator()
    g.manual_seed(sf)
    n_mb = a.lote // a.micro
    spe = len(tr_idx) // a.lote
    best, best_ep, best_state, sin_mejora, hist, paso = (-2.0, 0, None, 0, [], 0)
    f_ck = None if limite_pasos else ruta_ckpt(sf, es_idx is not None)
    ep0 = 0
    if f_ck and os.path.exists(f_ck):
        ck = torch.load(f_ck, map_location='cpu', weights_only=False)
        if ck['n_ep'] == n_ep and ck['n_tr'] == len(tr_idx):
            model.load_state_dict(ck['modelo'])
            opt.load_state_dict(ck['opt'])
            g.set_state(ck['g'])
            torch.set_rng_state(ck['rng'])
            torch.cuda.set_rng_state_all(ck['rng_cuda'])
            best, best_ep, best_state, sin_mejora, hist, paso, ep0 = (ck['best'], ck['best_ep'], ck['best_state'], ck['sin_mejora'], ck['hist'], ck['paso'], ck['ep'])
            print(f'    s{sf // 100} k{sf % 100}: reanudado desde el punto de control de la época {ep0}', flush=True)
        else:
            print(f'    s{sf // 100} k{sf % 100}: punto de control incompatible (n_ep/n_tr), se ignora', flush=True)
    hecho = ep0 >= n_ep or (es_idx is not None and ep0 > 0 and (sin_mejora >= a.paciencia))
    for ep in range(ep0 + 1, (ep0 if hecho else n_ep) + 1):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), generator=g).numpy()]
        t_ep = time.time()
        lc = ls = 0.0
        for bi in range(spe):
            bidx = perm[bi * a.lote:(bi + 1) * a.lote]
            den = wc[np.searchsorted(tr_idx, bidx)].sum()
            m = mult_lr(paso / spe)
            for gr in opt.param_groups:
                gr['lr'] = gr['base'] * m
            opt.zero_grad(set_to_none=True)
            for mi in range(n_mb):
                idx = bidx[mi * a.micro:(mi + 1) * a.micro]
                x, pm, ex, ref = lote(IMG_D, PM_D, EX_D, idx, REF_D)
                if a.ablacion != 'sin_aumento':
                    x, pm, ref = aumenta(x, pm, ref, g)
                lg, sg = model(x, pm, ex)
                w = torch.from_numpy(wc[np.searchsorted(tr_idx, idx)] / den).float().to(dev_)
                l_cls = (w * F.cross_entropy(lg.float(), torch.from_numpy(y_dev[idx]).long().to(dev_), reduction='none')).sum()
                l_seg = dice(sg.float(), ref) * (len(idx) / a.lote)
                (l_cls + a.lambda_seg * l_seg).backward()
                lc += l_cls.item()
                ls += l_seg.item()
            nn.utils.clip_grad_norm_(model.s.parameters(), 1.0)
            nn.utils.clip_grad_norm_(model.head.parameters(), 1.0)
            opt.step()
            paso += 1
            if limite_pasos and paso >= limite_pasos:
                return (model, ep, hist)
        fila = dict(ep=ep, l_cls=lc / spe, l_seg=ls / spe, t=time.time() - t_ep, lr_mult=mult_lr(paso / spe))
        if es_idx is not None:
            pv = predice(model, IMG_D, PM_D, EX_D, es_idx)
            pr = (pv >= 0.5).astype(int)
            mcc = float(matthews_corrcoef(y_dev[es_idx], pr)) if len(set(pr)) > 1 else 0.0
            fila.update(mcc_es=mcc, auc_es=float(roc_auc_score(y_dev[es_idx], pv)))
            if mcc > best:
                best, best_ep, sin_mejora = (mcc, ep, 0)
                best_state = {k: v.detach().to('cpu', copy=True) for k, v in model.state_dict().items()}
            else:
                sin_mejora += 1
        hist.append(fila)
        print(f"    s{sf // 100} k{sf % 100} ep{ep:2d} Lcls={fila['l_cls']:.4f} Lseg={fila['l_seg']:.4f}" + (f" MCC_es={fila['mcc_es']:.4f} AUC_es={fila['auc_es']:.4f} (mejor ep {best_ep})" if es_idx is not None else '') + f" {fila['t']:.0f}s", flush=True)
        if f_ck:
            tmp = f_ck + '.tmp'
            torch.save(dict(n_ep=n_ep, n_tr=len(tr_idx), ep=ep, modelo=model.state_dict(), opt=opt.state_dict(), g=g.get_state(), rng=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all(), best=best, best_ep=best_ep, best_state=best_state, sin_mejora=sin_mejora, hist=hist, paso=paso), tmp)
            os.replace(tmp, f_ck)
        if es_idx is not None and sin_mejora >= a.paciencia:
            break
    if es_idx is not None:
        model.load_state_dict(best_state)
    return (model, best_ep if es_idx is not None else n_ep, hist)
seeds = [int(s) for s in a.seeds.split(',')]
fls = [int(k) for k in a.folds.split(',')]
if a.fase == 'verif':
    tr, vl = folds[0]
    model = construye(0, tr, check=False).eval()
    idx = vl[:24]
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), 4):
            x, pm, ex, _ = lote(IMG_D, PM_D, EX_D, idx[i:i + 4])
            hs = model.s.swinViT(x, model.s.normalize)
            out.append(model.descriptor(hs, pm, ex).cpu().numpy())
    z = np.concatenate(out)
    d = np.abs(z - X0_D[idx])
    rel = d / (np.abs(X0_D[idx]) + 0.001)
    print(f'  verif: max|Δ| = {d.max():.3e}  max rel = {rel.max():.3e}  (niveles {d[:, :2880].max():.3e}, extra {d[:, 2880:].max():.3e})', flush=True)
    sdc = X0_D.std(0)
    sdc[sdc == 0] = 1.0
    dz = d / sdc
    j = np.unravel_index(dz.argmax(), dz.shape)
    print(f"  verif: |Δ| en unidades de d.e. de la columna: máx {dz.max():.2e}, p99.9 {np.percentile(dz, 99.9):.2e}, mediana {np.median(dz):.2e} · peor columna {j[1]} (media {j[1] % 2 == 0 and 'sí' or 'no, d.e.'}) valor caché {X0_D[idx][j]:.4e} vivo {z[j]:.4e}", flush=True)
    lg = model.s(lote(IMG_D, PM_D, EX_D, idx[:4])[0])
    pm_live = (lg.argmax(1) == 1).cpu().numpy().astype(np.uint8)
    print(f'  verif: vóxeles distintos entre la máscara predicha en vivo y la guardada: {(pm_live != PM_D[idx[:4]].numpy()).sum()}', flush=True)
    sys.exit(0)
if a.fase == 'humo':
    tr, vl = folds[0]
    es_ = folds[1][1]
    tr_ = np.setdiff1d(tr, es_)
    torch.cuda.reset_peak_memory_stats(dev_)
    t = time.time()
    model, _, _ = entrena(0, tr_, 1, limite_pasos=6)
    torch.cuda.synchronize()
    dt = (time.time() - t) / (6 * a.lote)
    print(f'  humo: {dt:.3f} s por muestra de entrenamiento (incluye construcción) · memoria pico {torch.cuda.max_memory_allocated(dev_) / 2 ** 30:.1f} GiB', flush=True)
    t = time.time()
    predice(model, IMG_D, PM_D, EX_D, vl[:64])
    torch.cuda.synchronize()
    print(f'  humo: {(time.time() - t) / 64:.3f} s por muestra de predicción', flush=True)
    spe = len(tr_) // a.lote
    print(f'  humo: época de parada (3 pliegues, {len(tr_)} parches) ≈ {dt * spe * a.lote / 60:.1f} min + predicción del pliegue de parada', flush=True)
    sys.exit(0)
for s in seeds:
    for k in fls:
        sf = s * 100 + k
        t_run = time.time()
        if a.fase == 'es':
            f_out = os.path.join(OUT, f'es_s{s}_f{k}.npz')
            if os.path.exists(f_out):
                print(f'  ya existe {f_out}', flush=True)
                continue
            kn = (k + 1) % 5
            es_idx = folds[kn][1]
            tr_idx = np.setdiff1d(folds[k][0], es_idx)
            model, best_ep, hist = entrena(sf, np.sort(tr_idx), a.max_ep, es_idx=es_idx)
            pk = predice(model, IMG_D, PM_D, EX_D, folds[k][1])
            pt = predice(model, IMG_T, PM_T, EX_T, np.arange(len(y_te)))
            np.savez(f_out, best_ep=best_ep, pred_k=pk, idx_k=folds[k][1], pred_te=pt, hist=json.dumps(hist))
            borra_ckpt(sf, True)
            print(f'  ES s{s} k{k}: mejor época {best_ep} ({(time.time() - t_run) / 60:.1f} min)', flush=True)
        else:
            f_out = os.path.join(OUT, f'fin_s{s}_f{k}.npz')
            if os.path.exists(f_out):
                print(f'  ya existe {f_out}', flush=True)
                continue
            eps = [int(np.load(os.path.join(OUT, f'es_s{q}_f{k}.npz'))['best_ep']) for q in seeds]
            E_k = int(np.median(eps))
            assert len(eps) % 2 == 1, 'la mediana debe ser una de las épocas: número impar de semillas'
            tr_idx = np.sort(folds[k][0])
            model, _, hist = entrena(sf, tr_idx, E_k)
            pk = predice(model, IMG_D, PM_D, EX_D, folds[k][1])
            pt = predice(model, IMG_T, PM_T, EX_T, np.arange(len(y_te)))
            np.savez(f_out, E_k=E_k, eps_es=np.array(eps), pred_k=pk, idx_k=folds[k][1], pred_te=pt, hist=json.dumps(hist))
            borra_ckpt(sf, False)
            if str(s) in a.guardar_estado.split(','):
                torch.save({kk: v.half() if v.is_floating_point() else v for kk, v in model.state_dict().items()}, os.path.join(OUT, f'estado_s{s}_f{k}.pt'))
            print(f'  FINAL s{s} k{k}: E_k={E_k} (épocas de parada {eps}) ({(time.time() - t_run) / 60:.1f} min)', flush=True)
        del model
        torch.cuda.empty_cache()
print(f'FT_ABL_{a.ablacion.upper()}_{a.cand}_{a.fase.upper()}_LISTO', flush=True)
