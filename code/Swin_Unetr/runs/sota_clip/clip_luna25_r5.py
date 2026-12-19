import argparse, json, os, random, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, torch
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
CODE = os.path.join(SW, 'runs', 'revision_R2_20260916', 'code')
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
import datos_pliegue_r3 as DP
dev, te, cop, folds, bl, is_a = DP.cargar(('geo',))
y_dev = dev['y'].astype(int)
y_te = te['y'].astype(int)
BASE = os.path.join(SW, 'runs', 'sota_clip')
CN = os.path.join(BASE, 'CLIP_nodule')
for mod in ('utils', 'models', 'dataset', 'loralib'):
    assert mod not in sys.modules, f'el módulo {mod} ya estaba importado desde otro sitio'
sys.path = [p for p in sys.path if not os.path.abspath(p or '.').startswith(SW) or p.startswith(BASE)]
sys.path.insert(0, os.path.join(BASE, 'pylib'))
sys.path.insert(0, CN)
from utils.utils import init_model
from dataset.dataset_text import CLIPDatasetTextCollator
from utils.preprocess import random_crop2d, resize_img, convert_to_rgb
from torchvision import transforms
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
ap = argparse.ArgumentParser()
ap.add_argument('--fase', default='es', choices=['es', 'humo'])
ap.add_argument('--folds', default='0,1,2,3,4')
ap.add_argument('--max-ep', type=int, default=100)
ap.add_argument('--paciencia', type=int, default=5)
ap.add_argument('--workers', type=int, default=12)
a = ap.parse_args()
OUT = os.path.join(SW, 'runs', 'revision_R2_20260916', 'S20_R5', 'clip_nodule_luna')
os.makedirs(OUT, exist_ok=True)
DAT = os.path.join(BASE, 'datos')
E = np.load(os.path.join(DAT, 'etiquetas.npz'))
assert (E['y_dev'] == y_dev).all() and (E['y_te'] == y_te).all(), 'orden distinto al del protocolo'
PL_D = np.load(os.path.join(DAT, 'planos_dev.npy'))
PL_T = np.load(os.path.join(DAT, 'planos_test.npy'))
TXT = json.load(open(os.path.join(DAT, 'textos.json')))
PL_L = np.load(os.path.join(DAT, 'planos_luna25.npy'))
args = argparse.Namespace(model='openai_ViT-B/32', class_weights=None, tuning='lora', clip_loss_weight=1.0, img_loss_weight=1.0, text_loss_weight=1.0, out_dim=256, dropout=0.1, tau=0.07, weighted='diagnosis', position='all', encoder='both', params=['q', 'k', 'v'], r=2, alpha=1, dropout_rate=0.25, reverse_max=2, random_crop_prob=0.1, batch_size=4, lr=0.0001, weight_decay=0.1, ga=1, jitter=5)
NORM = transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
print(f"== CLIP_nodule (Zhuang et al. 2025) · planos dev {PL_D.shape} test {PL_T.shape} · ejemplo de texto: {TXT['dev'][0][:90]}...", flush=True)

class DS(Dataset):

    def __init__(self, PL, idx, textos, y, entrenar):
        self.PL, self.idx, self.textos, self.y, self.jit = (PL, idx, textos, y, args.jitter if entrenar else 0)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        sl = [convert_to_rgb(resize_img(random_crop2d(p.astype(np.float32), 50, self.jit))) for p in self.PL[j]]
        txt = self.textos[j] if self.textos is not None else ''
        return (torch.stack([NORM(torch.from_numpy(s)) for s in sl], 0), txt, np.array([self.y[j]]), 'p', 0)

def semilla_worker(w):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)

@torch.no_grad()
def predice(model, PL, idx):
    model.eval()
    dl = DataLoader(DS(PL, idx, None, np.zeros(len(PL), int), False), batch_size=16, shuffle=False, num_workers=a.workers, collate_fn=lambda b: torch.stack([x[0] for x in b]))
    out = []
    for x in dl:
        e = model.encode_image(x.cuda())
        e = e / e.norm(dim=-1, keepdim=True)
        out.append(torch.softmax(model.classifier_image(e).float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out).astype(np.float64)

def entrena(k, limite_pasos=None):
    torch.manual_seed(k)
    np.random.seed(k)
    random.seed(k)
    torch.cuda.manual_seed_all(k)
    kn = (k + 1) % 5
    es_idx = folds[kn][1]
    tr_idx = np.sort(np.setdiff1d(folds[k][0], es_idx))
    ytr = y_dev[tr_idx]
    cw = 1.0 / np.bincount(ytr).astype(float)
    cw = cw / cw.sum()
    args.class_weights = cw
    model = init_model(args)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    g = torch.Generator()
    g.manual_seed(k)
    dl_tr = DataLoader(DS(PL_D, tr_idx, TXT['dev'], y_dev, True), batch_size=args.batch_size, drop_last=True, num_workers=a.workers, sampler=WeightedRandomSampler(cw[ytr], len(tr_idx), replacement=True, generator=g), collate_fn=CLIPDatasetTextCollator(args, mode='train'), worker_init_fn=semilla_worker)
    bs_es = 16 if len(es_idx) % 16 != 1 else 15
    dl_es = DataLoader(DS(PL_D, es_idx, TXT['dev'], y_dev, False), batch_size=bs_es, shuffle=False, num_workers=a.workers, collate_fn=CLIPDatasetTextCollator(args, mode='val'))
    mejor = {'pred': np.inf, 'clip': np.inf, 'both': np.inf}
    cont = dict.fromkeys(mejor, 0)
    para = dict.fromkeys(mejor, False)
    best_state, best_ep, paso, hist = (None, 0, 0, [])
    for ep in range(1, a.max_ep + 1):
        model.train()
        t = time.time()
        lt = 0.0
        for batch in dl_tr:
            batch['mode'] = 'train'
            lc, lp, _, _, _, _ = model(**batch)
            (lc + lp).backward()
            opt.step()
            opt.zero_grad()
            lt += float(lc + lp)
            paso += 1
            if limite_pasos and paso >= limite_pasos:
                return (model, 0, hist)
        model.eval()
        s = dict.fromkeys(mejor, 0.0)
        n = 0
        P = []
        with torch.no_grad():
            for batch in dl_es:
                batch['mode'] = 'val'
                lc, lp, _, _, li, _ = model(**batch)
                m = batch['pixel_values'].shape[0]
                n += m
                s['pred'] += float(lp) * m
                s['clip'] += float(lc) * m
                s['both'] += float(lc + lp) * m
                P.append(torch.softmax(li.float(), -1)[:, 1].cpu().numpy())
        pv = np.concatenate(P)
        pr = (pv >= 0.5).astype(int)
        v = {q: s[q] / n for q in s}
        mcc = float(matthews_corrcoef(y_dev[es_idx], pr)) if len(set(pr)) > 1 else 0.0
        for q in mejor:
            if v[q] > mejor[q]:
                cont[q] += 1
                para[q] = para[q] or cont[q] >= a.paciencia
            else:
                mejor[q] = v[q]
                cont[q] = 0
                if q == 'pred':
                    best_state = {kk: vv.detach().to('cpu', copy=True) for kk, vv in model.state_dict().items()}
                    best_ep = ep
        hist.append(dict(ep=ep, l_tr=lt / max(len(dl_tr), 1), val_pred=v['pred'], val_clip=v['clip'], mcc_es=mcc, auc_es=float(roc_auc_score(y_dev[es_idx], pv)), t=time.time() - t))
        print(f"    k{k} ep{ep:3d} Ltr={hist[-1]['l_tr']:.4f} val_pred={v['pred']:.4f} val_clip={v['clip']:.4f} MCC_es={mcc:.4f} AUC_es={hist[-1]['auc_es']:.4f} (mejor ep {best_ep}) {hist[-1]['t']:.0f}s", flush=True)
        if all(para.values()):
            break
    model.load_state_dict(best_state)
    return (model, best_ep, hist)
if a.fase == 'humo':
    t = time.time()
    m, _, _ = entrena(0, limite_pasos=8)
    torch.cuda.synchronize()
    p = predice(m, PL_T, np.arange(8))
    print(f'  humo: 8 pasos + predicción en {time.time() - t:.0f}s · memoria pico {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB · p={np.round(p[:4], 3)}', flush=True)
    sys.exit(0)
for k in [int(q) for q in a.folds.split(',')]:
    f_out = os.path.join(OUT, f'es_s0_f{k}.npz')
    if os.path.exists(f_out):
        print(f'  ya existe {f_out}', flush=True)
        continue
    t0 = time.time()
    m, be, hist = entrena(k)
    np.savez(f_out, best_ep=be, pred_k=predice(m, PL_D, folds[k][1]), idx_k=folds[k][1], pred_te=predice(m, PL_T, np.arange(len(y_te))), pred_luna=predice(m, PL_L, np.arange(len(PL_L))), hist=json.dumps(hist))
    print(f'  ES CLIP_nodule k{k}: mejor época {be} ({(time.time() - t0) / 60:.1f} min)', flush=True)
    del m
    torch.cuda.empty_cache()
print('CLIP_LUNA25_LISTO', flush=True)
