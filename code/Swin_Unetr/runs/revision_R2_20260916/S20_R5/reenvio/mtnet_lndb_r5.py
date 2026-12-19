import hashlib, json, os, sys, time
import numpy as np, pandas as pd, torch
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
sys.path.insert(0, SW)
R2 = os.path.join(SW, 'runs', 'revision_R2_20260916')
S20 = os.path.join(R2, 'S20_R5')
sys.path.insert(0, os.path.join(R2, 'code'))
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
import comun_r5 as K
import sota_mtnet as MT
DISP = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else '0'
dev_ = torch.device(f'cuda:{DISP}')
SHA_MT = 'e3109ad4cf0bc50f14412aa4f8cce270df0fd36253d71ead5d5cadb530973f05'
assert hashlib.sha256(open(MT.__file__, 'rb').read()).hexdigest() == SHA_MT, 'sota_mtnet.py distinto del del R4'
cfg_mt = json.load(open(os.path.join(SW, 'runs', 'sota', 'best_cfg_mtnet.json')))['cfg']
assert cfg_mt == dict(lr=0.0003, rgb='replicado', aug=False, mask=True), cfg_mt
e_mt = lambda k: os.path.join(S20, 'ref', 'MTNet_guarda', f'estado_s0_f{k}.pt')
f_mt = lambda k: os.path.join(S20, 'ref', 'MTNet_guarda', f'fin_s0_f{k}.npz')
PRE = os.path.join(S20, 'lndb', 'prep')
assert os.path.exists(os.path.join(PRE, 'PREP_LNDB_LISTO'))
FIL = pd.read_csv(os.path.join(PRE, 'filas.csv'))
N = len(FIL)
t0 = time.time()
XT = torch.from_numpy(np.load(os.path.join(MT.CACHE_DIR, 'test_mtnet.i16.npy'))).to(dev_)
cT = torch.from_numpy(np.load(os.path.join(MT.SLICE_DIR, 'test_centers_pred.npy')).astype(np.int64)).to(dev_)
XL = torch.from_numpy(np.load(os.path.join(PRE, 'mt.i16.npy'))).to(dev_)
cL = torch.from_numpy(np.load(os.path.join(PRE, 'mt_cen.npy')).astype(np.int64)).to(dev_)
o = np.full(len(K.yd), np.nan)
PL = np.zeros((5, N))
for k in range(5):
    m = MT.build_classnet().to(dev_)
    m.load_state_dict(torch.load(e_mt(k), map_location='cpu'), strict=True)
    z = np.load(f_mt(k))
    dp = np.abs(MT.predict(m, XT, cT, cfg_mt, dev_).astype(np.float64) - z['pred_te'])
    print(f'  MT-Net s0 k{k}: LIDC test |Δp| mediana {np.median(dp):.1e} máx {dp.max():.1e}', flush=True)
    assert np.median(dp) < 0.001
    assert (z['idx_k'] == K.folds[k][1]).all()
    o[z['idx_k']] = z['pred_k']
    PL[k] = MT.predict(m, XL, cL, cfg_mt, dev_).astype(np.float64)
    assert np.isfinite(PL[k]).all()
    del m
    torch.cuda.empty_cache()
assert np.isfinite(o).all()
OUT = os.path.join(S20, 'reenvio', 'lndb')
os.makedirs(OUT, exist_ok=True)
np.savez(os.path.join(OUT, 'pred_mtnet_s0.npz'), NoduleID=FIL['NoduleID'].values.astype(str), nombres=np.array(['MT-Net, nuestro protocolo (s0)']), oof=o[None], lndb=PL.mean(0)[None])
print(f'MTNET_LNDB_LISTO ({(time.time() - t0) / 60:.1f} min)', flush=True)
