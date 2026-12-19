import json, os, sys, time
import numpy as np, pandas as pd
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
R2 = os.path.join(SW, 'runs', 'revision_R2_20260916')
S20 = os.path.join(R2, 'S20_R5')
DEV = sys.argv[1] if len(sys.argv) > 1 else 'cuda:0'
sys.path.insert(0, SW)
sys.path.insert(0, os.path.join(R2, 'code'))
sys.path.insert(0, os.path.join(SW, 'runs', 'bloqueC_20260913'))
sys.argv = [sys.argv[0], '--metodo', 'nodulex', '--rf-jobs', '16', '--seeds', '0', '--device', DEV]
src = open(os.path.join(R2, 'code', 'sota_pliegue_r3.py'), encoding='utf-8').read()
exec(compile(src.split('# ─────────────────────────────────────────────────────────────────────────────────────────────── NoduleX')[0], 'sota_pliegue_defs', 'exec'))
import torch, sota_nodulex as NX
assert NX.CENTER == 'referencia'
device = torch.device(DEV)
t00 = time.time()
LU = os.path.join(S20, 'reenvio', 'lndb')
FIL = pd.read_csv(os.path.join(S20, 'lndb', 'prep', 'filas.csv'))
ids = FIL['NoduleID'].values.astype(str)
HU = np.load(os.path.join(S20, 'lndb', 'prep', 'hu.i16.npy'), mmap_mode='r')
N = len(FIL)
h = NX.N_SLICES // 2
cen = np.stack([np.clip(FIL['nz'].values, h, NX.PATCH - h - 1), np.clip(FIL['ny'].values, 0, NX.PATCH - 1), np.clip(FIL['nx'].values, 0, NX.PATCH - 1)], 1).astype(np.int64)
XLn = np.stack([np.asarray(HU[i, cen[i, 0] - h:cen[i, 0] + h + 1]) for i in range(N)]).astype(np.int16)
XL = torch.from_numpy(XLn).to(device)
cL = torch.from_numpy(cen).to(device)
LOGR = os.path.join(S20, 'logs_reenvio', 'lndb_radiomica.log')
t_ = time.time()
while not (os.path.exists(LOGR) and 'RADIOMICA_LNDB_LISTA' in open(LOGR, encoding='utf-8', errors='ignore').read()):
    assert time.time() - t_ < 6 * 3600, 'la radiómica de LNDb no terminó en 6 h'
    time.sleep(60)
RLd = pd.read_csv(os.path.join(LU, 'radiomica.csv'))
assert (RLd['NoduleID'].values.astype(str) == ids).all()
print(f'LNDb: {XLn.shape} cortes, radiómica {RLd.shape} ({time.time() - t00:.0f} s)', flush=True)
L = lambda s, k: np.load(os.path.join(NX.CACHE_DIR, f'{s}_{k}.npy'))
XD = torch.from_numpy(orig(np.load(os.path.join(NX.CACHE_DIR, 'train_5sl.i16.npy'), mmap_mode='r'), L('val', '5sl.i16'))).to(device)
cD = torch.from_numpy(orig(L('train', 'centers'), L('val', 'centers')).astype(np.int64)).to(device)
XT = torch.from_numpy(L('test', '5sl.i16')).to(device)
cT = torch.from_numpy(L('test', 'centers').astype(np.int64)).to(device)
cfg = json.load(open(os.path.join(SOTA, 'best_cfg_cnn47.json')))['cfg']
rf_hp = {'SOTA_NoduleX_CNN47_RF': cast_rf(json.load(open(os.path.join(SOTA, 'best_hp_SOTA_NoduleX_CNN47_RF.json')))['params']), 'SOTA_NoduleX_CNN47_RF_fiel': dict(NX.RF_FIEL)}
Rd, Rt, Rc = radiomicas()
cols = [c for c in pd.read_csv(os.path.join(BASE, 'radiomics', 'train_radiomics.csv'), nrows=1).columns if c not in ('patient_id', 'nodule_id', 'y')]
RL = RLd[cols].values.astype(np.float64)
assert RL.shape[1] == Rd.shape[1]
NOMBRES = ['SOTA_NoduleX_CNN47', 'SOTA_NoduleX_CNN47_RF', 'SOTA_NoduleX_CNN47_RF_fiel']
OOF = {k: np.zeros(len(y_dev)) for k in NOMBRES}
TE = {k: [] for k in NOMBRES}
LP = {k: [] for k in NOMBRES}
s = 0
for fi, (tr, vl) in enumerate(folds):
    Xc = torch.from_numpy(np.load(os.path.join(SC, f'F{fi}', 'nx.i16.npy'))).to(device)
    cc = torch.from_numpy(np.load(os.path.join(SC, f'F{fi}', 'nx_cen.npy')).astype(np.int64)).to(device)
    itr, ivl = (torch.from_numpy(tr).to(device), torch.from_numpy(vl).to(device))
    Xtr, ctr = (torch.cat([XD[itr], Xc]), torch.cat([cD[itr], cc]))
    ytr = np.concatenate([y_dev[tr], y_cop[fi]])
    model, bm, scale, eps = NX.train_one(cfg, Xtr, ctr, ytr, XD[ivl], cD[ivl], y_dev[vl], device, s * 100 + fi)
    p_vl, f_vl = NX.predict(model, XD[ivl], cD[ivl], cfg, scale, device, feats=True)
    _, f_tr = NX.predict(model, Xtr, ctr, cfg, scale, device, feats=True)
    p_te, f_te = NX.predict(model, XT, cT, cfg, scale, device, feats=True)
    p_L, f_L = NX.predict(model, XL, cL, cfg, scale, device, feats=True)
    OOF['SOTA_NoduleX_CNN47'][vl] = p_vl
    TE['SOTA_NoduleX_CNN47'].append(p_te)
    LP['SOTA_NoduleX_CNN47'].append(p_L)
    Rtr = np.vstack([Rd[tr], Rc[fi]])
    nt = len(Rt)
    for nm, p in rf_hp.items():
        pv, ptl = rf(p, np.hstack([f_tr, Rtr]), ytr, np.hstack([f_vl, Rd[vl]]), np.vstack([np.hstack([f_te, Rt]), np.hstack([f_L, RL])]), SEED + s + fi, a.rf_jobs)
        OOF[nm][vl] = pv
        TE[nm].append(ptl[:nt])
        LP[nm].append(ptl[nt:])
    print(f'  s0 pliegue {fi + 1}/5 val_MCC={bm:.4f} ep={eps} ({time.time() - t00:.0f} s)', flush=True)
    del model, Xc, cc, Xtr, ctr
    torch.cuda.empty_cache()
te = np.array([np.mean(TE[k], 0) for k in NOMBRES])
lu = np.array([np.mean(LP[k], 0) for k in NOMBRES])
oo = np.array([OOF[k] for k in NOMBRES])
ctrl = {}
for i, k in enumerate(NOMBRES):
    z = np.load(os.path.join(DP.S19, 'sota', f'{k}.npz'))
    j = int(np.where(z['seeds'] == 0)[0][0])
    ctrl[k] = dict(test_max=float(np.abs(te[i] - z['test_probs'][j]).max()), test_mediana=float(np.median(np.abs(te[i] - z['test_probs'][j]))), test_corr=float(np.corrcoef(te[i], z['test_probs'][j])[0, 1]), oof_corr=float(np.corrcoef(oo[i], z['oof_probs'][j])[0, 1]))
    print(f"  control {k}: test max|Δp| {ctrl[k]['test_max']:.3f}, mediana {ctrl[k]['test_mediana']:.4f}, r test {ctrl[k]['test_corr']:.4f}, r OOF {ctrl[k]['oof_corr']:.4f}", flush=True)
np.savez(os.path.join(LU, 'pred_nodulex_s0.npz'), NoduleID=ids, nombres=np.array([n + ' (s0)' for n in NOMBRES]), oof=oo, test=te, lndb=lu, control=json.dumps(ctrl))
print(f'NODULEX_LNDB_LISTO ({(time.time() - t00) / 60:.1f} min)', flush=True)
