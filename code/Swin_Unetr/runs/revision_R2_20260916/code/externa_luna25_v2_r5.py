import hashlib, json, os, sys, time
import numpy as np, pandas as pd, torch
A0 = sys.argv[1:]
DISP = A0[A0.index('--device') + 1] if '--device' in A0 else '0'
SOLO = '--solo-control-lidc' in A0
SEM = tuple((int(s) for s in (A0[A0.index('--semillas') + 1] if '--semillas' in A0 else '0,1,2,3,4').split(',')))
sys.argv = [sys.argv[0], '--cand', 'C3', '--fase', 'final', '--device', DISP]
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
src = open(os.path.join(SW, 'runs', 'revision_R2_20260916', 'code', 'ft_r5.py')).read()
exec(compile(src.split('seeds = [int(s) for s in a.seeds.split(",")]')[0], 'ft_r5_defs', 'exec'))
import sota_mtnet as MT
import metricas_externa_r5 as ME
L25 = os.path.join(S20, 'luna25')
PRE = os.path.join(L25, 'prep')
PRED = os.path.join(L25, 'pred')
INF = os.path.join(L25, 'informe')
ETQ = 's' + ''.join(map(str, SEM))
EJ = os.path.join(L25, f'EJECUTADA_{ETQ}')
CSV = os.path.join(SW, 'datos_externos', 'LUNA25', 'LUNA25_Public_Training_Development_Data.csv')
PLI = (0, 1, 2, 3, 4)
INF = os.path.join(L25, f'informe_{ETQ}')
e_c3 = lambda s, k: os.path.join(S20, 'ft', 'C3', f'estado_s0_f{k}.pt') if s == 0 else os.path.join(S20, 'ft_guarda', 'C3', f'estado_s{s}_f{k}.pt')
f_c3 = lambda s, k: os.path.join(S20, 'ft', 'C3', f'fin_s0_f{k}.npz') if s == 0 else os.path.join(S20, 'ft_guarda', 'C3', f'fin_s{s}_f{k}.npz')
e_mt = lambda s, k: os.path.join(S20, 'ref', 'MTNet_guarda', f'estado_s{s}_f{k}.pt')
f_mt = lambda s, k: os.path.join(S20, 'ref', 'MTNet_guarda', f'fin_s{s}_f{k}.npz')
SHA_MT = 'e3109ad4cf0bc50f14412aa4f8cce270df0fd36253d71ead5d5cadb530973f05'
assert hashlib.sha256(open(MT.__file__, 'rb').read()).hexdigest() == SHA_MT, 'sota_mtnet.py distinto del del R4'
cfg_mt = json.load(open(os.path.join(SW, 'runs', 'sota', 'best_cfg_mtnet.json')))['cfg']
assert cfg_mt == dict(lr=0.0003, rgb='replicado', aug=False, mask=True), cfg_mt

def carga_c3(s, k):
    est = torch.load(e_c3(s, k), map_location='cpu')
    est = {kk: v.float() if v.is_floating_point() else v for kk, v in est.items()}
    tr = np.sort(folds[k][0])
    mu = X0_D[tr].mean(0)
    sd = X0_D[tr].std(0)
    sd[sd < 10 * np.finfo(np.float64).eps] = 1.0
    m = Modelo(swin(), make_classifier(hc, D, torch.device('cpu'), seed=0), mu, sd)
    m.load_state_dict(est, strict=True)
    m.mu.copy_(torch.as_tensor(mu, dtype=torch.float32))
    m.sd.copy_(torch.as_tensor(sd, dtype=torch.float32))
    return m.to(dev_)

def carga_mt(s, k):
    m = MT.build_classnet().to(dev_)
    m.load_state_dict(torch.load(e_mt(s, k), map_location='cpu'), strict=True)
    return m
XT = torch.from_numpy(np.load(os.path.join(MT.CACHE_DIR, 'test_mtnet.i16.npy'))).to(dev_)
cT = torch.from_numpy(np.load(os.path.join(MT.SLICE_DIR, 'test_centers_pred.npy')).astype(np.int64)).to(dev_)

def control(metodo, s, k, model):
    if metodo == 'C3':
        dp = np.abs(predice(model, IMG_T, PM_T, EX_T, np.arange(len(y_te))) - np.load(f_c3(s, k))['pred_te'])
    else:
        dp = np.abs(MT.predict(model, XT, cT, cfg_mt, dev_).astype(np.float64) - np.load(f_mt(s, k))['pred_te'])
    r = dict(metodo=metodo, s=s, k=k, med_dp=float(np.median(dp)), max_dp=float(dp.max()))
    print(f"  {metodo} s{s} k{k}: LIDC test |Δp| mediana {r['med_dp']:.1e} máx {r['max_dp']:.1e}", flush=True)
    assert r['med_dp'] < 0.001, r
    return r
if SOLO:
    for s in SEM:
        for k in PLI:
            for met, e, f, ld in (('C3', e_c3, f_c3, carga_c3), ('MTNet', e_mt, f_mt, carga_mt)):
                if os.path.exists(e(s, k)) and os.path.exists(f(s, k)):
                    m = ld(s, k)
                    control(met, s, k, m)
                    del m
                    torch.cuda.empty_cache()
    sys.exit(0)
if os.path.exists(EJ):
    sys.exit(f'ABORTO: la evaluación externa {ETQ} ya se ejecutó ({open(EJ).read().strip()})')
assert os.path.exists(os.path.join(PRE, 'PREP_LUNA25_LISTO')), 'falta PREP_LUNA25_LISTO'
for s in SEM:
    for k in PLI:
        assert all((os.path.exists(g(s, k)) for g in (e_c3, f_c3, e_mt, f_mt))), (s, k)
os.makedirs(PRED, exist_ok=True)
FIL = pd.read_csv(os.path.join(PRE, 'filas.csv'))
N = len(FIL)
t0 = time.time()
f_pred = os.path.join(PRED, 'predicciones.npz')
if os.path.exists(f_pred) and tuple(np.load(f_pred)['semillas']) != SEM:
    sys.exit(f'ABORTO: {f_pred} es de otras semillas')
if not os.path.exists(f_pred):
    IMG_L = torch.from_numpy(np.load(os.path.join(PRE, 'img.f16.npy')))
    PM_L = torch.from_numpy(np.load(os.path.join(PRE, 'pm.u8.npy')))
    EX_L = np.load(os.path.join(PRE, 'extra.npy'))
    assert len(IMG_L) == len(PM_L) == len(EX_L) == N and np.isfinite(EX_L).all()
    PC3 = np.zeros((len(SEM), 5, N))
    PMT = np.zeros((len(SEM), 5, N))
    chk = []
    for a_, s in enumerate(SEM):
        for k in PLI:
            model = carga_c3(s, k)
            chk.append(control('C3', s, k, model))
            PC3[a_, k] = predice(model, IMG_L, PM_L, EX_L, np.arange(N))
            assert np.isfinite(PC3[a_, k]).all()
            print(f'    LUNA25 predicho ({(time.time() - t0) / 60:.0f} min)', flush=True)
            del model
            torch.cuda.empty_cache()
    del IMG_L, PM_L
    XL = torch.from_numpy(np.load(os.path.join(PRE, 'mt.i16.npy'))).to(dev_)
    cL = torch.from_numpy(np.load(os.path.join(PRE, 'mt_cen.npy')).astype(np.int64)).to(dev_)
    for a_, s in enumerate(SEM):
        for k in PLI:
            model = carga_mt(s, k)
            chk.append(control('MTNet', s, k, model))
            PMT[a_, k] = MT.predict(model, XL, cL, cfg_mt, dev_).astype(np.float64)
            assert np.isfinite(PMT[a_, k]).all()
            del model
            torch.cuda.empty_cache()
    np.savez(f_pred, NoduleID=FIL['NoduleID'].values.astype(str), PC3=PC3, PMT=PMT, semillas=np.array(SEM))
    pd.DataFrame(chk).to_csv(os.path.join(PRED, 'control_lidc.csv'), index=False)
    print(f'  predicciones guardadas ({(time.time() - t0) / 60:.0f} min)', flush=True)
z = np.load(f_pred)
assert (z['NoduleID'] == FIL['NoduleID'].values.astype(str)).all()
open(EJ, 'w').write(f"etiquetas leídas {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
lab = pd.read_csv(CSV).groupby('NoduleID')['label'].agg(['first', 'nunique'])
assert (lab['nunique'] == 1).all()
y = lab.loc[FIL['NoduleID'], 'first'].values.astype(int)
filas, difs, sens, res = ME.evalua(y, FIL['PatientID'].values, FIL['diam_etapa1'].values, z['PC3'], z['PMT'])
os.makedirs(INF, exist_ok=True)
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)
for nm, t in (('metricas', filas), ('diferencias', difs), ('sensibilidad', sens)):
    t = pd.DataFrame(t)
    t.to_csv(os.path.join(INF, f'{nm}.csv'), index=False)
    print(f'== {nm}\n{t.round(4).to_string(index=False)}', flush=True)
res['semillas'] = list(SEM)
res['hora_fin'] = time.strftime('%Y-%m-%dT%H:%M:%S')
json.dump(res, open(os.path.join(INF, 'resumen.json'), 'w'), indent=1)
print(json.dumps(res, indent=1), flush=True)
open(EJ, 'a').write(f"fin {res['hora_fin']}\n")
print('EXTERNA_LUNA25_LISTA', flush=True)
