import os, sys
A = sys.argv[1:]

def saca(nombre, defecto):
    if nombre in A:
        i = A.index(nombre)
        v = float(A[i + 1])
        del A[i:i + 2]
        return v
    return defecto
SIGMA_MAX = saca('--sigma-max', 40.0)
P_RUIDO = saca('--p-ruido', 0.5)
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ft_rc_r5.py')] + A
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
src = open(os.path.join(SW, 'runs', 'revision_R2_20260916', 'code', 'ft_rc_r5.py'), encoding='utf-8').read()
o = 'OUT = os.path.join(S20, "ft", f"{a.cand}_rc")'
assert src.count(o) == 1
src = src.replace(o, 'OUT = os.path.join(S20, "ft", f"{a.cand}_rc_dosisbaja")')
corte = 'seeds = [int(s) for s in a.seeds.split(",")]'
assert src.count(corte) == 1
cab, cola = src.split(corte)
INYECTA = f'\nSIGMA_MAX, P_RUIDO = {SIGMA_MAX!r}, {P_RUIDO!r}\n_aumenta_base = aumenta\n_predice_base = predice\n\n\ndef predice(model, IMG, PM, EXT, idx, bs=2):\n    """= ft_rc_r5.predice con lotes de 2 (en paralelo con otros trabajos el lote de 8 dio OOM el 2-oct; mismo resultado)."""\n    return _predice_base(model, IMG, PM, EXT, idx, bs=2)\n\n\n_ker = torch.exp(-torch.arange(-1, 2, dtype=torch.float32) ** 2 / (2 * 0.7 ** 2)); _ker = _ker / _ker.sum()\n_K3 = (_ker[:, None, None] * _ker[None, :, None] * _ker[None, None, :])[None, None]\n\n\ndef aumenta(x, pm, ref, g):\n    """volteos y rot90 (= ft_rc_r5.aumenta) + ruido de dosis baja correlacionado, solo en la imagen."""\n    x, pm, ref = _aumenta_base(x, pm, ref, g); out = []\n    for b in range(x.shape[0]):\n        xb = x[b:b + 1]\n        if torch.rand(1, generator=g).item() < P_RUIDO:\n            s = float(torch.rand(1, generator=g).item()) * SIGMA_MAX / 1400.0\n            n = torch.randn(xb.shape, generator=g).to(xb.device)\n            n = F.conv3d(n, _K3.to(xb.device), padding=1); n = n / n.std().clamp(min=1e-6)\n            xb = (xb + s * n).clamp(0.0, 1.0)\n        out.append(xb)\n    return torch.cat(out), pm, ref\n\n\nprint(f"aumento de dosis baja: p = {{P_RUIDO}}, σ_HU ~ U(0, {{SIGMA_MAX}}) · salida {{OUT}}", flush=True)\n'
exec(compile(cab + INYECTA + corte + cola, 'ft_ld_r5(ft_rc_r5)', 'exec'))
