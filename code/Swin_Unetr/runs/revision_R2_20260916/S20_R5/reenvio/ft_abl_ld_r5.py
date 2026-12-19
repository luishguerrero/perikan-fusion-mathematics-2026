import os, sys
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
src = open(os.path.join(SW, 'runs', 'revision_R2_20260916', 'code', 'ft_abl_r5.py'), encoding='utf-8').read()
o = 'OUT = os.path.join(S20, "ft", f"{a.cand}{\'_rc\' if a.R > 0 else \'\'}_{a.ablacion}")'
assert src.count(o) == 1
src = src.replace(o, 'OUT = os.path.join(S20, "ft", f"{a.cand}{\'_rc\' if a.R > 0 else \'\'}_{a.ablacion}_dosisbaja")')
assert '--ablacion' in sys.argv and sys.argv[sys.argv.index('--ablacion') + 1] in ('sin_intensidad', 'sin_geo')
corte = 'seeds = [int(s) for s in a.seeds.split(",")]'
assert src.count(corte) == 1
cab, cola = src.split(corte)
INYECTA = '\n_aumenta_base = aumenta\n_predice_base = predice\n\n\ndef predice(model, IMG, PM, EXT, idx, bs=2):\n    return _predice_base(model, IMG, PM, EXT, idx, bs=2)\n\n\n_ker = torch.exp(-torch.arange(-1, 2, dtype=torch.float32) ** 2 / (2 * 0.7 ** 2)); _ker = _ker / _ker.sum()\n_K3 = (_ker[:, None, None] * _ker[None, :, None] * _ker[None, None, :])[None, None]\n\n\ndef aumenta(x, pm, ref, g):\n    """= ft_ld_r5.aumenta: volteos y rot90 + ruido de dosis baja correlacionado (p = 0.5, σ_HU ~ U(0, 40)), solo en la imagen."""\n    x, pm, ref = _aumenta_base(x, pm, ref, g); out = []\n    for b in range(x.shape[0]):\n        xb = x[b:b + 1]\n        if torch.rand(1, generator=g).item() < 0.5:\n            s = float(torch.rand(1, generator=g).item()) * 40.0 / 1400.0\n            n = torch.randn(xb.shape, generator=g).to(xb.device)\n            n = F.conv3d(n, _K3.to(xb.device), padding=1); n = n / n.std().clamp(min=1e-6)\n            xb = (xb + s * n).clamp(0.0, 1.0)\n        out.append(xb)\n    return torch.cat(out), pm, ref\n\n\nprint(f"ablación {a.ablacion} CON aumento de dosis baja · salida {OUT}", flush=True)\n'
exec(compile(cab + INYECTA + corte + cola, 'ft_abl_ld_r5(ft_abl_r5)', 'exec'))
