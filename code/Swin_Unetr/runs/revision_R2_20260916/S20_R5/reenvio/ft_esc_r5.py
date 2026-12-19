import os, sys
A = sys.argv[1:]

def saca(nombre, defecto):
    if nombre in A:
        i = A.index(nombre)
        v = float(A[i + 1])
        del A[i:i + 2]
        return v
    return defecto
DELTA = saca('--delta', 0.1)
P_ESC = saca('--p-escala', 0.5)
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ft_rc_r5.py')] + A
SW = __import__('os').environ.get('PERIKAN_ROOT', '.') + '/Swin_Unetr'
src = open(os.path.join(SW, 'runs', 'revision_R2_20260916', 'code', 'ft_rc_r5.py'), encoding='utf-8').read()
o = 'OUT = os.path.join(S20, "ft", f"{a.cand}_rc")'
assert src.count(o) == 1
src = src.replace(o, 'OUT = os.path.join(S20, "ft", f"{a.cand}_rc_escala")')
corte = 'seeds = [int(s) for s in a.seeds.split(",")]'
assert src.count(corte) == 1
cab, cola = src.split(corte)
INYECTA = f'\nDELTA, P_ESC = {DELTA!r}, {P_ESC!r}\n_aumenta_base = aumenta\n_predice_base = predice\n\n\ndef predice(model, IMG, PM, EXT, idx, bs=2):\n    """= ft_rc_r5.predice con lotes de 2 (en paralelo con otros trabajos el lote de 8 dio OOM el 2-oct; mismo resultado)."""\n    return _predice_base(model, IMG, PM, EXT, idx, bs=2)\n\n\n\n\ndef _escala(t, s, modo):\n    th = torch.zeros(1, 3, 4, device=t.device); th[0, 0, 0] = th[0, 1, 1] = th[0, 2, 2] = 1.0 / s\n    gr = F.affine_grid(th, list(t.shape), align_corners=False)\n    return F.grid_sample(t.float(), gr, mode=modo, padding_mode="border", align_corners=False)\n\n\ndef aumenta(x, pm, ref, g):\n    """volteos y rot90 (= ft_rc_r5.aumenta) + escalado isotrópico leve alrededor del centro, idéntico en imagen y máscaras."""\n    x, pm, ref = _aumenta_base(x, pm, ref, g); xs, ps, rs = [], [], []\n    for b in range(x.shape[0]):\n        xb, pb, rb = x[b:b + 1], pm[b:b + 1], ref[b:b + 1]\n        if torch.rand(1, generator=g).item() < P_ESC:\n            s = 1.0 - DELTA + 2.0 * DELTA * float(torch.rand(1, generator=g).item())\n            xb = _escala(xb, s, "bilinear").to(xb.dtype); pb = _escala(pb, s, "nearest").to(pb.dtype)\n            rb = _escala(rb, s, "nearest").round().to(rb.dtype)\n        xs.append(xb); ps.append(pb); rs.append(rb)\n    return torch.cat(xs), torch.cat(ps), torch.cat(rs)\n\n\nprint(f"variación de escala: p = {{P_ESC}}, s ~ U({{1 - DELTA:.2f}}, {{1 + DELTA:.2f}}) · salida {{OUT}}", flush=True)\n'
exec(compile(cab + INYECTA + corte + cola, 'ft_esc_r5(ft_rc_r5)', 'exec'))
