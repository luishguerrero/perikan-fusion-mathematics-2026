import numpy as np
import torch
import torchio as tio

def _as_scalar(x):
    x = np.ascontiguousarray(x)
    if x.dtype != np.float32:
        x = x.astype(np.float32)
    return x

def _tio_image_only(data, transforms):
    subj = tio.Subject(image=tio.ScalarImage(tensor=torch.from_numpy(_as_scalar(data)[None])))
    out = tio.Compose(transforms)(subj)
    return np.ascontiguousarray(out['image'].data.squeeze().numpy()).astype(np.float32)

def _tio_image_mask(data, msk, transforms):
    subj = tio.Subject(image=tio.ScalarImage(tensor=torch.from_numpy(_as_scalar(data)[None])), mask=tio.LabelMap(tensor=torch.from_numpy(np.ascontiguousarray(msk).astype(np.uint8)[None])))
    out = tio.Compose(transforms)(subj)
    img = np.ascontiguousarray(out['image'].data.squeeze().numpy()).astype(np.float32)
    msk_out = (out['mask'].data.squeeze().numpy() > 0.5).astype(np.uint8)
    return (img, msk_out)
HU_MIN, HU_MAX = (-1000.0, 400.0)

def _to_unit(img):
    return (np.clip(img, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)

def _from_unit(x):
    return (np.clip(x, 0.0, 1.0) * (HU_MAX - HU_MIN) + HU_MIN).astype(np.float32)

def apply_I(img, msk, rng, r):
    ops = []
    factories = [('noise', lambda: tio.RandomNoise(mean=0.0, std=(0.01, 0.04))), ('gamma', lambda: tio.RandomGamma(log_gamma=(-0.2, 0.2))), ('blur', lambda: tio.RandomBlur(std=(0.3, 0.8)))]
    applied = []
    img = _to_unit(img)
    for name, factory in factories:
        if rng.random() < 0.6:
            img = _tio_image_only(img, [factory()])
            applied.append(name)
    if not applied:
        name, factory = factories[r % len(factories)]
        img = _tio_image_only(img, [factory()])
        applied.append(name)
    return (_from_unit(img), msk, ' + '.join(applied))

def apply_HU(img, msk, rng, r):
    shift = float(rng.uniform(-20.0, 20.0))
    img = img + shift
    img = _from_unit(_tio_image_only(_to_unit(img), [tio.RandomBiasField(coefficients=0.2, order=2)]))
    return (img, msk, f'shift_HU={shift:.2f} + bias_field(coef=0.2,order=2)')

def apply_AN(img, msk, rng, r):
    img = _tio_image_only(img, [tio.RandomAnisotropy(axes=(0,), downsampling=(1.5, 3.0))])
    return (img, msk, 'random_anisotropy(axes=(0,),ds=(1.5,3.0))')

def apply_R(img, msk, rng, r):
    pairs = [(0, 1), (0, 2), (1, 2)]
    axis_pair = rng.choice(pairs)
    k = int(rng.choice([1, 2, 3]))
    img = np.rot90(img, k, axes=axis_pair)
    msk = np.rot90(msk, k, axes=axis_pair)
    ops = [f'rot90_k{k}_axes{axis_pair}']
    if rng.random() < 0.5:
        ax = int(rng.randrange(3))
        img = np.flip(img, axis=ax)
        msk = np.flip(msk, axis=ax)
        ops.append(f'flip_ax{ax}')
    return (img, msk, ' + '.join(ops))

def apply_RO(img, msk, rng, r):
    tr = [tio.RandomAffine(scales=1.0, degrees=15, translation=0, image_interpolation='bspline', default_pad_value='minimum')]
    img, msk = _tio_image_mask(img, msk, tr)
    return (img, msk, 'random_affine(degrees=15,bspline)')

def apply_E(img, msk, rng, r):
    tr = [tio.RandomElasticDeformation(num_control_points=7, max_displacement=2.0, locked_borders=2)]
    img, msk = _tio_image_mask(img, msk, tr)
    return (img, msk, 'random_elastic(cp=7,max_disp=2.0,locked=2)')

def apply_MO(img, msk, rng, r):
    tr = [tio.RandomMotion(degrees=2, translation=2, num_transforms=2)]
    img, _ = _tio_image_mask(img, msk, tr)
    return (img, msk, 'random_motion(deg=2,tr=2,nt=2)')

def apply_RI(img, msk, rng, r):
    img, msk, params_r = apply_R(img, msk, rng, r)
    img, msk, params_i = apply_I(img, msk, rng, r)
    return (img, msk, f'{params_r} | {params_i}')
FAMILIAS = {'I': {'name': 'Intensidad', 'apply': apply_I, 'mask_moved': False}, 'HU': {'name': 'Desplazamiento HU + sesgo', 'apply': apply_HU, 'mask_moved': False}, 'AN': {'name': 'Anisotropía (grosor)', 'apply': apply_AN, 'mask_moved': False}, 'R': {'name': 'Rígida exacta', 'apply': apply_R, 'mask_moved': True}, 'RO': {'name': 'Rotación pequeña', 'apply': apply_RO, 'mask_moved': True}, 'E': {'name': 'Elástica suave', 'apply': apply_E, 'mask_moved': True}, 'MO': {'name': 'Movimiento', 'apply': apply_MO, 'mask_moved': False}, 'RI': {'name': 'Rígida + Intensidad', 'apply': apply_RI, 'mask_moved': True}}

def construir_familia(codigo):
    if codigo not in FAMILIAS:
        raise KeyError(f"Familia '{codigo}' desconocida. Válidas: {sorted(FAMILIAS)}")
    return (FAMILIAS[codigo]['name'], FAMILIAS[codigo]['apply'])

def aplicar_combinada(codigos, img, msk, rng, r):
    params = []
    for cod in codigos:
        _, f = construir_familia(cod)
        img, msk, p = f(img, msk, rng, r)
        params.append(p)
    return (img, msk, ' >> '.join(params))
