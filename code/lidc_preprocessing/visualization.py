import ast
import os
import numpy as np
import pandas as pd
try:
    from .utils import setup_logger
except ImportError:
    from utils import setup_logger
logger = setup_logger()
LUNG_WINDOW = (-1350, 150)
CLASS_COLORS = {1: (0.15, 0.8, 0.15), 2: (0.2, 0.5, 0.95), 3: (0.95, 0.85, 0.1), 4: (0.8, 0.25, 0.8), 5: (0.92, 0.12, 0.12)}
CLASS_NAMES = {1: 'Muy prob. benigno', 2: 'Prob. benigno', 3: 'Indeterminado', 4: 'Prob. maligno', 5: 'Muy prob. maligno'}

def generate_all_splits_visualizations(output_root: str, n_per_class: int=10, n_no_nodule: int=10, seed: int=42, hu_window: tuple=LUNG_WINDOW) -> None:
    for split in ['train', 'val', 'test']:
        logger.info('Generando visualizaciones — split: %s', split.upper())
        generate_sample_visualizations(output_root=output_root, split=split, n_per_class=n_per_class, n_no_nodule=n_no_nodule, seed=seed, hu_window=hu_window)

def generate_sample_visualizations(output_root: str, split: str='train', n_per_class: int=10, n_no_nodule: int=10, seed: int=42, hu_window: tuple=LUNG_WINDOW) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import matplotlib.patches as mpl_patches
        import nibabel as nib
    except ImportError as e:
        logger.warning('Dependencia faltante: %s', e)
        return
    split_dir = os.path.join(output_root, split)
    vis_root = os.path.join(output_root, 'visualizations', split)
    nodule_manifest_path = os.path.join(split_dir, 'manifests', 'nodule_manifest.csv')
    if not os.path.exists(nodule_manifest_path):
        logger.warning('nodule_manifest.csv no encontrado para %s', split)
        return
    df = pd.read_csv(nodule_manifest_path)
    df['malignancy_label'] = pd.to_numeric(df['malignancy_label'], errors='coerce').fillna(0).astype(int)
    volumes_dir = os.path.join(split_dir, 'volumes')
    masks_dir = os.path.join(split_dir, 'masks_3d')
    for cls in range(1, 6):
        folder = f"clase_{cls}_{CLASS_NAMES[cls].replace(' ', '_').replace('.', '')}"
        out_dir = os.path.join(vis_root, folder)
        os.makedirs(out_dir, exist_ok=True)
        df_cls = df[df['malignancy_label'] == cls]
        if df_cls.empty:
            logger.info('[%s] Clase %d: sin nódulos.', split, cls)
            continue
        n = min(n_per_class, len(df_cls))
        chosen = df_cls.sample(n=n, random_state=seed)
        saved = 0
        for _, row in chosen.iterrows():
            pid = str(row['patient_id'])
            vol_path = os.path.join(volumes_dir, f'{pid}.nii.gz')
            msk_path = os.path.join(masks_dir, f'{pid}.nii.gz')
            if _save_full_slice_figure(row, pid, vol_path, msk_path, out_dir, cls, hu_window, plt, mpatches, mpl_patches, nib):
                saved += 1
        logger.info('[%s] Clase %d — %d/%d guardadas.', split, cls, saved, n)
    out_dir_neg = os.path.join(vis_root, 'sin_nodulo')
    os.makedirs(out_dir_neg, exist_ok=True)
    if os.path.exists(volumes_dir):
        all_pids = set((f.replace('.nii.gz', '') for f in os.listdir(volumes_dir) if f.endswith('.nii.gz')))
        pids_con_nod = set((str(p) for p in df['patient_id'].unique()))
        neg_pids = sorted(all_pids - pids_con_nod)
        if neg_pids:
            rng = np.random.default_rng(seed)
            chosen = list(rng.choice(neg_pids, size=min(n_no_nodule, len(neg_pids)), replace=False))
            saved = 0
            for pid in chosen:
                vol_path = os.path.join(volumes_dir, f'{pid}.nii.gz')
                if _save_negative_figure(pid, vol_path, out_dir_neg, hu_window, plt, nib):
                    saved += 1
            logger.info('[%s] Sin nódulo — %d/%d guardadas.', split, saved, len(chosen))
        else:
            logger.info('[%s] Sin nódulo — sin pacientes negativos.', split)

def _save_full_slice_figure(row, pid, vol_path, msk_path, out_dir, cls, hu_window, plt, mpatches, mpl_patches, nib):
    if not os.path.exists(vol_path):
        logger.debug('Volumen no encontrado: %s', vol_path)
        return False
    try:
        vol = _load_nifti_dhw(vol_path, nib)
    except Exception as e:
        logger.debug('Error cargando %s: %s', vol_path, e)
        return False
    msk = None
    if os.path.exists(msk_path):
        try:
            msk = _load_nifti_dhw(msk_path, nib).astype(np.uint8)
        except Exception:
            msk = None
    D, H, W = vol.shape
    centroid = _parse_list(row.get('centroid_voxel', ''))
    bbox = _parse_list(row.get('bbox_voxels', ''))
    if centroid and len(centroid) == 3:
        cz = int(np.clip(centroid[0], 0, D - 1))
        cy = int(np.clip(centroid[1], 0, H - 1))
        cx = int(np.clip(centroid[2], 0, W - 1))
    elif msk is not None and msk.max() > 0:
        coords = np.argwhere(msk > 0)
        cz = int(coords[:, 0].mean())
        cy = int(coords[:, 1].mean())
        cx = int(coords[:, 2].mean())
    else:
        cz, cy, cx = (D // 2, H // 2, W // 2)
    img_slice = vol[cz]
    msk_slice = msk[cz].astype(np.uint8) if msk is not None else np.zeros((H, W), dtype=np.uint8)
    mal_slice = (msk_slice > 0).astype(np.uint8) * cls
    img_vis = _normalize_hu(img_slice, hu_window)
    if bbox and len(bbox) == 6:
        y0 = int(np.clip(bbox[1], 0, H - 1))
        x0 = int(np.clip(bbox[2], 0, W - 1))
        y1 = int(np.clip(bbox[4], 0, H - 1))
        x1 = int(np.clip(bbox[5], 0, W - 1))
    elif msk_slice.max() > 0:
        rows, cols = np.where(msk_slice > 0)
        y0, y1 = (int(rows.min()), int(rows.max()))
        x0, x1 = (int(cols.min()), int(cols.max()))
    else:
        margin = 20
        y0, y1 = (max(cy - margin, 0), min(cy + margin, H - 1))
        x0, x1 = (max(cx - margin, 0), min(cx + margin, W - 1))
    bb_h = max(y1 - y0, 6)
    bb_w = max(x1 - x0, 6)
    color_rgb = CLASS_COLORS.get(cls, (1, 1, 1))
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor('white')
    axes[0].imshow(img_vis, cmap='gray', interpolation='nearest')
    rect = mpl_patches.Rectangle((x0, y0), bb_w, bb_h, linewidth=2.0, edgecolor=color_rgb, facecolor='none', linestyle='--')
    axes[0].add_patch(rect)
    arrow_x = min(x1 + 40, W - 20)
    arrow_y = max(y0 - 30, 15)
    axes[0].annotate(f'C{cls}', xy=(cx, cy), xytext=(arrow_x, arrow_y), fontsize=10, fontweight='bold', color=color_rgb, arrowprops=dict(arrowstyle='->', color=color_rgb, lw=2.0), bbox=dict(boxstyle='round,pad=0.25', facecolor='black', alpha=0.65))
    axes[0].set_title(f'Slice axial completo  z={cz}/{D - 1}\nVentana pulmonar: WL=-600, WW=1500  [{hu_window[0]}, {hu_window[1]}] HU  |  {W}×{H} px', fontsize=9, fontweight='bold', pad=6)
    axes[0].axis('off')
    pad = max(bb_h, bb_w, 40)
    zy0 = max(y0 - pad, 0)
    zy1 = min(y1 + pad, H)
    zx0 = max(x0 - pad, 0)
    zx1 = min(x1 + pad, W)
    img_zoom = img_vis[zy0:zy1, zx0:zx1]
    mal_zoom = mal_slice[zy0:zy1, zx0:zx1]
    msk_zoom = msk_slice[zy0:zy1, zx0:zx1]
    axes[1].imshow(img_zoom, cmap='gray', interpolation='nearest')
    if mal_zoom.max() > 0:
        axes[1].imshow(_mask_to_rgba(mal_zoom, alpha=0.6), interpolation='nearest')
        try:
            axes[1].contour((msk_zoom > 0).astype(float), levels=[0.5], colors=['white'], linewidths=[2.0])
        except Exception:
            pass
    cr_z = int(np.clip(cy - zy0, 0, img_zoom.shape[0] - 1))
    cc_z = int(np.clip(cx - zx0, 0, img_zoom.shape[1] - 1))
    _draw_label(axes[1], cr_z, cc_z, cls)
    _add_legend(axes[1], mal_zoom, mpatches)
    axes[1].set_title(f'Zoom nódulo  (±{pad}px)  |  máscara + etiqueta Cx', fontsize=9, fontweight='bold', pad=6)
    axes[1].axis('off')
    axes[2].imshow(img_vis, cmap='gray', interpolation='nearest')
    if mal_slice.max() > 0:
        axes[2].imshow(_mask_to_rgba(mal_slice, alpha=0.55), interpolation='nearest')
        try:
            axes[2].contour((msk_slice > 0).astype(float), levels=[0.5], colors=['white'], linewidths=[2.0])
        except Exception:
            pass
    rect2 = mpl_patches.Rectangle((x0, y0), bb_w, bb_h, linewidth=1.8, edgecolor='white', facecolor='none', linestyle='--')
    axes[2].add_patch(rect2)
    _draw_label(axes[2], cy, cx, cls)
    axes[2].set_title('Slice completo + overlay\n(contorno blanco = nódulo, recuadro = bounding box)', fontsize=9, fontweight='bold', pad=6)
    axes[2].axis('off')
    nid = str(row.get('nodule_id', ''))
    diam = float(row.get('diameter_mm', 0))
    scores = str(row.get('scores', '—'))
    n_anns = int(row.get('num_annotations', 0))
    majority = str(row.get('has_majority', '')).lower() == 'true'
    src = 'mayoría' if majority else 'máx. verosimilitud'
    fig.suptitle(f'Paciente: {pid}  |  Nódulo: {nid}  |  Diámetro: {diam:.1f} mm  |  Anotadores: {n_anns}  |  Slice: z={cz}/{D - 1}\nVotos radiólogos: {scores}  |  Etiqueta por: {src}\n► Clase {cls} — {CLASS_NAMES[cls]}', fontsize=9, fontweight='bold', color=_to_hex(CLASS_COLORS[cls]), y=1.04)
    plt.tight_layout(pad=1.5)
    out_path = os.path.join(out_dir, f'{pid}_nodule_{nid}_z{cz:04d}.png')
    try:
        plt.savefig(out_path, dpi=130, bbox_inches='tight', facecolor='white')
    except Exception:
        plt.close(fig)
        return False
    plt.close(fig)
    return True

def _save_negative_figure(pid, vol_path, out_dir, hu_window, plt, nib):
    try:
        vol = _load_nifti_dhw(vol_path, nib)
    except Exception as e:
        logger.debug('Error cargando %s: %s', vol_path, e)
        return False
    D, H, W = vol.shape
    z = D // 2
    img_vis = _normalize_hu(vol[z], hu_window)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor('white')
    for ax in axes:
        ax.imshow(img_vis, cmap='gray', interpolation='nearest')
        ax.axis('off')
    axes[1].text(W // 2, H // 2, 'Sin nódulo\n(máscara = 0)', ha='center', va='center', fontsize=14, fontweight='bold', color='white', bbox=dict(boxstyle='round,pad=0.5', facecolor='#333333', alpha=0.75))
    axes[0].set_title(f'Slice axial completo  z={z}/{D - 1}\n{W}×{H} px', fontsize=9, fontweight='bold', pad=6)
    axes[1].set_title('Máscara de malignidad\n(todo cero — sin nódulos)', fontsize=9, fontweight='bold', pad=6)
    axes[2].set_title('Overlay CT + máscara\n(sin nódulos detectados)', fontsize=9, fontweight='bold', pad=6)
    fig.suptitle(f'Paciente: {pid}  |  Total slices: {D}  |  {W}×{H} px\n► Paciente negativo puro — no presenta nódulos ≥ 3 mm', fontsize=9, fontweight='bold', color='#444444', y=1.04)
    plt.tight_layout(pad=1.5)
    out_path = os.path.join(out_dir, f'{pid}_z{z:04d}.png')
    try:
        plt.savefig(out_path, dpi=130, bbox_inches='tight', facecolor='white')
    except Exception:
        plt.close(fig)
        return False
    plt.close(fig)
    return True

def _load_nifti_dhw(path: str, nib) -> np.ndarray:
    nii = nib.load(path)
    vol = np.asarray(nii.dataobj).astype(np.float32)
    if vol.ndim != 3:
        return vol
    s = vol.shape
    if s[0] == s[1] and s[2] < s[0]:
        return vol.transpose(2, 0, 1)
    if s[1] == s[2] and s[0] < s[1]:
        return vol
    d_axis = int(np.argmin(s))
    if d_axis == 0:
        return vol
    elif d_axis == 1:
        return vol.transpose(1, 0, 2)
    else:
        return vol.transpose(2, 0, 1)

def _parse_list(value):
    try:
        raw = str(value)
        if raw and raw != 'nan':
            return ast.literal_eval(raw)
    except Exception:
        pass
    return []

def _normalize_hu(img: np.ndarray, window: tuple=LUNG_WINDOW) -> np.ndarray:
    lo, hi = window
    clipped = np.clip(img, lo, hi).astype(np.float32)
    normed = (clipped - lo) / (hi - lo)
    return (normed * 255).astype(np.uint8)

def _mask_to_rgba(mask: np.ndarray, alpha: float=1.0) -> np.ndarray:
    H, W = mask.shape
    rgba = np.zeros((H, W, 4), dtype=np.float32)
    for cls, (r, g, b) in CLASS_COLORS.items():
        where = mask == cls
        if where.any():
            rgba[where, 0] = r
            rgba[where, 1] = g
            rgba[where, 2] = b
            rgba[where, 3] = alpha
    return rgba

def _draw_label(ax, cr: int, cc: int, cls: int) -> None:
    color = CLASS_COLORS.get(cls, (1, 1, 1))
    ax.text(cc, cr, f'C{cls}', fontsize=12, fontweight='bold', color='white', ha='center', va='center', bbox=dict(boxstyle='round,pad=0.35', facecolor=color, edgecolor='black', linewidth=1.5, alpha=0.92), zorder=10)

def _add_legend(ax, mask: np.ndarray, mpatches) -> None:
    present = sorted((int(v) for v in np.unique(mask) if v > 0))
    if not present:
        return
    patches = [mpatches.Patch(color=CLASS_COLORS[c], label=f'C{c}: {CLASS_NAMES[c]}') for c in present if c in CLASS_COLORS]
    if patches:
        ax.legend(handles=patches, loc='lower right', fontsize=8, framealpha=0.85, edgecolor='white')

def _to_hex(rgb: tuple) -> str:
    return '#{:02x}{:02x}{:02x}'.format(*(int(v * 255) for v in rgb))
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Genera visualizaciones QA — slice completo + nódulo marcado.')
    p.add_argument('--output-root', required=True)
    p.add_argument('--n-per-class', type=int, default=10)
    p.add_argument('--n-no-nodule', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    generate_all_splits_visualizations(output_root=args.output_root, n_per_class=args.n_per_class, n_no_nodule=args.n_no_nodule, seed=args.seed)
