import argparse
import math
import os
import sys
import warnings
from collections import Counter
from typing import Dict, List, Optional, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
warnings.filterwarnings('ignore')
try:
    import pylidc as pl
    from pylidc.utils import consensus as pylidc_consensus
except ImportError as e:
    print(f'❌ No se pudo importar pylidc: {e}')
    print('   Instala con: pip install pylidc')
    sys.exit(1)

def ensure_pylidc_config(lidc_root: str) -> None:
    import configparser
    import pathlib
    rc_path = pathlib.Path.home() / '.pylidcrc'
    cfg = configparser.ConfigParser()
    if rc_path.exists():
        cfg.read(str(rc_path))
    if 'dicom' not in cfg:
        cfg['dicom'] = {}
    cfg['dicom']['path'] = lidc_root
    with open(rc_path, 'w') as f:
        cfg.write(f)
    print(f'✅ PyLIDC configurado → {lidc_root}')

def _majority_vote(scores: List[int]) -> Tuple[bool, Optional[int]]:
    if not scores:
        return (False, None)
    counter = Counter(scores)
    most_common = counter.most_common()
    best_class, best_count = most_common[0]
    if len(most_common) == 1 or best_count > most_common[1][1]:
        return (True, best_class)
    return (False, None)

def _diameter_from_consensus_mask(annotations, spacing: Tuple[float, float, float], clevel: float=0.5) -> Optional[float]:
    try:
        mask, cbbox, _ = pylidc_consensus(annotations, clevel=clevel, pad=None)
    except Exception:
        return None
    if mask is None or np.sum(mask) == 0:
        return None
    voxel_vol = float(np.prod(spacing))
    vol_mm3 = float(np.sum(mask >= 0.5)) * voxel_vol
    if vol_mm3 <= 0:
        return None
    diameter = 2.0 * (3.0 * vol_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0)
    return float(diameter)

def _diameter_from_annotations(annotations) -> Optional[float]:
    diameters = []
    for ann in annotations:
        try:
            d = ann.diameter
            if d is not None and float(d) > 0:
                diameters.append(float(d))
        except Exception:
            continue
    if not diameters:
        return None
    return float(np.mean(diameters))

def _diameter_best_estimate(annotations, spacing: Tuple[float, float, float], clevel: float=0.5) -> Tuple[Optional[float], str]:
    d_consensus = _diameter_from_consensus_mask(annotations, spacing, clevel)
    if d_consensus is not None and d_consensus >= 3.0:
        return (d_consensus, 'consensus_mask')
    d_ann = _diameter_from_annotations(annotations)
    if d_ann is not None:
        return (d_ann, 'annotation_mean')
    return (None, 'failed')

def collect_unique_nodules(input_root: str, max_patients: int=0, clevel: float=0.5, min_diameter: float=3.0) -> pd.DataFrame:
    ensure_pylidc_config(input_root)
    print('\n' + '=' * 80)
    print('PASO 1 · RECOPILANDO NÓDULOS ÚNICOS')
    print('=' * 80)
    scans = pl.query(pl.Scan).all()
    patient_ids = sorted({s.patient_id for s in scans})
    if max_patients > 0:
        patient_ids = patient_ids[:max_patients]
    print(f'  Pacientes a procesar : {len(patient_ids)}')
    rows = []
    n_total = 0
    n_excluded = 0
    for i, pid in enumerate(patient_ids, 1):
        if i % 100 == 0:
            print(f'  ... {i}/{len(patient_ids)} pacientes procesados')
        try:
            scans_p = pl.query(pl.Scan).filter(pl.Scan.patient_id == pid).all()
            if not scans_p:
                continue
            scan = scans_p[0]
            pixel_spacing = float(scan.pixel_spacing)
            slice_sp = scan.slice_spacing or scan.slice_thickness
            spacing = (float(slice_sp), pixel_spacing, pixel_spacing)
            clusters = scan.cluster_annotations()
            for cidx, cluster in enumerate(clusters):
                n_total += 1
                scores = [int(a.malignancy) for a in cluster if a.malignancy is not None]
                if not scores:
                    n_excluded += 1
                    continue
                has_maj, maj_class = _majority_vote(scores)
                diameter, diameter_method = _diameter_best_estimate(cluster, spacing, clevel)
                if diameter is None or diameter < min_diameter:
                    n_excluded += 1
                    continue
                unique_voted_classes = sorted(set(scores))
                rows.append({'patient_id': pid, 'cluster_idx': cidx, 'malignancy_label': maj_class if has_maj else None, 'consensus_method': 'majority' if has_maj else 'uncertain', 'diameter_mm': diameter, 'diameter_method': diameter_method, 'num_annotations': len(cluster), 'scores': str(scores), 'candidate_classes': str(unique_voted_classes)})
        except Exception as exc:
            print(f'  ⚠️  Error en {pid}: {exc}')
            continue
    df = pd.DataFrame(rows)
    n_majority = int((df['consensus_method'] == 'majority').sum())
    n_uncertain = int((df['consensus_method'] == 'uncertain').sum())
    print(f'\n  Nódulos totales encontrados : {n_total}')
    print(f'  Nódulos excluidos           : {n_excluded}')
    print(f'  Nódulos en dataset final    : {len(df)}')
    print(f'    ├─ Grupo A (mayoría)      : {n_majority}')
    print(f'    └─ Grupo B (inciertos)    : {n_uncertain}')
    n_consensus = int((df['diameter_method'] == 'consensus_mask').sum())
    n_ann_mean = int((df['diameter_method'] == 'annotation_mean').sum())
    print(f'\n  Método de cálculo de diámetro:')
    print(f'    ├─ Máscara de consenso    : {n_consensus}  nódulos')
    print(f'    └─ Promedio anotaciones   : {n_ann_mean}  nódulos  ← recuperados por fallback')
    print('=' * 80)
    return df

def estimate_gaussian_parameters(df_majority: pd.DataFrame) -> pd.DataFrame:
    print('\n' + '=' * 80)
    print('PASO 2 · ESTIMACIÓN DE PARÁMETROS GAUSSIANOS (solo Grupo A)')
    print('=' * 80)
    params = []
    for k in range(1, 6):
        diameters_k = df_majority[df_majority['malignancy_label'] == k]['diameter_mm'].dropna()
        nk = len(diameters_k)
        if nk == 0:
            print(f'  ⚠️  Clase {k}: sin muestras en Grupo A')
            continue
        if nk < 2:
            print(f'  ⚠️  Clase {k}: solo {nk} muestra – σ no estimable con ddof=1')
            continue
        mu_k = float(diameters_k.mean())
        sigma_k = float(diameters_k.std(ddof=1))
        params.append({'Clase': k, 'nk': nk, 'mu_mm': mu_k, 'sigma_mm': sigma_k})
        print(f'\n  Clase {k}:')
        print(f'    nk    = {nk:5d}  nódulos (Grupo A)')
        print(f'    μk    = {mu_k:.4f} mm')
        print(f'    σk    = {sigma_k:.4f} mm  (ddof=1)')
    print('\n' + '=' * 80)
    return pd.DataFrame(params)

def _gaussian_likelihood(diameter: float, mu: float, sigma: float) -> float:
    return float(norm.pdf(diameter, loc=mu, scale=sigma))

def assign_ml_labels(df_uncertain: pd.DataFrame, params_df: pd.DataFrame) -> pd.DataFrame:
    if df_uncertain.empty:
        print('  (Grupo B vacío – nada que asignar)')
        return df_uncertain.copy()
    mu: Dict[int, float] = {}
    sigma: Dict[int, float] = {}
    for _, row in params_df.iterrows():
        k = int(row['Clase'])
        mu[k] = float(row['mu_mm'])
        sigma[k] = float(row['sigma_mm'])
    if not mu:
        raise ValueError('No hay parámetros gaussianos disponibles para asignar etiquetas ML.')
    ml_labels = []
    ml_likelihoods_list = []
    fallback_count = 0
    for _, row in df_uncertain.iterrows():
        d = float(row['diameter_mm'])
        try:
            candidate_classes = sorted(eval(row['candidate_classes']))
        except Exception:
            try:
                candidate_classes = sorted(set(eval(row['scores'])))
            except Exception:
                candidate_classes = sorted(mu.keys())
        valid_candidates = [k for k in candidate_classes if k in mu]
        if not valid_candidates:
            valid_candidates = sorted(mu.keys())
            fallback_count += 1
        likelihoods = {k: _gaussian_likelihood(d, mu[k], sigma[k]) for k in valid_candidates}
        best_class = max(likelihoods, key=likelihoods.get)
        ml_labels.append(best_class)
        ml_likelihoods_list.append(str(likelihoods))
    df_out = df_uncertain.copy()
    df_out['malignancy_label'] = ml_labels
    df_out['ml_likelihoods'] = ml_likelihoods_list
    df_out['consensus_method'] = 'maximum_likelihood'
    counts = Counter(ml_labels)
    print(f'\n  Grupo B asignado por ML ({len(df_out)} nódulos):')
    for k in sorted(counts):
        print(f'    Clase {k}: {counts[k]:4d} nódulos')
    if fallback_count > 0:
        print(f'\n  ⚠️  {fallback_count} nódulos usaron fallback (ninguna clase votada tenía parámetros estimados en Grupo A)')
    return df_out

def build_final_dataset(df_majority: pd.DataFrame, df_uncertain_assigned: pd.DataFrame) -> pd.DataFrame:
    df_a = df_majority.copy()
    df_a['label_source'] = 'majority'
    if 'ml_likelihoods' not in df_a.columns:
        df_a['ml_likelihoods'] = ''
    df_b = df_uncertain_assigned.copy()
    df_b['label_source'] = 'maximum_likelihood'
    df_final = pd.concat([df_a, df_b], ignore_index=True)
    df_final = df_final.sort_values(['patient_id', 'cluster_idx']).reset_index(drop=True)
    print('\n' + '=' * 80)
    print('PASO 4 · DATASET FINAL CONSOLIDADO')
    print('=' * 80)
    print(f'  Total nódulos          : {len(df_final)}')
    print(f"    Etiqueta por mayoría : {(df_final['label_source'] == 'majority').sum()}")
    print(f"    Etiqueta por ML      : {(df_final['label_source'] == 'maximum_likelihood').sum()}")
    dist = df_final['malignancy_label'].value_counts().sort_index()
    print('\n  Distribución por clase:')
    for k, n in dist.items():
        print(f'    Clase {k}: {n:5d}  ({n / len(df_final) * 100:.1f} %)')
    print('=' * 80)
    return df_final
COLORS = {1: '#27ae60', 2: '#3498db', 3: '#f1c40f', 4: '#9b59b6', 5: '#c0392b'}
LABELS = {1: 'Muy probable benigno', 2: 'Probablemente benigno', 3: 'Indeterminado', 4: 'Probablemente maligno', 5: 'Muy probable maligno'}

def plot_gaussian_densities(params_df: pd.DataFrame, df_majority: pd.DataFrame, output_dir: str) -> None:
    all_diameters = df_majority['diameter_mm'].dropna()
    if all_diameters.empty:
        print('  ⚠️  Sin datos de diámetro para graficar.')
        return
    x_min = max(0, all_diameters.min() - 5)
    x_max = all_diameters.max() + 10
    x = np.linspace(x_min, x_max, 1000)
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    ax_hist = axes[0]
    for k in range(1, 6):
        d_k = df_majority[df_majority['malignancy_label'] == k]['diameter_mm'].dropna()
        if d_k.empty:
            continue
        ax_hist.hist(d_k, bins=40, alpha=0.5, color=COLORS[k], label=f'Clase {k} (n={len(d_k)})', density=True)
    ax_hist.set_xlabel('Diámetro (mm)', fontsize=13, fontweight='bold')
    ax_hist.set_ylabel('Densidad', fontsize=13, fontweight='bold')
    ax_hist.set_title('Histogramas de diámetro por clase\n(Grupo A – solo mayoría)', fontsize=14)
    ax_hist.legend(fontsize=9)
    ax_hist.grid(True, alpha=0.3)
    ax_dens = axes[1]
    for _, row in params_df.iterrows():
        k = int(row['Clase'])
        mu_k = row['mu_mm']
        sigma_k = row['sigma_mm']
        nk = int(row['nk'])
        y = norm.pdf(x, mu_k, sigma_k)
        ax_dens.plot(x, y, color=COLORS[k], linewidth=3, alpha=0.9, label=f'Clase {k} – {LABELS[k]}\nμ={mu_k:.2f} mm, σ={sigma_k:.2f} mm, n={nk}')
        ax_dens.fill_between(x, 0, y, color=COLORS[k], alpha=0.12)
        ax_dens.axvline(mu_k, color=COLORS[k], linestyle='--', linewidth=1.5, alpha=0.7)
    ax_dens.set_xlabel('Diámetro (mm)', fontsize=13, fontweight='bold')
    ax_dens.set_ylabel('Densidad de probabilidad', fontsize=13, fontweight='bold')
    ax_dens.set_title('Densidades gaussianas N(μk, σk²)\nEstimadas EXCLUSIVAMENTE con Grupo A', fontsize=14)
    ax_dens.legend(fontsize=9, loc='upper right', frameon=True)
    ax_dens.grid(True, alpha=0.3)
    ax_dens.set_xlim(x_min, x_max)
    fig.suptitle('ESTIMACIÓN DE PARÁMETROS GAUSSIANOS – Metodología corregida\nParámetros estimados con nódulos de mayoría absoluta (Grupo A)', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    out_path = os.path.join(output_dir, 'gaussian_densities_GROUP_A.png')
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  ✅ Guardado: gaussian_densities_GROUP_A.png')

def plot_final_distribution(df_final: pd.DataFrame, output_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    ax_bar = axes[0]
    sources = ['majority', 'maximum_likelihood']
    labels_src = ['Grupo A\n(mayoría)', 'Grupo B\n(ML)']
    x_pos = np.arange(5) + 1
    width = 0.35
    counts_maj = [(df_final[df_final['label_source'] == 'majority']['malignancy_label'] == k).sum() for k in range(1, 6)]
    counts_ml = [(df_final[df_final['label_source'] == 'maximum_likelihood']['malignancy_label'] == k).sum() for k in range(1, 6)]
    bars1 = ax_bar.bar(x_pos - width / 2, counts_maj, width, label='Grupo A (mayoría)', color=[COLORS[k] for k in range(1, 6)], alpha=0.8)
    bars2 = ax_bar.bar(x_pos + width / 2, counts_ml, width, label='Grupo B (ML)', color=[COLORS[k] for k in range(1, 6)], alpha=0.4, hatch='//')
    ax_bar.set_xlabel('Clase de malignidad', fontsize=12)
    ax_bar.set_ylabel('Nódulos', fontsize=12)
    ax_bar.set_title('Nódulos por clase y fuente de etiqueta', fontsize=13)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels([f'Clase {k}' for k in range(1, 6)])
    ax_bar.legend()
    ax_bar.grid(True, alpha=0.3, axis='y')
    for bar in bars1:
        h = bar.get_height()
        if h > 0:
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 1, str(int(h)), ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        h = bar.get_height()
        if h > 0:
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 1, str(int(h)), ha='center', va='bottom', fontsize=8)
    ax_final = axes[1]
    for k in range(1, 6):
        d_k = df_final[df_final['malignancy_label'] == k]['diameter_mm'].dropna()
        if d_k.empty:
            continue
        ax_final.hist(d_k, bins=40, alpha=0.5, color=COLORS[k], label=f'Clase {k} (n={len(d_k)})', density=True)
    ax_final.set_xlabel('Diámetro (mm)', fontsize=12)
    ax_final.set_ylabel('Densidad', fontsize=12)
    ax_final.set_title('Distribución de diámetros por clase\n(dataset final: Grupo A + Grupo B ML)', fontsize=13)
    ax_final.legend(fontsize=9)
    ax_final.grid(True, alpha=0.3)
    fig.suptitle(f'DATASET FINAL CONSOLIDADO  –  N = {len(df_final):,} nódulos únicos', fontsize=15, fontweight='bold')
    plt.tight_layout()
    out_path = os.path.join(output_dir, 'dataset_final_distribution.png')
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  ✅ Guardado: dataset_final_distribution.png')

def plot_ml_assignment_example(df_uncertain: pd.DataFrame, params_df: pd.DataFrame, output_dir: str, n_examples: int=6) -> None:
    if df_uncertain.empty or params_df.empty:
        return
    mu = {int(r['Clase']): r['mu_mm'] for _, r in params_df.iterrows()}
    sigma = {int(r['Clase']): r['sigma_mm'] for _, r in params_df.iterrows()}
    classes = sorted(mu.keys())
    sample = df_uncertain.dropna(subset=['diameter_mm']).head(n_examples)
    n = len(sample)
    if n == 0:
        return
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = np.array(axes).flatten()
    for idx, (_, row) in enumerate(sample.iterrows()):
        d = float(row['diameter_mm'])
        scores_str = row.get('scores', '[]')
        try:
            candidate_classes = sorted(eval(row['candidate_classes']))
        except Exception:
            try:
                candidate_classes = sorted(set(eval(str(scores_str))))
            except Exception:
                candidate_classes = classes
        valid_candidates = [k for k in candidate_classes if k in mu]
        if not valid_candidates:
            valid_candidates = classes
        likelihoods = {k: _gaussian_likelihood(d, mu[k], sigma[k]) for k in valid_candidates}
        best = max(likelihoods, key=likelihoods.get)
        ax = axes[idx]
        bar_colors = [COLORS.get(k, 'gray') for k in valid_candidates]
        bar_vals = [likelihoods[k] for k in valid_candidates]
        bars = ax.bar(valid_candidates, bar_vals, color=bar_colors, alpha=0.8)
        win_idx = valid_candidates.index(best)
        bars[win_idx].set_edgecolor('black')
        bars[win_idx].set_linewidth(2.5)
        ax.set_title(f'd* = {d:.1f} mm  |  Votos: {scores_str}\nClases evaluadas: {valid_candidates}\n→ Clase asignada: {best}', fontsize=8)
        ax.set_xlabel('Clase', fontsize=8)
        ax.set_ylabel('f(d* | Ck)', fontsize=8)
        ax.set_xticks(valid_candidates)
        ax.grid(True, alpha=0.3, axis='y')
    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)
    fig.suptitle('Ejemplos de asignación ML para nódulos sin mayoría (Grupo B)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    out_path = os.path.join(output_dir, 'ml_assignment_examples.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  ✅ Guardado: ml_assignment_examples.png')

def main():
    parser = argparse.ArgumentParser(description='Genera parámetros gaussianos CORRECTOS para LIDC-IDRI.')
    parser.add_argument('--input-root', required=True, help='Ruta raíz a los DICOMs de LIDC-IDRI.')
    parser.add_argument('--output-dir', required=True, help='Directorio de salida.')
    parser.add_argument('--max-patients', type=int, default=0, help='Número máximo de pacientes a procesar (0 = todos).')
    parser.add_argument('--clevel', type=float, default=0.5, help='Nivel de consenso para máscara pylidc (default: 0.5).')
    parser.add_argument('--min-diameter', type=float, default=3.0, help='Diámetro mínimo en mm para incluir nódulo (default: 3.0).')
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print('\n' + '=' * 80)
    print('PIPELINE: ESTIMACIÓN GAUSSIANA CORRECTA PARA LIDC-IDRI')
    print('Metodología: Grupo A → parámetros · Grupo B → etiqueta ML')
    print('=' * 80)
    df_all = collect_unique_nodules(args.input_root, max_patients=args.max_patients, clevel=args.clevel, min_diameter=args.min_diameter)
    df_majority = df_all[df_all['consensus_method'] == 'majority'].copy()
    df_uncertain = df_all[df_all['consensus_method'] == 'uncertain'].copy()
    df_majority.to_csv(os.path.join(args.output_dir, 'group_A_majority.csv'), index=False)
    df_uncertain.to_csv(os.path.join(args.output_dir, 'group_B_uncertain.csv'), index=False)
    print(f'\n  💾 group_A_majority.csv  ({len(df_majority)} nódulos)')
    print(f'  💾 group_B_uncertain.csv ({len(df_uncertain)} nódulos)')
    params_df = estimate_gaussian_parameters(df_majority)
    if params_df.empty:
        print('\n❌ No se pudieron estimar parámetros gaussianos. Verifica que haya nódulos con mayoría absoluta.')
        sys.exit(1)
    params_path = os.path.join(args.output_dir, 'gaussian_parameters_GROUP_A.csv')
    params_df.to_csv(params_path, index=False)
    print(f'\n  💾 gaussian_parameters_GROUP_A.csv')
    print('\n  Parámetros estimados:')
    print(params_df.to_string(index=False))
    print('\n' + '=' * 80)
    print('PASO 3 · ASIGNACIÓN ML PARA GRUPO B (nódulos inciertos)')
    print('=' * 80)
    df_uncertain_assigned = assign_ml_labels(df_uncertain, params_df)
    df_final = build_final_dataset(df_majority, df_uncertain_assigned)
    final_path = os.path.join(args.output_dir, 'unique_nodules_with_ml_labels.csv')
    df_final.to_csv(final_path, index=False)
    print(f'\n  💾 unique_nodules_with_ml_labels.csv  ⭐  (DATASET FINAL)')
    print('\n' + '=' * 80)
    print('PASO 5 · GENERANDO GRÁFICAS')
    print('=' * 80)
    plot_gaussian_densities(params_df, df_majority, args.output_dir)
    plot_final_distribution(df_final, args.output_dir)
    plot_ml_assignment_example(df_uncertain_assigned, params_df, args.output_dir)
    print('\n' + '=' * 80)
    print('✅  PROCESO COMPLETADO')
    print('=' * 80)
    print(f'\n📁 Archivos en: {args.output_dir}/')
    print()
    print('  PARÁMETROS (para usar en consensus_ml.py / labeling.py):')
    print('    ⭐ gaussian_parameters_GROUP_A.csv')
    print()
    print('  DATASETS:')
    print('    ⭐ unique_nodules_with_ml_labels.csv   ← usar en el pipeline')
    print('    • group_A_majority.csv                ← solo nódulos con mayoría')
    print('    • group_B_uncertain.csv               ← nódulos inciertos (antes de ML)')
    print()
    print('  GRÁFICAS:')
    print('    • gaussian_densities_GROUP_A.png')
    print('    • dataset_final_distribution.png')
    print('    • ml_assignment_examples.png')
    print()
    print('  SIGUIENTE PASO:')
    print('    Actualiza GAUSSIAN_PARAMS_PATH en labeling_MODIFIED.py para')
    print(f'    apuntar a: {params_path}')
    print('=' * 80)
if __name__ == '__main__':
    main()
