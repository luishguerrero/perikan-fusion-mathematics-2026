import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import norm
from collections import Counter
import math
import warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, __import__('os').environ.get('PERIKAN_ROOT', '.') + '/lidc_preprocessing')
import pylidc as pl
from pylidc.utils import consensus

def ensure_pylidc_config(lidc_root: str):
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
    print(f'✅ PyLIDC configurado: {lidc_root}')

def calculate_consensus_label_majority(annotations) -> dict:
    scores = []
    for ann in annotations:
        m = ann.malignancy
        if m is not None:
            scores.append(int(m))
    if len(scores) == 0:
        return {'label': None, 'method': 'none', 'scores': []}
    counter = Counter(scores)
    most_common_class, most_common_count = counter.most_common(1)[0]
    if most_common_count > len(scores) / 2:
        return {'label': most_common_class, 'method': 'majority', 'scores': scores}
    else:
        median = float(np.median(scores))
        label = int(math.ceil(median))
        return {'label': label, 'method': 'median', 'scores': scores}

def calculate_diameter_from_consensus(annotations, spacing):
    try:
        mask, cbbox, _ = consensus(annotations, clevel=0.5, pad=None)
    except:
        return None
    if mask is None or np.sum(mask) == 0:
        return None
    voxel_vol = float(np.prod(spacing))
    vol_mm3 = float(np.sum(mask >= 0.5)) * voxel_vol
    if vol_mm3 <= 0:
        return None
    diameter = 2.0 * (3.0 * vol_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0)
    return float(diameter)

def collect_unique_nodules(input_root: str, max_patients: int=0):
    ensure_pylidc_config(input_root)
    print('\n' + '=' * 80)
    print('RECOPILANDO NÓDULOS ÚNICOS CON CONSENSO')
    print('=' * 80)
    scans = pl.query(pl.Scan).all()
    patient_ids = sorted({s.patient_id for s in scans})
    if max_patients > 0:
        patient_ids = patient_ids[:max_patients]
    print(f'Total pacientes: {len(patient_ids)}')
    nodules_data = []
    total_nodules = 0
    excluded_nodules = 0
    for i, patient_id in enumerate(patient_ids, 1):
        if i % 100 == 0:
            print(f'  Procesados {i}/{len(patient_ids)} pacientes...')
        try:
            scans_patient = pl.query(pl.Scan).filter(pl.Scan.patient_id == patient_id).all()
            if not scans_patient:
                continue
            scan = scans_patient[0]
            pixel_spacing = scan.pixel_spacing
            slice_spacing = scan.slice_spacing or scan.slice_thickness
            spacing = (float(slice_spacing), float(pixel_spacing), float(pixel_spacing))
            clusters = scan.cluster_annotations()
            for cluster_idx, cluster in enumerate(clusters):
                total_nodules += 1
                consensus_info = calculate_consensus_label_majority(cluster)
                if consensus_info['label'] is None:
                    excluded_nodules += 1
                    continue
                diameter = calculate_diameter_from_consensus(cluster, spacing)
                if diameter is None or diameter < 3.0:
                    excluded_nodules += 1
                    continue
                nodules_data.append({'patient_id': patient_id, 'cluster_idx': cluster_idx, 'malignancy_label': consensus_info['label'], 'consensus_method': consensus_info['method'], 'diameter_mm': diameter, 'num_annotations': len(cluster), 'scores': str(consensus_info['scores'])})
        except Exception as e:
            print(f'  ⚠️ Error en {patient_id}: {e}')
            continue
    print('\n' + '=' * 80)
    print(f'✅ Nódulos únicos recopilados: {len(nodules_data)}')
    print(f'   Total nódulos encontrados: {total_nodules}')
    print(f'   Nódulos excluidos: {excluded_nodules}')
    print('=' * 80)
    return pd.DataFrame(nodules_data)

def estimate_gaussian_parameters(df: pd.DataFrame) -> pd.DataFrame:
    print('\n' + '=' * 80)
    print('ESTIMACIÓN DE PARÁMETROS GAUSSIANOS POR CLASE')
    print('=' * 80)
    params = []
    for k in range(1, 6):
        diameter_k = df[df['malignancy_label'] == k]['diameter_mm'].dropna()
        n_k = len(diameter_k)
        if n_k == 0:
            print(f'\n⚠️ Clase {k}: Sin muestras')
            continue
        mu_k = diameter_k.mean()
        sigma_k = diameter_k.std(ddof=1)
        params.append({'Clase': k, 'nₖ': n_k, 'μₖ (mm)': mu_k, 'σₖ (mm)': sigma_k})
        print(f'\nClase {k}:')
        print(f'  nₖ = {n_k:4d} nódulos únicos')
        print(f'  μₖ = {mu_k:.3f} mm')
        print(f'  σₖ = {sigma_k:.3f} mm (ddof=1)')
    print('\n' + '=' * 80)
    return pd.DataFrame(params)

def plot_corrected_densities(params_df: pd.DataFrame, df: pd.DataFrame, output_dir: str):
    print('\n📊 Generando gráfica de densidades...')
    fig, ax = plt.subplots(figsize=(16, 9))
    COLORS = ['#27ae60', '#3498db', '#f1c40f', '#9b59b6', '#c0392b']
    LABELS = ['Benigno', 'Prob. Benigno', 'Indeterminado', 'Prob. Maligno', 'Maligno']
    x_min = df['diameter_mm'].min() - 2
    x_max = df['diameter_mm'].max() + 2
    x = np.linspace(x_min, x_max, 1000)
    for i, row in params_df.iterrows():
        k = int(row['Clase'])
        mu_k = row['μₖ (mm)']
        sigma_k = row['σₖ (mm)']
        n_k = int(row['nₖ'])
        gaussian_density = norm.pdf(x, mu_k, sigma_k)
        ax.plot(x, gaussian_density, color=COLORS[k - 1], linewidth=3.5, alpha=0.9, label=f'Clase {k} ({LABELS[k - 1]})\nμ={mu_k:.2f} mm, σ={sigma_k:.2f} mm\nn={n_k}')
        ax.fill_between(x, 0, gaussian_density, color=COLORS[k - 1], alpha=0.15)
        ax.axvline(mu_k, color=COLORS[k - 1], linestyle='--', linewidth=2, alpha=0.7)
    ax.set_xlabel('Diámetro del Nódulo (mm)', fontweight='bold', fontsize=14)
    ax.set_ylabel('Densidad de Probabilidad', fontweight='bold', fontsize=14)
    ax.set_title('DENSIDADES GAUSSIANAS CORREGIDAS: Nódulos Únicos con Consenso\n' + 'Modelado como N(μₖ, σₖ²) con Corrección de Bessel (ddof=1)', fontweight='bold', fontsize=16, pad=20)
    ax.legend(fontsize=10, loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True, shadow=True, title='Parámetros Gaussianos', title_fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(x_min, x_max)
    n_total = len(df)
    info_text = f'Dataset: N = {n_total:,} nódulos únicos\nEstimación: ML con ddof=1\nCORREGIDO: Un nódulo = una muestra'
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'gaussian_densities_CORRECTED.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✅ Guardado: gaussian_densities_CORRECTED.png')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-root', required=True, help='Ruta a LIDC-IDRI')
    parser.add_argument('--output-dir', required=True, help='Directorio de salida para parámetros corregidos')
    parser.add_argument('--max-patients', type=int, default=0, help='Limitar pacientes (0=todos)')
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    df_nodules = collect_unique_nodules(args.input_root, args.max_patients)
    nodules_csv = os.path.join(args.output_dir, 'unique_nodules_dataset.csv')
    df_nodules.to_csv(nodules_csv, index=False)
    print(f'\n✅ Dataset de nódulos guardado: {nodules_csv}')
    params_df = estimate_gaussian_parameters(df_nodules)
    params_csv = os.path.join(args.output_dir, 'gaussian_parameters_CORRECTED.csv')
    params_df.to_csv(params_csv, index=False)
    print('\n' + '=' * 80)
    print('PARÁMETROS GAUSSIANOS CORREGIDOS')
    print('=' * 80)
    print(params_df.to_string(index=False))
    print('=' * 80)
    plot_corrected_densities(params_df, df_nodules, args.output_dir)
    print('\n' + '=' * 80)
    print('ANÁLISIS DE MÉTODOS DE CONSENSO')
    print('=' * 80)
    method_counts = df_nodules['consensus_method'].value_counts()
    print(method_counts)
    print(f"\nMayoría: {method_counts.get('majority', 0)} nódulos ({method_counts.get('majority', 0) / len(df_nodules) * 100:.1f}%)")
    print(f"Mediana: {method_counts.get('median', 0)} nódulos ({method_counts.get('median', 0) / len(df_nodules) * 100:.1f}%)")
    print('=' * 80)
    print('\n' + '=' * 80)
    print('✅ PROCESO COMPLETADO')
    print('=' * 80)
    print(f'\n📁 Archivos generados en: {args.output_dir}/')
    print('  1. gaussian_parameters_CORRECTED.csv    ⭐ PARÁMETROS CORRECTOS')
    print('  2. unique_nodules_dataset.csv           - Dataset completo')
    print('  3. gaussian_densities_CORRECTED.png     - Gráfica')
    print('\n💡 SIGUIENTE PASO:')
    print('  Usar gaussian_parameters_CORRECTED.csv en consensus_ml.py')
if __name__ == '__main__':
    main()
