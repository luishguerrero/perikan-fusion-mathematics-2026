import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import math
import warnings
warnings.filterwarnings('ignore')
import pylidc as pl
from pylidc.utils import consensus
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11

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

def calculate_consensus_label(annotations):
    scores = []
    for ann in annotations:
        m = ann.malignancy
        if m is not None:
            scores.append(int(m))
    if len(scores) == 0:
        return None
    counter = Counter(scores)
    most_common_class, most_common_count = counter.most_common(1)[0]
    if most_common_count > len(scores) / 2:
        return most_common_class
    else:
        median = float(np.median(scores))
        return int(math.ceil(median))

def calculate_diameter(annotations, spacing):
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

def collect_nodules_from_lidc(input_root: str, max_patients: int=0):
    ensure_pylidc_config(input_root)
    print('\n' + '=' * 80)
    print('RECOPILANDO NÓDULOS DESDE LIDC-IDRI')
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
                label = calculate_consensus_label(cluster)
                if label is None:
                    excluded_nodules += 1
                    continue
                diameter = calculate_diameter(cluster, spacing)
                if diameter is None or diameter < 3.0:
                    excluded_nodules += 1
                    continue
                nodules_data.append({'patient_id': patient_id, 'malignancy_label': label, 'diameter_mm': diameter})
        except Exception as e:
            continue
    print('\n' + '=' * 80)
    print(f'✅ Nódulos únicos recopilados: {len(nodules_data)}')
    print(f'   Total nódulos encontrados: {total_nodules}')
    print(f'   Nódulos excluidos: {excluded_nodules}')
    print('=' * 80)
    return pd.DataFrame(nodules_data)

def plot_histogram(df: pd.DataFrame, output_path: str):
    print(f'\n📊 Generando histograma con {len(df)} nódulos...')
    fig, ax = plt.subplots(figsize=(18, 10))
    colors = ['#27ae60', '#3498db', '#f1c40f', '#9b59b6', '#c0392b']
    d_max = df['diameter_mm'].max()
    bins = np.arange(0, d_max + 1, 1)
    for k in range(1, 6):
        data_k = df[df['malignancy_label'] == k]['diameter_mm'].values
        n_k = len(data_k)
        print(f'   Clase {k}: {n_k:4d} nódulos')
        ax.hist(data_k, bins=bins, alpha=0.55, color=colors[k - 1], edgecolor='black', linewidth=0.4, label=f'Clase {k} (n={n_k})')
    ax.set_xlabel('Diámetro (mm)', fontweight='bold', fontsize=14)
    ax.set_ylabel('Frecuencia', fontweight='bold', fontsize=14)
    ax.set_title('DISTRIBUCIÓN DEL DIÁMETRO: Comparación entre Clases\n(Histogramas Superpuestos)', fontweight='bold', fontsize=16, pad=15)
    ax.legend(fontsize=11, loc='upper right', frameon=True, framealpha=0.95, edgecolor='black')
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_xlim(0, min(d_max + 2, 65))
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    d_min = df['diameter_mm'].min()
    info_text = f'Total: {len(df):,} nódulos\nRango: [{d_min:.1f}, {d_max:.1f}] mm'
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=11, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black', linewidth=1))
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'\n✅ Histograma guardado: {output_path}')

def print_statistics(df: pd.DataFrame):
    print('\n' + '=' * 80)
    print('ESTADÍSTICAS POR CLASE')
    print('=' * 80)
    print(f"\n{'Clase':<8} {'n':<8} {'μ (mm)':<12} {'σ (mm)':<12} {'Min':<10} {'Max':<10}")
    print('-' * 70)
    for k in range(1, 6):
        data_k = df[df['malignancy_label'] == k]['diameter_mm']
        if len(data_k) == 0:
            continue
        print(f'Clase {k}   {len(data_k):<8d} {data_k.mean():<12.3f} {data_k.std(ddof=1):<12.3f} {data_k.min():<10.3f} {data_k.max():<10.3f}')
    print('-' * 70)
    print(f'Total    {len(df):<8d}')
    print('=' * 80)

def main():
    parser = argparse.ArgumentParser(description='Genera histograma leyendo LIDC-IDRI directamente')
    parser.add_argument('--input-root', required=True, help='Ruta a LIDC-IDRI')
    parser.add_argument('--output-path', default='./histogram_final.png', help='Ruta de salida del PNG')
    parser.add_argument('--max-patients', type=int, default=0, help='Limitar pacientes (0=todos)')
    args = parser.parse_args()
    df = collect_nodules_from_lidc(args.input_root, args.max_patients)
    if len(df) == 0:
        print('❌ No se encontraron nódulos válidos')
        return
    print_statistics(df)
    plot_histogram(df, args.output_path)
    print('\n' + '=' * 80)
    print('✅ COMPLETADO')
    print('=' * 80)
    print(f'\n📊 Histograma: {args.output_path}')
    print(f'📊 Total nódulos: {len(df)}')
if __name__ == '__main__':
    main()
