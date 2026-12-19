import ast
import json
import os
import sys
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import norm
_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_DIR)
sys.path.insert(0, _DIR)
from split_utils import env_provenance
GAUSS_DIR = os.path.join(_ROOT, 'gaussian_densities')
LIDC = os.path.join(_ROOT, 'LIDC_processed')
OUT_DIR = os.path.join(_DIR, 'runs', 'grupoB')
BENIGNAS = {1, 2}
MALIGNAS = {4, 5}
EXCLUIDA = 3

def cargar_parametros():
    p = pd.read_csv(os.path.join(GAUSS_DIR, 'gaussian_parameters_GROUP_A.csv'))
    mu = {int(r['Clase']): float(r['mu_mm']) for _, r in p.iterrows()}
    sd = {int(r['Clase']): float(r['sigma_mm']) for _, r in p.iterrows()}
    return (mu, sd, p)

def parse_lista(x):
    if isinstance(x, (list, tuple)):
        return list(x)
    try:
        return list(ast.literal_eval(str(x)))
    except Exception:
        return []

def pluralidad(scores):
    if not scores:
        return (False, None)
    c = Counter(scores).most_common()
    best_class, best_count = c[0]
    if len(c) == 1 or best_count > c[1][1]:
        return (True, best_class)
    return (False, None)

def etiqueta_ml(diam, candidatas, mu, sd):
    lik = {k: float(norm.pdf(diam, loc=mu[k], scale=sd[k])) for k in candidatas if k in mu}
    if not lik:
        return (None, {})
    return (max(lik, key=lik.get), lik)

def cruces_analiticos(mu, sd):
    out = {}
    for b in sorted(BENIGNAS):
        for m in sorted(MALIGNAS):
            xs = np.linspace(0.0, 60.0, 600001)
            f = norm.pdf(xs, mu[b], sd[b]) - norm.pdf(xs, mu[m], sd[m])
            sign = np.sign(f)
            idx = np.where(np.diff(sign) != 0)[0]
            raices = [float(xs[i] - f[i] * (xs[i + 1] - xs[i]) / (f[i + 1] - f[i])) for i in idx]
            raices = [r for r in raices if mu[b] < r < mu[m] + 3 * sd[m]]
            out[f'{b}v{m}'] = raices[0] if raices else float('nan')
    return out

def main():
    prov = env_provenance()
    os.makedirs(OUT_DIR, exist_ok=True)
    mu, sd, params_df = cargar_parametros()
    print('=' * 92)
    print('ORDEN (1) — Reimplementación y verificación de la regla del Grupo B')
    print(f"  inicio={prov['started_at']}")
    print('=' * 92)
    print('\nParámetros gaussianos ajustados sobre el Grupo A:')
    for k in sorted(mu):
        print(f'    clase {k}:  mu={mu[k]:.6f} mm   sigma={sd[k]:.6f} mm')
    cr = cruces_analiticos(mu, sd)
    print('\nCruces analíticos benigno-vs-maligno (recomputados):')
    for k, v in cr.items():
        print(f'    {k} = {v:.3f} mm')
    print('  (tesis: 1v4=8.597, 2v4=8.466, 1v5=10.174, 2v5=10.466)')
    src = os.path.join(GAUSS_DIR, 'unique_nodules_with_ml_labels.csv')
    df = pd.read_csv(src)
    print(f'\nFuente: {os.path.relpath(src, _ROOT)}  ({len(df)} nódulos)')
    print(f"  reparto almacenado: {dict(df['consensus_method'].value_counts())}")
    df['scores_l'] = df['scores'].apply(parse_lista)
    df['cand_l'] = df['candidate_classes'].apply(parse_lista) if 'candidate_classes' in df.columns else df['scores_l'].apply(lambda s: sorted(set(s)))
    rec_grupo, rec_label, rec_lik = ([], [], [])
    for _, r in df.iterrows():
        sc = r['scores_l']
        has, cls = pluralidad(sc)
        if has:
            rec_grupo.append('majority')
            rec_label.append(cls)
            rec_lik.append({})
        else:
            cand = sorted(set(sc))
            lab, lik = etiqueta_ml(float(r['diameter_mm']), cand, mu, sd)
            rec_grupo.append('maximum_likelihood')
            rec_label.append(lab)
            rec_lik.append(lik)
    df['grupo_rec'] = rec_grupo
    df['label_rec'] = rec_label
    ok_grupo = (df['grupo_rec'] == df['consensus_method']).mean()
    print(f"\n── Reproducción de la PARTICIÓN A/B: {100 * ok_grupo:.4f}% ({int((df['grupo_rec'] == df['consensus_method']).sum())}/{len(df)})")
    B = df[df['consensus_method'] == 'maximum_likelihood'].copy()
    A = df[df['consensus_method'] == 'majority'].copy()
    okA = (A['label_rec'] == A['malignancy_label']).mean()
    okB = (B['label_rec'] == B['malignancy_label']).mean()
    print(f"── Reproducción de la ETIQUETA 1-5, Grupo A: {100 * okA:.4f}% ({int((A['label_rec'] == A['malignancy_label']).sum())}/{len(A)})")
    print(f"── Reproducción de la ETIQUETA 1-5, Grupo B: {100 * okB:.4f}% ({int((B['label_rec'] == B['malignancy_label']).sum())}/{len(B)})")
    disc = B[B['label_rec'] != B['malignancy_label']]
    if len(disc):
        print(f'\n  DISCREPANCIAS en Grupo B ({len(disc)}):')
        for _, r in disc.head(25).iterrows():
            print(f"    {r['patient_id']} cl{r.get('cluster_idx', '?')}  d={r['diameter_mm']:.4f}mm  votos={r['scores_l']}  almacenado={r['malignancy_label']}  reimplementado={r['label_rec']}")
    else:
        print('\n  Sin discrepancias en Grupo B: la regla reproduce el 100%.')

    def clasifica_C(cand):
        c = set(cand)
        tiene_b = bool(c & BENIGNAS)
        tiene_m = bool(c & MALIGNAS)
        tiene_3 = EXCLUIDA in c
        if tiene_b and tiene_m:
            return 'cruza_frontera'
        if tiene_b and (not tiene_m):
            return 'solo_benignas(+3)' if tiene_3 else 'solo_benignas'
        if tiene_m and (not tiene_b):
            return 'solo_malignas(+3)' if tiene_3 else 'solo_malignas'
        return 'solo_clase3'
    B['C'] = B['scores_l'].apply(lambda s: sorted(set(s)))
    B['tipo_C'] = B['C'].apply(clasifica_C)
    B['binaria'] = B['malignancy_label'].apply(lambda k: 'benigno' if k in BENIGNAS else 'maligno' if k in MALIGNAS else 'excluido(3)')
    print('\n' + '=' * 92)
    print('¿EN CUÁNTOS CASOS DECIDE EL DIÁMETRO LA ETIQUETA BINARIA?')
    print('=' * 92)
    print(f'  Grupo B total: {len(B)} nódulos')
    print('\n  Composición del conjunto candidato C = set(votos):')
    for t, n in B['tipo_C'].value_counts().items():
        print(f'    {t:22s} {n:4d}  ({100 * n / len(B):5.2f}%)')
    cruza = B[B['tipo_C'] == 'cruza_frontera']
    print(f'\n  >>> EMPATES QUE CRUZAN LA FRONTERA BENIGNO-MALIGNO: {len(cruza)}')
    print(f'      Son los ÚNICOS en los que el diámetro decide benigno vs maligno.')
    print(f"      Resultado de esos {len(cruza)}: {dict(cruza['binaria'].value_counts())}")
    if len(cruza):
        print(f"      Reparto de C: {dict(Counter(map(str, cruza['C'])))}")
    print(f'\n  Los otros {len(B) - len(cruza)} nódulos del Grupo B: el diámetro elige entre')
    print(f'      clases del MISMO lado binario (o con la 3), así que la etiqueta binaria')
    print(f'      NO depende del diámetro.')
    print('\n' + '=' * 92)
    print('EMPATES QUE INVOLUCRAN LA CLASE 3 (excluida de la clasificación binaria)')
    print('=' * 92)
    con3 = B[B['C'].apply(lambda c: EXCLUIDA in c)]
    gano3 = B[B['malignancy_label'] == EXCLUIDA]
    print(f'  Nódulos del Grupo B con la clase 3 entre las candidatas : {len(con3)}')
    print(f'  Nódulos del Grupo B donde la clase 3 GANÓ el argmax      : {len(gano3)}')
    print(f'    -> esos {len(gano3)} reciben malignancy_label=3 y quedan EXCLUIDOS del')
    print(f'       dataset de clasificación binaria (dataset.py: has_nodule=False).')
    print(f'       El diámetro decidió que salieran del estudio, no su etiqueta binaria.')
    perdidos_por_3 = con3[con3['malignancy_label'] == EXCLUIDA]
    print(f'  De los {len(con3)} con 3 candidata, se perdieron {len(perdidos_por_3)} ({100 * len(perdidos_por_3) / max(len(con3), 1):.1f}%)')
    sobreviven3 = con3[con3['malignancy_label'] != EXCLUIDA]
    print(f"  Los {len(sobreviven3)} restantes sobrevivieron con etiqueta: {dict(sobreviven3['malignancy_label'].value_counts().sort_index())}")
    B_bin = B[B['malignancy_label'].isin([1, 2, 4, 5])]
    cruza_bin = B_bin[B_bin['tipo_C'] == 'cruza_frontera']
    print('\n' + '=' * 92)
    print('RESUMEN OPERATIVO PARA EL MANUSCRITO')
    print('=' * 92)
    print(f'  Nódulos únicos totales                                   : {len(df)}')
    print(f'  Grupo A (pluralidad de radiólogos)                        : {len(A)}')
    print(f'  Grupo B (empate -> ML gaussiano sobre el diámetro)        : {len(B)}')
    print(f'  Grupo B que sobrevive al filtro binario (label != 3)      : {len(B_bin)}')
    print(f'  De esos, con el diámetro decidiendo benigno vs maligno    : {len(cruza_bin)}  ({100 * len(cruza_bin) / max(len(B_bin), 1):.2f}% del Grupo B binario, {100 * len(cruza_bin) / len(df):.2f}% del total)')
    print(f'  Grupo B binario cuya etiqueta NO depende del diámetro     : {len(B_bin) - len(cruza_bin)}')
    B_out = B[['patient_id', 'cluster_idx', 'diameter_mm', 'scores', 'C', 'tipo_C', 'malignancy_label', 'label_rec', 'binaria']].copy()
    B_out['coincide'] = (B['label_rec'] == B['malignancy_label']).values
    B_out.to_csv(os.path.join(OUT_DIR, 'grupoB_verificacion.csv'), index=False)
    if len(disc):
        disc.to_csv(os.path.join(OUT_DIR, 'grupoB_discrepancias.csv'), index=False)
    resumen = dict(provenance=prov, parametros={str(k): dict(mu=mu[k], sigma=sd[k]) for k in sorted(mu)}, cruces_recomputados=cr, n_total=int(len(df)), n_grupo_a=int(len(A)), n_grupo_b=int(len(B)), reproduccion_particion_pct=float(100 * ok_grupo), reproduccion_label_grupo_a_pct=float(100 * okA), reproduccion_label_grupo_b_pct=float(100 * okB), n_discrepancias_b=int(len(disc)), composicion_C={k: int(v) for k, v in B['tipo_C'].value_counts().items()}, n_cruzan_frontera=int(len(cruza)), cruzan_frontera_resultado={k: int(v) for k, v in cruza['binaria'].value_counts().items()}, n_con_clase3_candidata=int(len(con3)), n_clase3_gana=int(len(gano3)), n_grupo_b_binario=int(len(B_bin)), n_grupo_b_binario_decidido_por_diametro=int(len(cruza_bin)))
    with open(os.path.join(OUT_DIR, 'grupoB_verificacion.json'), 'w') as f:
        json.dump(resumen, f, indent=2, default=str)
    print('\n' + '-' * 92)
    print('Contraste con los nodule_manifest.csv que consume el pipeline:')
    tot = {}
    for s in ('train', 'val', 'test'):
        m = pd.read_csv(os.path.join(LIDC, s, 'manifests', 'nodule_manifest.csv'))
        vc = m['consensus_method'].value_counts()
        tot[s] = dict(total=len(m), majority=int(vc.get('majority', 0)), ml=int(vc.get('maximum_likelihood', 0)))
        print(f"  {s:6s} total={len(m):5d}  majority={tot[s]['majority']:5d}  maximum_likelihood={tot[s]['ml']:4d}")
    gt = sum((v['total'] for v in tot.values()))
    gml = sum((v['ml'] for v in tot.values()))
    print(f'  TOTAL  total={gt:5d}  maximum_likelihood={gml:4d}')
    print(f'  (el CSV de etiquetado tiene {len(df)} nódulos y {len(B)} de Grupo B; la diferencia son nódulos que no llegaron a producir parche 3D)')
    resumen['manifests'] = tot
    with open(os.path.join(OUT_DIR, 'grupoB_verificacion.json'), 'w') as f:
        json.dump(resumen, f, indent=2, default=str)
    print(f"\n  -> {os.path.join(OUT_DIR, 'grupoB_verificacion.csv')}")
    print(f"  -> {os.path.join(OUT_DIR, 'grupoB_verificacion.json')}")
    print('\n' + '-' * 92)
    print('NOTA: lidc_preprocessing/consensus_ml.py implementa una regla DISTINTA')
    print('(mayoría absoluta >50% y ML solo entre las clases empatadas en el primer')
    print('puesto) y lee un CSV con otro nombre y otras columnas. No es el script que')
    print('generó el dataset; el que lo generó es generate_correct_gaussian_parameters.py.')
if __name__ == '__main__':
    main()
