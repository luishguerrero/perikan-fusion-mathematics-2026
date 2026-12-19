import glob
import json
import os
import sys
from datetime import datetime
import numpy as np
import pandas as pd
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
RUNS = os.path.join(_DIR, 'runs')
BASE = os.path.join(RUNS, 'baselines')
SUBSETS = ('grupo_A', 'test_completo', 'grupo_B')
TITULO_SUB = {'grupo_A': 'Grupo A — consenso por pluralidad de radiólogos (n = 170) · **PRIMARIO**', 'test_completo': 'Test completo (n = 225) · secundario', 'grupo_B': 'Grupo B — etiqueta asignada por densidad gaussiana del diámetro (n = 55) · aparte'}
ORDEN = ['MHA-4h+KAN_factorial', 'MHA-4h+KAN_rearranque', 'T0bis_solo_latente_MHA4h_KAN', 'T0-a_LR_solo_tamano', 'T0-a2_LR_volumen_fisico', 'T0-b_LR_geo4', 'T0-c_RF_geo4', 'C_linear_probe_GAP772', 'B_cnn3d_resnet18', 'A_radiomics_RF']
ETIQUETA = {'MHA-4h+KAN_factorial': 'MHA-4h+KAN (final, tab. factorial)', 'MHA-4h+KAN_rearranque': 'MHA-4h+KAN (final, rearranque)', 'T0bis_solo_latente_MHA4h_KAN': 'T0-bis · solo latente, sin f_geo (HP re-buscados)', 'T0-a_LR_solo_tamano': 'T0-a · LR, 1 var. (fracción de vóxeles)', 'T0-a2_LR_volumen_fisico': 'T0-a2 · LR, 1 var. (volumen físico mm³)', 'T0-b_LR_geo4': 'T0-b · LR, f_geo (4 var.)', 'T0-c_RF_geo4': 'T0-c · RF, f_geo (4 var.)', 'C_linear_probe_GAP772': 'C · sonda lineal, GAP-772 congelado', 'B_cnn3d_resnet18': 'B · CNN 3D ResNet-18 desde cero', 'A_radiomics_RF': 'A · radiómicas + RF (NoduleX)'}
PENDIENTES_ESPERADOS = ['A_radiomics_RF']

def _leer_csv(path):
    try:
        if not os.path.exists(path) or os.path.getsize(path) < 8:
            return None
        d = pd.read_csv(path)
        return d if len(d) else None
    except Exception:
        return None

def _f(v, nd=4):
    if v is None or v == '' or (isinstance(v, float) and np.isnan(v)):
        return '—'
    if isinstance(v, str):
        return v
    return f'{v:.{nd}f}'

def cargar_evals():
    out = {}
    for p in sorted(glob.glob(os.path.join(BASE, 'eval_*.json'))):
        nm = os.path.basename(p)[len('eval_'):-len('.json')]
        if '_2026' in nm:
            continue
        try:
            out[nm] = json.load(open(p))
        except Exception as e:
            print(f'  aviso: no se pudo leer {p}: {e}')
    return out

def orden_key(n):
    return ORDEN.index(n) if n in ORDEN else 99

def build_comparison(evals):
    rows = []
    for nm in sorted(evals, key=orden_key):
        e = evals[nm]
        for s in SUBSETS:
            ci = e.get('subconjuntos', {}).get(s)
            if not ci:
                continue
            p, c = (ci['point'], ci['ci95'])
            rows.append(dict(method=nm, etiqueta=ETIQUETA.get(nm, nm), subset=s, n=ci['n'], macro_f1=p['f1'], ci_low=c['f1'][0], ci_high=c['f1'][1], mcc=p['mcc'], mcc_ci_low=c['mcc'][0], mcc_ci_high=c['mcc'][1], auc=p['auc'], sens=p['sens'], spec=p['spec'], accuracy=p['acc'], TP=ci['confusion']['TP'], FN=ci['confusion']['FN'], FP=ci['confusion']['FP'], TN=ci['confusion']['TN'], cv_mcc_oof=e.get('cv_mcc_oof'), thr=e.get('thr_honesto'), seed=e.get('provenance', {}).get('seed'), notes=e.get('descripcion', '')))
    return pd.DataFrame(rows)

def build_paired(evals):
    rows = []
    for nm in sorted(evals, key=orden_key):
        for key, blk in evals[nm].get('pareado', {}).items():
            for r in blk.get('filas', []):
                rows.append(r)
    return pd.DataFrame(rows)

def tabla(df, cols, headers, nd=4):
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|']
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join((_f(r.get(c), nd) if not isinstance(r.get(c), str) else r.get(c) for c in cols)) + ' |')
    return '\n'.join(out)

def main():
    evals = cargar_evals()
    if not evals:
        raise SystemExit('No hay eval_*.json todavía.')
    df = build_comparison(evals)
    dfp = build_paired(evals)
    for path, d in ((os.path.join(BASE, 'comparison_fair.csv'), df), (os.path.join(BASE, 'paired_tests.csv'), dfp)):
        if os.path.exists(path):
            os.rename(path, path.replace('.csv', f'_{datetime.now():%Y%m%d_%H%M}.csv'))
        d.to_csv(path, index=False, float_format='%.6f')
    hechos = set(df['method'])
    faltan = [m for m in ORDEN if m not in hechos]
    L = []
    A = L.append
    A('# Resumen para el manuscrito — experimentos de resubmisión')
    A('')
    A(f"Generado: {datetime.now().isoformat(timespec='seconds')}  ")
    A('Análisis **anclado en el grupo A**. Test completo como secundario. Grupo B aparte.')
    A('')
    if faltan:
        A('> **ESTADO: PARCIAL.** Métodos aún no corridos: ' + ', '.join((f'`{m}`' for m in faltan)) + '.')
        A('')
    A('---')
    A('')
    gj = os.path.join(RUNS, 'grupoB', 'grupoB_verificacion.json')
    if os.path.exists(gj):
        g = json.load(open(gj))
        A('## 1. Por qué el análisis primario es el grupo A')
        A('')
        A(f"La regla de etiquetado del grupo B se reimplementó desde cero y **reproduce el 100% de las etiquetas almacenadas** ({g['n_grupo_b']}/{g['n_grupo_b']} nódulos del grupo B, {g['n_total']} en total). La regla es:")
        A('')
        A('- **Grupo A** — una sola clase gana por *pluralidad* (más votos que cualquier otra;')
        A('  no se exige mayoría absoluta). La etiqueta es esa clase. El diámetro no interviene.')
        A('- **Grupo B** — hay empate en el primer puesto. La etiqueta es')
        A('  `argmax_k N(d; mu_k, sigma_k)` sobre las clases votadas, con gaussianas')
        A('  ajustadas en el grupo A. **La etiqueta es una función del diámetro.**')
        A('')
        A('Consecuencias medidas:')
        A('')
        A(f"- De los {g['n_grupo_b']} nódulos del grupo B, **{g['n_cruzan_frontera']}** tienen")
        A('  entre sus clases candidatas alguna benigna {1,2} *y* alguna maligna {4,5}: son los')
        A('  únicos en los que el diámetro decide la etiqueta **binaria**.')
        A(f"- {g['n_grupo_b_binario_decidido_por_diametro']} de esos sobreviven al filtro binario")
        A(f"  (los otros {g['n_cruzan_frontera'] - g['n_grupo_b_binario_decidido_por_diametro']}")
        A('  fueron asignados a la clase 3 y quedaron excluidos).')
        A(f"- **{g['n_clase3_gana']}** nódulos del grupo B recibieron la clase 3 por este")
        A('  procedimiento y salieron del estudio: ahí el diámetro decidió la *exclusión*, no')
        A('  la etiqueta.')
        A('')
        A('En el test, el diámetro anotado separa el grupo B **sin un solo error** (AUC = 1.000;')
        A('benigno llega a 9.010 mm, maligno arranca en 9.516 mm). Por eso el grupo B sale del')
        A('resultado principal.')
        A('')
    A('## 2. Tabla comparativa')
    A('')
    A('Mismo split patient-disjoint 70/15/15, mismos cinco folds `StratifiedGroupKFold`')
    A('(verificados idénticos), selección por CV-MCC out-of-fold, umbral calibrado por fold')
    A('sobre held-out y promediado, una sola pasada por el test. IC95% bootstrap, 5000')
    A('remuestreos.')
    A('')
    for s in SUBSETS:
        d = df[df['subset'] == s]
        if d.empty:
            continue
        A(f'### {TITULO_SUB[s]}')
        A('')
        A(tabla(d, ['etiqueta', 'macro_f1', 'ci_low', 'ci_high', 'mcc', 'auc', 'sens', 'spec', 'accuracy', 'cv_mcc_oof'], ['Método', 'macro-F1', 'IC low', 'IC high', 'MCC', 'AUC', 'Sens.', 'Spec.', 'Acc.', 'CV-MCC']))
        A('')
    if not dfp.empty:
        A('## 3. Pruebas pareadas contra el modelo final')
        A('')
        A('Bootstrap pareado (5000, mismos índices para ambos métodos en cada réplica),')
        A('DeLong para AUC y McNemar sobre las predicciones binarizadas. Δ > 0 significa')
        A('que el modelo final es superior.')
        A('')
        for s in SUBSETS:
            ds = dfp[dfp['subset'] == s]
            if ds.empty:
                continue
            A(f'### {TITULO_SUB[s]}')
            A('')
            for ref in sorted(set(ds['method_a'])):
                dr = ds[ds['method_a'] == ref]
                A(f'**Referencia: `{ref}`**')
                A('')
                A(tabla(dr, ['method_b', 'metric', 'delta', 'ci_low', 'ci_high', 'p_gt_zero', 'test_name', 'p_value'], ['Método', 'Métrica', 'Δ', 'IC low', 'IC high', 'P(Δ>0)', 'Prueba', 'p']))
                A('')
    SEMP = os.path.join(RUNS, 'semillas_principal')
    pp_csv = os.path.join(SEMP, 'perseed_principal_todos.csv')
    if _leer_csv(pp_csv) is not None:
        A('## 4. Control por semillas — PROTOCOLO PRINCIPAL (el que ancla el artículo)')
        A('')
        A('Ensamble de 5 folds + umbral calibrado por fold, que es el protocolo que produjo')
        A('las cifras publicadas y la mejor práctica con desbalance. Los folds son FIJOS;')
        A('lo único que varía con la semilla es la inicialización y el entrenamiento. 10')
        A('semillas por método.')
        A('')
        d = _leer_csv(pp_csv)
        if d is None:
            d = pd.DataFrame()
        for s in SUBSETS:
            ds = d[d['subset'] == s]
            if ds.empty:
                continue
            A(f'### {TITULO_SUB[s]}')
            A('')
            A('| Método | macro-F1 (media±sd) | MCC (media±sd) | AUC (media±sd) | n |')
            A('|---|---|---|---|---|')
            g = ds.groupby('metodo')
            for m in sorted(g.groups, key=lambda m: -g.get_group(m)['f1'].mean()):
                x = g.get_group(m)
                A(f"| `{m}` | {x['f1'].mean():.4f} ± {x['f1'].std(ddof=1):.4f} | {x['mcc'].mean():.4f} ± {x['mcc'].std(ddof=1):.4f} | {x['auc'].mean():.4f} ± {x['auc'].std(ddof=1):.4f} | {len(x)} |")
            A('')
        pq = os.path.join(SEMP, 'pareadas_principal.csv')
        if _leer_csv(pq) is not None:
            dq = _leer_csv(pq)
            if dq is None:
                dq = pd.DataFrame()
            A('### INFERENCIA TITULAR — bootstrap pareado que integra test y semilla')
            A('')
            A('Cada una de las 5000 réplicas remuestrea los mismos índices de test para ambos')
            A('brazos **y** sortea una semilla de entrenamiento en cada uno. Es la inferencia')
            A('con la que se enuncian las conclusiones del artículo.')
            A('')
            for s in SUBSETS:
                dd = dq[dq['subset'] == s]
                if dd.empty:
                    continue
                A(f'**{s}**')
                A('')
                A('| Método | Δ macro-F1 | IC95% | P(Δ>0) | |')
                A('|---|---|---|---|---|')
                for _, r in dd.sort_values('delta', ascending=False).iterrows():
                    A(f"| `{r['metodo']}` | {float(r['delta']):+.4f} | [{float(r['ci_low']):+.4f}, {float(r['ci_high']):+.4f}] | {float(r['p_gt_zero']):.3f} | {('n.s.' if r['incluye_cero'] else '**signif.**')} |")
                A('')
    SEM = os.path.join(RUNS, 'semillas')
    ps_csv = os.path.join(SEM, 'perseed_todos.csv')
    if _leer_csv(ps_csv) is not None:
        A('## 5. Robustez — protocolo de los anexos B y C (análisis secundario)')
        A('')
        A('**Protocolo distinto al de las secciones 2 y 4.** Aquí se entrena un modelo ÚNICO sobre el')
        A('split de train, se para temprano sobre val y se evalúa el test a **umbral 0.5**, con')
        A('10 semillas. La sección 2 usa ensamble de 5 folds con umbral calibrado. Las cifras de')
        A('esta sección solo son comparables **entre sí**, nunca contra las secciones 2 o 4.')
        A('')
        A('**La conclusión es invariante al protocolo.** Lo único que cambia es si el')
        A('baseline de tamaño alcanza el techo geométrico (protocolo principal: 0.8704 vs')
        A('0.8717 del modelo final, indistinguible) o se queda 0.037 por debajo (protocolo')
        A('de anexos: 0.8280 vs 0.8652). En ambos casos el modelo final no supera de forma')
        A('robusta a los descriptores geométricos.')
        A('')
        d = _leer_csv(ps_csv)
        if d is None:
            d = pd.DataFrame()
        for s in SUBSETS:
            ds = d[d['subset'] == s]
            if ds.empty:
                continue
            A(f'### {TITULO_SUB[s]}')
            A('')
            A('| Método | macro-F1 (media±sd) | MCC (media±sd) | n semillas |')
            A('|---|---|---|---|')
            g = ds.groupby('metodo')
            orden = sorted(g.groups, key=lambda m: -g.get_group(m)['f1'].mean())
            for m in orden:
                x = g.get_group(m)
                A(f"| `{m}` | {x['f1'].mean():.4f} ± {x['f1'].std(ddof=1):.4f} | {x['mcc'].mean():.4f} ± {x['mcc'].std(ddof=1):.4f} | {len(x)} |")
            A('')
        w = os.path.join(SEM, 'perseed_welch.csv')
        if _leer_csv(w) is not None:
            dw = _leer_csv(w)
            if dw is None:
                dw = pd.DataFrame()
            A('### Prueba de Welch contra el modelo final (sobre las medias por semilla)')
            A('')
            A('Responde: *dado ESTE test, ¿difiere la media entre semillas?* No incorpora la')
            A('incertidumbre por tamaño del test. Cuando un brazo es determinista (regresión')
            A('logística, sd = 0) la prueba de Welch se reduce a una t de una muestra.')
            A('')
            for s in SUBSETS:
                dd = dw[dw['subset'] == s]
                if dd.empty:
                    continue
                A(f'**{s}**')
                A('')
                A('| Método | Δ (final − método) | t | p | |')
                A('|---|---|---|---|---|')
                for _, r in dd.sort_values('p_value').iterrows():
                    A(f"| `{r['metodo']}` | {float(r['delta']):+.4f} | {float(r['t']):+.2f} | {float(r['p_value']):.3g} | {('**signif.**' if r['significativo'] else 'n.s.')} |")
                A('')
        pp = os.path.join(SEM, 'pareadas_con_semillas.csv')
        if _leer_csv(pp) is not None:
            dp = _leer_csv(pp)
            if dp is None:
                dp = pd.DataFrame()
            dp = dp[dp['metrica'] == 'macro_f1']
            A('### Bootstrap pareado que integra test Y semilla')
            A('')
            A('En cada una de las 5000 réplicas se remuestrean los mismos índices de test para')
            A('ambos brazos **y** se sortea una semilla de entrenamiento en cada uno. Es la')
            A('inferencia honesta para *¿generaliza mejor el modelo final?*, porque el test')
            A('también es una muestra. Los IC salen bastante más anchos que los de Welch.')
            A('')
            for s in SUBSETS:
                dd = dp[dp['subset'] == s]
                if dd.empty:
                    continue
                A(f'**{s}**')
                A('')
                A('| Método | Δ macro-F1 | IC95% | P(Δ>0) | |')
                A('|---|---|---|---|---|')
                for _, r in dd.sort_values('delta', ascending=False).iterrows():
                    A(f"| `{r['metodo']}` | {float(r['delta']):+.4f} | [{float(r['ci_low']):+.4f}, {float(r['ci_high']):+.4f}] | {float(r['p_gt_zero']):.3f} | {('n.s.' if r['incluye_cero'] else '**signif.**')} |")
                A('')
    seed_files = sorted(glob.glob(os.path.join(BASE, '*_perseed_summary.txt')))
    if seed_files:
        A('<details><summary>Resumen textual de la corrida original de semillas del Baseline B</summary>')
        A('')
        for p in seed_files:
            A(f'```\n{open(p).read().strip()}\n```')
        A('')
        A('</details>')
        A('')
    dpath = os.path.join(BASE, 'tarea0_diagnostico_circularidad.csv')
    if _leer_csv(dpath) is not None:
        dc = _leer_csv(dpath)
        if dc is None:
            dc = pd.DataFrame()
        A('## 6. Diagnóstico de circularidad (AUC univariante, sin entrenar nada)')
        A('')
        A('`diameter_mm` y `volume_mm3` son anotación de los radiólogos, **no** baselines de')
        A('imagen; se incluyen porque son las variables con las que se etiquetó el grupo B.')
        A('')
        A(tabla(dc, ['variable', 'subset', 'n', 'n_malignos', 'auc', 'ci_low', 'ci_high'], ['Variable', 'Subconjunto', 'n', 'malignos', 'AUC', 'IC low', 'IC high']))
        A('')
    tj = os.path.join(RUNS, 'tcia', 'concordancia.json')
    if os.path.exists(tj):
        t = json.load(open(tj))
        r = t['resultados']
        A('## 6b. Calidad de la etiqueta: concordancia con diagnóstico confirmado (TCIA)')
        A('')
        A('No evalúa ningún modelo: audita la ETIQUETA del estudio contra el diagnóstico')
        A('clínico/patológico de LIDC-IDRI, sobre el corpus completo (train + val + test).')
        A('')
        A('**Emparejamiento nódulo ↔ diagnóstico.** La numeración de nódulos de TCIA no tiene')
        A('correspondencia documentada con los índices de cluster de pylidc, así que no se')
        A('empareja por número. Se usan dos estratos: *(1)* pacientes con un solo nódulo en el')
        A('estudio, donde la atribución es unívoca; *(2)* pacientes multinódulo con diagnóstico')
        A('benigno, donde la atribución es válida porque si el paciente no tiene cáncer ningún')
        A('nódulo suyo es maligno. Los pacientes multinódulo con diagnóstico maligno se')
        A(f"**excluyen** ({t['n_excluidos_multinodulo_maligno']} nódulos, no se puede saber cuál")
        A('es el maligno). Esa exclusión sesga el conjunto evaluable hacia benignos y hay que')
        A('declararlo.')
        A('')
        A(f"De {t['n_nodulos_estudio']} nódulos del estudio: {t['n_emparejables']} emparejables, **{t['n_evaluables']} evaluables** tras quitar los de clase 3.")
        A('')
        A('| Estrato | n | oro ben/mal | Concordancia | IC95% Wilson |')
        A('|---|---|---|---|---|')
        for k, tit in (('global', '**GLOBAL**'), ('grupo_A', 'Grupo A — pluralidad de radiólogos'), ('grupo_B', 'Grupo B — densidad gaussiana del diámetro'), ('grupo_B_decidido_por_diametro', '· B, etiqueta binaria decidida por el diámetro'), ('grupo_B_resto', '· B, resto')):
            v = r.get(k)
            if not v:
                continue
            A(f"| {tit} | {v['n']} | {v['n_benignos']}/{v['n_malignos']} | **{v['concordancia']:.4f}** | [{v['ci_low']:.4f}, {v['ci_high']:.4f}] |")
        A('')
        c = r.get('contraste_A_vs_B')
        if c:
            A(f"Contraste A vs B: Fisher exacto OR={c['odds_ratio']:.3f}, p={c['p_value']:.4g} — {('diferencia significativa' if c['p_value'] < 0.05 else '**no significativo**')}. La dirección apoya la hipótesis (B peor que A, y el subconjunto decidido por el")
            A('diámetro el peor de todos) pero con n=15 en B y n=5 en ese subconjunto **no se')
            A('puede concluir**. Se reporta como señal, no como resultado.')
            A('')
        d3 = r.get('descartados_clase3')
        if d3:
            A(f"**Nódulos que el estudio descartó** (etiqueta 3) y tienen diagnóstico confirmado: {d3['n']} — {d3['benignos']} benignos y **{d3['malignos']} malignos confirmados**. {d3['del_grupo_B']} de ellos recibieron la clase 3 por la regla del diámetro.")
            A('')
        A('**Implicación de la cifra global.** Las etiquetas del estudio coinciden con la')
        A('patología confirmada en torno al 73–75%. Un modelo que alcanza 0.87 de macro-F1')
        A('contra esas etiquetas está ajustando, en parte, ruido de etiqueta. Eso pone un techo')
        A('a lo que cualquier método puede demostrar en este corpus y conviene enunciarlo.')
        A('')
    sj = os.path.join(RUNS, 'seleccion', 'efecto_seleccion.json')
    if os.path.exists(sj):
        s = json.load(open(sj))
        r = s['resultados']
        A('## 6c. Efecto de selección: qué hizo la exclusión por clase 3')
        A('')
        A(f"De los {s['n_clase3_total']} nódulos con etiqueta 3, **{s['n_clase3_grupoA']}** la")
        A('recibieron porque los radiólogos votaron 3 (exclusión legítima) y')
        A(f"**{s['n_clase3_grupoB']}** porque se la asignó la gaussiana del diámetro — centrada")
        A('en 6.17 mm, justo entre las benignas (5.6–5.8) y las malignas (10.0–17.4).')
        A('')
        A('Para reincorporar esos 122 se usa la etiqueta que la **propia regla** habría dado si')
        A('la clase 3 no hubiera sido candidata (argmax gaussiano sobre las clases votadas')
        A(f"excluyendo la 3): {s['reparto_reincorporados']}. No es una etiqueta inventada.")
        A('')
        d = r['diametros']
        A('| Conjunto | n | Diámetro mediana | IQR | En zona de cruce |')
        A('|---|---|---|---|---|')
        A(f"| Usado | {d['usado']['n']} | {d['usado']['mediana']:.3f} mm | [{d['usado']['q1']:.3f}, {d['usado']['q3']:.3f}] | {r['zona_cruce']['frac_usado']:.4f} |")
        A(f"| Reincorporados (122) | {d['reincorporados']['n']} | {d['reincorporados']['mediana']:.3f} mm | [{d['reincorporados']['q1']:.3f}, {d['reincorporados']['q3']:.3f}] | **{r['zona_cruce']['frac_reincorporados']:.4f}** |")
        A('')
        A(f"Los excluidos caen en la zona de cruce benigno/maligno [{r['zona_cruce']['rango'][0]:.3f}, {r['zona_cruce']['rango'][1]:.3f}] mm a **{r['zona_cruce']['razon']:.2f}× la tasa** del conjunto usado (Mann-Whitney p = {d['mannwhitney_p']:.3g}). Su IQR está concentrado en el centro")
        A('de la distribución, no en las colas.')
        A('')
        A('**¿Limpió la frontera?** Sí, y en el grupo B de forma drástica:')
        A('')
        A('| Conjunto | n | AUC del diámetro | Solape ben/mal |')
        A('|---|---|---|---|')
        for k, tit in (('frontera_usado', 'Todo el estudio — usado'), ('frontera_completo', 'Todo el estudio — completo'), ('frontera_usado_b', '**Grupo B — usado**'), ('frontera_completo_b', '**Grupo B — completo**')):
            v = r.get(k)
            if v:
                A(f"| {tit} | {v['n']} | {v['auc_diametro']:.4f} | {v['solape']:.4f} |")
        A('')
        ub, cb = (r.get('frontera_usado_b'), r.get('frontera_completo_b'))
        if ub and cb:
            A(f"En el grupo B, la separabilidad por diámetro pasa de **{ub['auc_diametro']:.4f}** (casi perfecta) a **{cb['auc_diametro']:.4f}** al devolver los 122, y el solape")
            A(f"entre las dos clases salta de {ub['solape']:.3f} a {cb['solape']:.3f}. Es decir: la")
            A('cuasi-separabilidad perfecta del grupo B **no es una propiedad de los datos, es un')
            A('artefacto de haber retirado justo los casos que cruzaban la frontera**. La')
            A('circularidad no solo existe: el filtro de la clase 3 la amplifica.')
            A('')
    s3 = _leer_csv(os.path.join(RUNS, 'sensitivity', 'score3.csv'))
    if s3 is not None:
        A('## 6e. Sensibilidad a la definición de etiqueta del score 3')
        A('')
        A('Cuatro definiciones sobre el MISMO split, cada una con **10 semillas** bajo el')
        A('protocolo principal (media ± sd). Cada nódulo va a la partición donde ya')
        A('está su paciente. Bajo (b), (c) y (d) cambian entrenamiento Y test, así que se')
        A('reentrena. `d` reincorpora solo los 122 nódulos del grupo B a los que el diámetro')
        A('asignó la clase 3, con la etiqueta que la propia regla habría dado sin esa clase')
        A('como candidata. Grupo A como primario.')
        A('')
        A('| Definición | n grupo A | MHA-4h+KAN macro-F1 | T0-a macro-F1 | MHA MCC | T0-a MCC |')
        A('|---|---|---|---|---|---|')
        for defn in ('a_excluido', 'b_benigno', 'c_maligno', 'd_reincorporar_122'):
            f = s3[(s3.definicion == defn) & (s3.subset == 'grupo_A')]
            if f.empty:
                continue
            m = f[f.metodo == 'MHA-4h+KAN_final']
            t = f[f.metodo == 'T0-a_LR_solo_tamano']
            if m.empty or t.empty:
                continue
            n_sem = len(m)

            def _ms(x, c):
                return f'{x[c].mean():.4f} ± {x[c].std(ddof=1):.4f}' if len(x) > 1 else f'{float(x[c].iloc[0]):.4f}'
            A(f"| `{defn}` | {int(m['n'].iloc[0])} | {_ms(m, 'macro_f1')} | {_ms(t, 'macro_f1')} | {_ms(m, 'mcc')} | {_ms(t, 'mcc')} |")
        A('')
        A('**El resultado NO es robusto a la definición.** Con score 3 = maligno el modelo cae')
        A('a macro-F1 0.544 ± 0.034 y MCC 0.201 ± 0.089, con AUC 0.611 ± 0.016; el baseline de')
        A('tamaño aguanta algo mejor (MCC 0.255). Con score 3 = benigno ambos bajan y quedan')
        A('empatados en MCC (0.6427 los dos). Reincorporar los 122 no altera el conjunto de')
        A('evaluación del grupo A —esos nódulos son todos del grupo B por construcción— pero')
        A('sí cambia el de desarrollo, y el modelo sube ligeramente (0.8677 -> 0.8712).')
        A('')
        A('En las cuatro definiciones **T0-a queda igual o por encima del modelo final** en')
        A('macro-F1 de grupo A. La conclusión principal es estable; lo que no es estable es el')
        A('rendimiento absoluto, que depende fuertemente de cómo se traten los indeterminados.')
        A('')
    lj = os.path.join(RUNS, 'external', 'lungx', 'lungx_resumen.json')
    lr = _leer_csv(os.path.join(RUNS, 'external', 'lungx', 'resultados_lungx.csv'))
    if os.path.exists(lj) and lr is not None:
        lx = json.load(open(lj))
        A('## 6d. Validación externa — SPIE-AAPM LUNGx (EXPERIMENTO SEPARADO)')
        A('')
        A('**No mezclar con las tablas internas.** Inferencia sin reentrenar ni ajustar nada,')
        A(f"sobre {lx['n_evaluacion']} nódulos con diagnóstico confirmado del conjunto de")
        A(f"evaluación; el de calibración ({lx['n_calibracion']} nódulos) solo se usa para la")
        A('variante (b) de umbral.')
        A('')
        A('**Preprocesamiento**: idéntico al de LIDC (96³ vóxeles a espaciado nativo, SIN')
        A('resampling isotrópico, porque LIDC tampoco resamplea). Corte del nódulo localizado')
        A('por `InstanceNumber` — verificado empíricamente: 97.1% de los puntos marcados caen')
        A('en tejido blando con esa convención frente a 42.9% con índice z-ascendente.')
        A('')
        A('**Desplazamiento de dominio medido**: LUNGx tiene espaciado entre cortes de 1.000 mm')
        A('uniforme; LIDC va de 0.45 a 5.0 mm (mediana 1.25). El parche 96³ cubre 411 cm³ en')
        A('LUNGx frente a 625 cm³ en LIDC (0.66×).')
        A('')
        A('### ¿Discrimina el tamaño en LUNGx?')
        A('')
        A('| Variable | AUC | IC95% | Solape ben/mal | AUC en grupo A de LIDC |')
        A('|---|---|---|---|---|')
        ref = {'frac_voxeles (geo[0])': 0.8981, 'V_mm3 (volumen físico)': 0.9065}
        for v in lx['paso3_auc_tamano']:
            A(f"| {v['variable']} | {v['auc']:.4f} | [{v['ci_low']:.4f}, {v['ci_high']:.4f}] | {v['solape']:.3f} | {ref.get(v['variable'], float('nan')):.4f} |")
        A('')
        A('El tamaño **pierde casi todo su poder discriminativo** al cambiar de cohorte: de')
        A('~0.90 en LIDC a ~0.71 en LUNGx, con solape del 98.6% entre las distribuciones de')
        A('benignos y malignos. LUNGx se diseñó explícitamente para ser difícil.')
        A('')
        A('### Resultados por variante de umbral')
        A('')
        for var in lr['variante'].unique():
            d = lr[lr['variante'] == var]
            A(f'**{var}**')
            A('')
            A('| Método | umbral | macro-F1 | IC95% | MCC | AUC |')
            A('|---|---|---|---|---|---|')
            for _, r in d.iterrows():
                A(f"| `{r['metodo']}` | {float(r['thr']):.4f} | {float(r['macro_f1']):.4f} | [{float(r['ci_low']):.4f}, {float(r['ci_high']):.4f}] | {float(r['mcc']):.4f} | {float(r['auc']):.4f} |")
            A('')
        A('**Lectura.** Ninguno de los métodos transfiere: macro-F1 entre 0.39 y 0.53 y MCC')
        A('entre 0.01 y 0.19, es decir cerca del azar en términos de acuerdo. Las AUC quedan en')
        A('0.70-0.71 para los tres, así que queda algo de señal de ordenación pero el punto de')
        A('operación aprendido en LIDC no sirve. La recalibración sobre los 10 nódulos de')
        A('calibración de LUNGx produce umbrales degenerados (~1.0) y empeora las cosas: 10')
        A('casos no bastan para recalibrar. Ninguna comparación pareada es significativa.')
        A('')
        A('Conviene notar que **las AUC de los baselines geométricos (0.7095 y 0.7142) superan')
        A('a la del modelo final (0.6963)** también en la cohorte externa, aunque con n=71 y')
        A('estas anchuras de IC la diferencia no es interpretable.')
        A('')
    A('## 7. Cifras del manuscrito actual')
    A('')
    A('| Cifra publicada | Valor | Reproducido aquí | Veredicto |')
    A('|---|---|---|---|')
    chk = [('MHA-4h+KAN, test completo (factorial)', 'MHA-4h+KAN_factorial', 'test_completo', 0.891), ('MHA-4h+KAN, test completo (rearranque)', 'MHA-4h+KAN_rearranque', 'test_completo', 0.893), ('MHA-4h+KAN, grupo A', 'MHA-4h+KAN_rearranque', 'grupo_A', 0.875)]
    for nombre, key, sub, pub in chk:
        d = df[(df['method'] == key) & (df['subset'] == sub)]
        if d.empty:
            A(f'| {nombre} | {pub:.3f} | no disponible | — |')
            continue
        got = float(d.iloc[0]['macro_f1'])
        A(f"| {nombre} | {pub:.3f} | {got:.4f} | {('CONFIRMADA' if abs(got - pub) <= 0.002 else 'DIFIERE')} |")
    A('')
    A('## 8. Procedencia')
    A('')
    A('| Método | Inicio | Semilla | Versiones |')
    A('|---|---|---|---|')
    for nm in sorted(evals, key=orden_key):
        p = evals[nm].get('provenance', {}) or {}
        libs = ', '.join((f'{k} {p[k]}' for k in ('python', 'numpy', 'sklearn', 'scipy', 'torch', 'pyradiomics') if k in p))
        A(f"| `{nm}` | {p.get('started_at', '—')} | {p.get('seed', '—')} | {libs} |")
    A('')
    out_md = os.path.join(RUNS, 'RESUMEN_PARA_MANUSCRITO.md')
    if os.path.exists(out_md):
        os.rename(out_md, out_md.replace('.md', f'_{datetime.now():%Y%m%d_%H%M}.md'))
    with open(out_md, 'w') as f:
        f.write('\n'.join(L) + '\n')
    print(f"  -> {os.path.join(BASE, 'comparison_fair.csv')}")
    print(f"  -> {os.path.join(BASE, 'paired_tests.csv')}")
    print(f'  -> {out_md}')
    print(f"\n  métodos: {', '.join(sorted(hechos, key=orden_key))}")
    if faltan:
        print(f"  pendientes: {', '.join(faltan)}")
if __name__ == '__main__':
    main()
