#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio; LG=S20_R5/logs/lanza.log; S=S20_R5; RE=$S/reenvio
log () { echo "$(date -Iseconds) cierre B: $1" | tee -a $LG; }
falla () { log "DETENIDO: $1"; exit 1; }
if [ -d $RE/fusion_definitiva ] && grep -q '"perikan_dir": "ft/C2_rc_dosisbaja"' $RE/fusion_definitiva/eleccion.json 2>/dev/null; then
  [ -e $RE/fusion_definitiva/final/TEST_EVALUADO ] && falla "la opción A tiene TEST_EVALUADO (no debería)"
  mv $RE/fusion_definitiva $RE/fusion_definitiva_A_dosisbaja && log "salidas de desarrollo de la opción A movidas a reenvio/fusion_definitiva_A_dosisbaja"
  [ -f $S/FUSION_DEFINITIVA_DEV_LISTA ] && mv $S/FUSION_DEFINITIVA_DEV_LISTA $S/FUSION_DEFINITIVA_A_DEV_LISTA
fi
if ! grep -q '"opcion": "B"' $RE/fusion_definitiva/eleccion.json 2>/dev/null; then
  log "fusion_definitiva_r5.py (opción B, solo desarrollo)"
  nice -n 5 $PY -u $RE/fusion_definitiva_r5.py > $L/fusion_definitiva_B.log 2>&1
  grep -q FUSION_DEFINITIVA_LISTA $L/fusion_definitiva_B.log || falla "fusion_definitiva_r5.py"
fi
$PY -c "
import json; e = json.load(open('$RE/fusion_definitiva/eleccion.json'))
assert e['opcion'] == 'B' and e['perikan_dir'] == 'ft/C2_rc', e
assert abs(e['mcc_oof'] - 0.788) < 0.002 and abs(e['auc_oof'] - 0.949) < 0.002, (e['mcc_oof'], e['auc_oof'])
print('control B: MCC OOF %.3f AUC OOF %.3f 144p %.3f' % (e['mcc_oof'], e['auc_oof'], e['auc144_oof']))" >> $L/cierre_B.log 2>&1 || falla "control del MCC OOF de la opción B"
for sc in "tabla_definitiva_r5.py --seco" "luna25_definitivo_r5.py --seco" "ablaciones_definitivas_r5.py --seco" "novedad_definitiva_r5.py --prueba"; do
  echo "== $sc" >> $L/cierre_B_seco.log; nice -n 5 $PY -u $RE/$sc >> $L/cierre_B_seco.log 2>&1
  tail -3 $L/cierre_B_seco.log | grep -q "SECO_OK\|PRUEBA_OK" || falla "prueba en seco $sc"
done
touch $S/FUSION_DEFINITIVA_DEV_LISTA; log "FUSION_DEFINITIVA_DEV_LISTA (opción B; pruebas en seco OK)"
log "EVALUACIÓN ÚNICA: tabla_definitiva_r5.py (test de LIDC-IDRI)"
nice -n 5 $PY -u $RE/tabla_definitiva_r5.py > $L/eval_tabla_definitiva.log 2>&1; grep -q TABLA_DEFINITIVA_LISTA $L/eval_tabla_definitiva.log || falla "tabla_definitiva_r5.py"
log "EVALUACIÓN ÚNICA: luna25_definitivo_r5.py (LUNA25 + conforme)"
nice -n 5 $PY -u $RE/luna25_definitivo_r5.py > $L/eval_luna25_definitivo.log 2>&1; grep -q LUNA25_DEFINITIVO_LISTO $L/eval_luna25_definitivo.log || falla "luna25_definitivo_r5.py"
log "ablaciones_definitivas_r5.py"
nice -n 5 $PY -u $RE/ablaciones_definitivas_r5.py > $L/eval_ablaciones_definitivas.log 2>&1; grep -q ABLACIONES_DEFINITIVAS_LISTAS $L/eval_ablaciones_definitivas.log || falla "ablaciones_definitivas_r5.py"
log "novedad_definitiva_r5.py (A/B/C)"
nice -n 5 $PY -u $RE/novedad_definitiva_r5.py > $L/eval_novedad_definitiva.log 2>&1; grep -q NOVEDAD_LISTA $L/eval_novedad_definitiva.log || falla "novedad_definitiva_r5.py"
touch $S/CIERRE_B_LISTO; log "CIERRE_B_LISTO (evaluación única terminada)"
