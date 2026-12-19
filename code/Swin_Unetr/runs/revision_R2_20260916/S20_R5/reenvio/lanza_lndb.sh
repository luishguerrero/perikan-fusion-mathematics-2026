#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio; LG=S20_R5/logs/lanza.log; R=S20_R5/reenvio
LN=../../datos_externos/LNDb; BT=bsdtar
log () { echo "$(date -Iseconds) LNDb: $1" >> $LG; }
falla () { log "DETENIDO: $1"; exit 1; }
[ -f S20_R5/LNDB_EVALUACION_TERMINADA ] && exit 0
extrae () {   # $1 = dataN.rar ya verificado
  [ -f $LN/imagenes/EXTRAIDO_$1 ] && return 0
  mkdir -p $LN/imagenes; $BT -xf $LN/$1 -C $LN/imagenes || falla "extracción de $1"; touch $LN/imagenes/EXTRAIDO_$1
}
md5_ok () { [ -f "$LN/$1" ] && [ "$(md5sum "$LN/$1" | cut -d" " -f1)" = "$(awk -F'	' -v k="$1" '$1==k{print $3}' $LN/archivos.tsv)" ]; }
if [ ! -f S20_R5/lndb/prueba/PREP_LNDB_LISTO ]; then
  until md5_ok data5.rar; do sleep 120; done
  extrae data5.rar; log "prueba temprana: prep_lndb_r5.py --prueba 4"
  $PY -u $R/prep_lndb_r5.py --device 0 --prueba 4 > $L/prep_lndb_prueba.log 2>&1
  [ -f S20_R5/lndb/prueba/PREP_LNDB_LISTO ] || falla "prueba temprana de la preparación (ver $L/prep_lndb_prueba.log)"
  log "prueba temprana OK: $(cat S20_R5/lndb/prueba/PREP_LNDB_LISTO)"
fi
until grep -q "DESCARGA_LNDB_TERMINADA" $LN/descarga.log 2>/dev/null; do sleep 120; done
for f in $(cut -f1 $LN/archivos.tsv); do md5_ok $f || falla "md5 de $f"; done
if [ ! -f $LN/imagenes/EXTRAIDO ]; then
  log "extracción de data0-5.rar"
  for f in data0.rar data1.rar data2.rar data3.rar data4.rar data5.rar; do extrae $f; done
  n=$(ls $LN/imagenes/*.mhd | wc -l); echo "$n TC" > $LN/imagenes/EXTRAIDO; log "extraídas $n TC"
fi
[ -f S20_R5/lndb/prep/PREP_LNDB_LISTO ] || { log "prep_lndb_r5.py"; $PY -u $R/prep_lndb_r5.py --device 0 > $L/prep_lndb.log 2>&1; }
[ -f S20_R5/lndb/prep/PREP_LNDB_LISTO ] || falla "prep_lndb_r5.py (ver $L/prep_lndb.log)"
log "preparación lista: $(cat S20_R5/lndb/prep/PREP_LNDB_LISTO)"
( grep -q LNDB_PERIKAN5_RC_LISTO $L/lndb_perikan5_rc.log 2>/dev/null || $PY -u $R/lndb_perikan5_r5.py --dir ft/C2_rc --tag rc --device 0 > $L/lndb_perikan5_rc.log 2>&1
  grep -q MTNET_LNDB_LISTO $L/mtnet_lndb.log 2>/dev/null || $PY -u $R/mtnet_lndb_r5.py --device 0 > $L/mtnet_lndb.log 2>&1
  grep -q NODULEX_LNDB_LISTO $L/nodulex_lndb.log 2>/dev/null || $PY -u $R/nodulex_lndb_r5.py cuda:0 > $L/nodulex_lndb.log 2>&1 ) &
( export CUDA_VISIBLE_DEVICES=
  grep -q CTFM_LNDB_LISTO $L/lndb_ctfm.log 2>/dev/null || nice -n 10 $PY -u $R/lndb_fuentes_r5.py --etapa ctfm --hilos 12 > $L/lndb_ctfm.log 2>&1 &
  grep -q RADIOMICA_LNDB_LISTA $L/lndb_radiomica.log 2>/dev/null || nice -n 10 $PY -u $R/lndb_fuentes_r5.py --etapa radiomica --workers 16 > $L/lndb_radiomica.log 2>&1 &
  wait
  grep -q FUENTES_LNDB_LISTAS $L/lndb_predice.log 2>/dev/null || nice -n 10 $PY -u $R/lndb_fuentes_r5.py --etapa predice --rf-jobs 16 > $L/lndb_predice.log 2>&1 ) &
( until grep -q CTFM_LNDB_LISTO $L/lndb_ctfm.log 2>/dev/null; do sleep 60; done
  grep -q CTFM_AUG_LNDB_LISTO $L/ctfm_aug_lndb.log 2>/dev/null || $PY -u $R/ctfm_aug_ext_r5.py --conjunto lndb --device cuda:1 > $L/ctfm_aug_lndb.log 2>&1
  grep -q PREP_CLIP_LNDB_LISTO $L/prep_clip_lndb.log 2>/dev/null || CUDA_VISIBLE_DEVICES= $PY -u $R/prep_clip_lndb_r5.py > $L/prep_clip_lndb.log 2>&1
  grep -q CLIP_LNDB_LISTO $L/clip_lndb.log 2>/dev/null || (cd ../sota_clip && CUDA_VISIBLE_DEVICES=1 $PY -u ../revision_R2_20260916/$R/clip_lndb_r5.py --workers 8 > ../revision_R2_20260916/$L/clip_lndb.log 2>&1)
  CUDA_VISIBLE_DEVICES= $PY -u $R/junta_clip_lndb_r5.py > $L/junta_clip_lndb.log 2>&1 ) &
wait
for m in "LNDB_PERIKAN5_RC_LISTO $L/lndb_perikan5_rc.log" "FUENTES_LNDB_LISTAS $L/lndb_predice.log" "CTFM_AUG_LNDB_LISTO $L/ctfm_aug_lndb.log"; do
  set -- $m; grep -q $1 $2 || falla "$1 (ver $2)"
done
for m in "MTNET_LNDB_LISTO $L/mtnet_lndb.log" "NODULEX_LNDB_LISTO $L/nodulex_lndb.log" "JUNTA_CLIP_LISTA $L/junta_clip_lndb.log"; do
  set -- $m; grep -q $1 $2 || log "AVISO: competidor sin terminar ($1, ver $2): se informará como no evaluado"
done
CUDA_VISIBLE_DEVICES= nice -n 5 $PY -u $R/fusion_lndb_r5.py > $L/fusion_lndb.log 2>&1; grep -q FUSION_LNDB_LISTA $L/fusion_lndb.log || falla "fusion_lndb_r5.py"
CUDA_VISIBLE_DEVICES= $PY -u $R/lndb_definitivo_r5.py --seco > $L/lndb_seco.log 2>&1; tail -2 $L/lndb_seco.log | grep -q SECO_OK || falla "prueba en seco del evaluador"
touch S20_R5/LNDB_LISTO_PARA_EVALUAR; log "LNDB_LISTO_PARA_EVALUAR (todas las predicciones calculadas, etiquetas SIN leer)"
if [ ! -f S20_R5/reenvio/fusion_definitiva/final_lndb/LNDB_EVALUADO ]; then
  log "EVALUACIÓN ÚNICA en LNDb: lndb_definitivo_r5.py"
  CUDA_VISIBLE_DEVICES= nice -n 5 $PY -u $R/lndb_definitivo_r5.py > $L/eval_lndb.log 2>&1
fi
grep -q LNDB_DEFINITIVO_LISTO $L/eval_lndb.log || falla "lndb_definitivo_r5.py (ver $L/eval_lndb.log)"
touch S20_R5/LNDB_EVALUACION_TERMINADA; log "LNDB_EVALUACION_TERMINADA (resultados en S20_R5/reenvio/fusion_definitiva/final_lndb/)"
