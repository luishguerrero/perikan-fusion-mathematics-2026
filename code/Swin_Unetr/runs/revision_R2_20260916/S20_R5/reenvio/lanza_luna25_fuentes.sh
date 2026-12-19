#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
PY=${PYTHON:-python}
L=S20_R5/logs_reenvio; S=S20_R5/reenvio/luna25_fuentes_r5.py
H=$(sha256sum $S S20_R5/reenvio/lanza_luna25_fuentes.sh | awk '{printf "%s %s · ", substr($1,1,16), $2}')
echo "reenvío: fuentes de la fusión en LUNA25 (CPU) inicio $(date -Iseconds) · $H" >> S20_R5/logs/lanza.log
export CUDA_VISIBLE_DEVICES=
nice -n 10 $PY -u $S --etapa ctfm --hilos 12 > $L/luna25_ctfm.log 2>&1 &
nice -n 10 $PY -u $S --etapa radiomica --workers 16 > $L/luna25_radiomica.log 2>&1 &
wait
nice -n 10 $PY -u $S --etapa predice --rf-jobs 16 > $L/luna25_predice.log 2>&1
echo "reenvío: fuentes de la fusión en LUNA25 fin $(date -Iseconds)" >> S20_R5/logs/lanza.log
