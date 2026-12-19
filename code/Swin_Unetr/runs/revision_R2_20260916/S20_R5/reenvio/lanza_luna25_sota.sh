#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio; LG=S20_R5/logs/lanza.log; R=S20_R5/reenvio
espera_ram () { ok=0; until [ $ok -ge 5 ]; do av=$(free -g | awk '/^Mem:/{print $7}'); if [ "$av" -ge 14 ]; then ok=$((ok + 1)); else ok=0; fi; sleep 60; done; }
espera_ram
echo "reenvío: NoduleX + CLIP en LUNA25 inicio $(date -Iseconds) · $(sha256sum $R/nodulex_luna25_r5.py ../sota_clip/clip_luna25_r5.py | awk '{printf "%s ", substr($1,1,16)}')" >> $LG
$PY -u $R/nodulex_luna25_r5.py cuda:0 > $L/nodulex_luna25.log 2>&1 &
$PY -u $R/prep_clip_luna25_r5.py > $L/prep_clip_luna25.log 2>&1
espera_ram
(cd ../sota_clip && CUDA_VISIBLE_DEVICES=0 $PY -u clip_luna25_r5.py --workers 8 > ../revision_R2_20260916/$L/clip_luna25.log 2>&1)
wait
CUDA_VISIBLE_DEVICES= $PY -u $R/junta_clip_luna25_r5.py > $L/junta_clip_luna25.log 2>&1
CUDA_VISIBLE_DEVICES= $PY -u $R/luna25_competidores_r5.py > $L/luna25_competidores.log 2>&1
echo "reenvío: NoduleX + CLIP en LUNA25 fin $(date -Iseconds)" >> $LG
touch S20_R5/LUNA25_SOTA_LISTO
