#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio; LG=S20_R5/logs/lanza.log
espera_ram () { ok=0; until [ $ok -ge 5 ]; do av=$(free -g | awk '/^Mem:/{print $7}'); if [ "$av" -ge 14 ]; then ok=$((ok + 1)); else ok=0; fi; sleep 60; done; }
until [ -f S20_R5/RC_S0_LISTO ]; do sleep 60; done
CUDA_VISIBLE_DEVICES= $PY -u S20_R5/reenvio/decide_rejilla_r5.py > $L/decide_rejilla.log 2>&1
ADOPT=$($PY -c "import json; print(int(json.load(open('S20_R5/reenvio/rejilla_decision.json'))['adoptar']))")
echo "reenvío: decisión de la rejilla adoptar=$ADOPT $(date -Iseconds)" >> $LG
if [ "$ADOPT" = "1" ]; then
    mkdir -p S20_R5/ft/C2_rc/s0_solo
    mv S20_R5/ft/C2_rc/fin_s0_f*.npz S20_R5/ft/C2_rc/estado_s0_f*.pt S20_R5/ft/C2_rc/s0_solo/
    espera_ram
    echo "reenvío: C2_rc es semillas 1-4 (GPU1) inicio $(date -Iseconds)" >> $LG
    $PY -u code/ft_rc_r5.py --cand C2 --fase es --seeds 1,2,3,4 --device 1 > $L/c2_rc_es_s1234.log 2>&1
    touch S20_R5/RC_ES5_LISTO
    espera_ram
    echo "reenvío: C2_rc final semillas 0,1,2 (GPU1) inicio $(date -Iseconds)" >> $LG
    $PY -u code/ft_rc_r5.py --cand C2 --fase final --seeds 0,1,2 --seeds-ek 0,1,2,3,4 --device 1 > $L/c2_rc_final_s012.log 2>&1
    until [ -f S20_R5/RC_FIN34_LISTO ]; do sleep 60; done
    echo "reenvío: C2_rc 5 semillas fin $(date -Iseconds)" >> $LG
    touch S20_R5/RC_5S_LISTO
else
    touch S20_R5/RC_NO_ADOPTADA
    pkill -f lanza_gpu0_v3.sh; pkill -f "ft_abl_r5.py --cand C2 --ablacion"
    echo "reenvío: rejilla NO adoptada; ablaciones relanzadas con --R 0 $(date -Iseconds)" >> $LG
    ab0 () { espera_ram; $PY -u code/ft_abl_r5.py --cand C2 --ablacion $1 --R 0 --fase es --seeds 0 --device $2 > $L/abl0_${1}_es.log 2>&1
             $PY -u code/ft_abl_r5.py --cand C2 --ablacion $1 --R 0 --fase final --seeds 0 --device $2 > $L/abl0_${1}_final.log 2>&1; }
    ( ab0 sin_aumento 0; ab0 sin_intensidad 0 ) &
    ab0 sin_geo 1
    wait
    touch S20_R5/ABL_GPU_LISTAS
fi
