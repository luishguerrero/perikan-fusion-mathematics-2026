#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio; LG=S20_R5/logs/lanza.log
until [ -f S20_R5/RC_S0_LISTO ]; do sleep 60; done
CUDA_VISIBLE_DEVICES= $PY -u S20_R5/reenvio/decide_rejilla_r5.py > $L/decide_rejilla.log 2>&1
ADOPT=$($PY -c "import json; print(int(json.load(open('S20_R5/reenvio/rejilla_decision.json'))['adoptar']))")
echo "reenvío: decisión de la rejilla adoptar=$ADOPT $(date -Iseconds)" >> $LG
ablaciones () {   # $1 = dispositivo, $2 = R
    for ab in sin_aumento sin_intensidad sin_geo; do
        echo "reenvío: ablación $ab R=$2 GPU$1 inicio $(date -Iseconds) · $(sha256sum code/ft_abl_r5.py | cut -c1-16)" >> $LG
        $PY -u code/ft_abl_r5.py --cand C2 --ablacion $ab --R $2 --fase es --seeds 0 --device $1 > $L/abl_${ab}_es.log 2>&1
        $PY -u code/ft_abl_r5.py --cand C2 --ablacion $ab --R $2 --fase final --seeds 0 --device $1 > $L/abl_${ab}_final.log 2>&1
        echo "reenvío: ablación $ab fin $(date -Iseconds)" >> $LG
    done
    touch S20_R5/ABL_GPU_LISTAS
}
if [ "$ADOPT" = "1" ]; then
    mkdir -p S20_R5/ft/C2_rc/s0_solo
    mv S20_R5/ft/C2_rc/fin_s0_f*.npz S20_R5/ft/C2_rc/estado_s0_f*.pt S20_R5/ft/C2_rc/s0_solo/
    (   # GPU0: ablaciones cuando quede libre
        libre=0; until [ $libre -ge 10 ]; do if pgrep -f train_rn18_in1k > /dev/null; then libre=0; else libre=$((libre + 1)); fi; sleep 60; done
        ablaciones 0 3
    ) &
    echo "reenvío: C2_rc semillas 1-4 es (GPU1) inicio $(date -Iseconds)" >> $LG
    $PY -u code/ft_rc_r5.py --cand C2 --fase es --seeds 1,2,3,4 --device 1 > $L/c2_rc_es_s1234.log 2>&1
    echo "reenvío: C2_rc final 5 semillas (GPU1) inicio $(date -Iseconds)" >> $LG
    $PY -u code/ft_rc_r5.py --cand C2 --fase final --seeds 0,1,2,3,4 --device 1 > $L/c2_rc_final_5s.log 2>&1
    echo "reenvío: C2_rc 5 semillas fin $(date -Iseconds)" >> $LG
    touch S20_R5/RC_5S_LISTO
    wait
else
    ablaciones 1 0
fi
