#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio; LG=S20_R5/logs/lanza.log
espera_ram () { ok=0; until [ $ok -ge 5 ]; do av=$(free -g | awk '/^Mem:/{print $7}'); if [ "$av" -ge 14 ]; then ok=$((ok + 1)); else ok=0; fi; sleep 60; done; }
for ab in sin_aumento sin_intensidad sin_geo; do
    for fase in es final; do
        espera_ram
        echo "reenvío: GPU0 ablación $ab R=3 fase $fase inicio $(date -Iseconds) · $(sha256sum code/ft_abl_r5.py | cut -c1-16)" >> $LG
        $PY -u code/ft_abl_r5.py --cand C2 --ablacion $ab --R 3 --fase $fase --seeds 0 --device 0 >> $L/abl_${ab}_${fase}.log 2>&1
    done
done
touch S20_R5/ABL_GPU_LISTAS
until [ -f S20_R5/reenvio/rejilla_decision.json ]; do sleep 60; done
ADOPT=$($PY -c "import json; print(int(json.load(open('S20_R5/reenvio/rejilla_decision.json'))['adoptar']))")
if [ "$ADOPT" = "1" ]; then
    until [ -f S20_R5/RC_ES5_LISTO ]; do sleep 60; done
    espera_ram
    echo "reenvío: GPU0 C2_rc final semillas 3,4 inicio $(date -Iseconds)" >> $LG
    $PY -u code/ft_rc_r5.py --cand C2 --fase final --seeds 3,4 --seeds-ek 0,1,2,3,4 --device 0 > $L/c2_rc_final_s34.log 2>&1
    touch S20_R5/RC_FIN34_LISTO
fi
