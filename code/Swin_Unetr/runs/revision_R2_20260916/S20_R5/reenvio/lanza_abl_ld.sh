#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio; LG=S20_R5/logs/lanza.log; S=S20_R5
espera () {
  ok=0
  while [ $ok -lt 5 ]; do
    ram=$(free -g | awk '/^Mem/{print $7}'); gl=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1)
    if [ "$ram" -ge 14 ] && [ "$gl" -ge 6000 ]; then ok=$((ok+1)); else ok=0; fi; sleep 60
  done
}
until [ -f $S/RC_5S_LISTO ]; do sleep 120; done
uno () {   # $1 ablación, $2 GPU
  for fase in es final; do
    [ -f $S/ft/C2_rc_$1_dosisbaja/$([ $fase = es ] && echo es || echo fin)_s0_f4.npz ] && continue
    espera $2; echo "$(date -Iseconds) ablación $1 con dosis baja fase $fase (GPU$2)" >> $LG
    nice -n 5 $PY -u $S/reenvio/ft_abl_ld_r5.py --cand C2 --ablacion $1 --R 3 --fase $fase --seeds 0 --micro 1 --device $2 >> $L/abl_ld_$1_$fase.log 2>&1
  done
}
uno sin_intensidad 0 &
( sleep 30; uno sin_geo 1 ) &
wait
if [ -f $S/ft/C2_rc_sin_intensidad_dosisbaja/fin_s0_f4.npz ] && [ -f $S/ft/C2_rc_sin_geo_dosisbaja/fin_s0_f4.npz ]; then
  touch $S/ABL_LD_LISTAS; echo "$(date -Iseconds) ABL_LD_LISTAS" >> $LG
fi
