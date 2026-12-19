#!/bin/bash
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio
espera() {
  ok=0
  while [ $ok -lt 5 ]; do
    ram=$(free -g | awk '/^Mem/{print $7}'); gl=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
    if [ "$ram" -ge 14 ] && [ "$gl" -ge 6000 ]; then ok=$((ok+1)); else ok=0; fi; sleep 60
  done
}
espera; echo "$(date) escala s0 fase es lanzada (GPU1, paralelo)" >> S20_R5/logs/lanza.log
nice -n 5 $PY -u S20_R5/reenvio/ft_esc_r5.py --cand C2 --fase es --seeds 0 --micro 1 --device 1 > $L/c2_esc_es_s0.log 2>&1
espera; echo "$(date) escala s0 fase final lanzada (GPU1, paralelo)" >> S20_R5/logs/lanza.log
nice -n 5 $PY -u S20_R5/reenvio/ft_esc_r5.py --cand C2 --fase final --seeds 0 --seeds-ek 0 --micro 1 --device 1 > $L/c2_esc_final_s0.log 2>&1
if [ -f S20_R5/ft/C2_rc_escala/fin_s0_f4.npz ]; then touch S20_R5/ESC_S0_LISTO; echo "$(date) ESC_S0_LISTO creada" >> S20_R5/logs/lanza.log; else echo "$(date) C2_rc_escala: FALLÓ (sin fin_s0_f4), sin marca" >> S20_R5/logs/lanza.log; fi
