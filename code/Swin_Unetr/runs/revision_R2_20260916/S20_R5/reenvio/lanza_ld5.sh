#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio; LG=S20_R5/logs/lanza.log; S=S20_R5; D=$S/ft/C2_rc_dosisbaja
espera () {   # $1 = GPU: >= 14 GB de RAM y >= 6 GB libres en la GPU, 5 min seguidos
  ok=0
  while [ $ok -lt 5 ]; do
    ram=$(free -g | awk '/^Mem/{print $7}'); gl=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1)
    if [ "$ram" -ge 14 ] && [ "$gl" -ge 6000 ]; then ok=$((ok+1)); else ok=0; fi; sleep 60
  done
}
if [ ! -d $D/s0_solo ]; then
  mkdir -p $D/s0_solo && mv $D/fin_s0_f*.npz $D/estado_s0_f*.pt $D/s0_solo/ && echo "$(date -Iseconds) dosis baja: fin/estado s0 de una semilla -> s0_solo" >> $LG
fi
if [ ! -f $S/LD_ES5_LISTO ]; then
  ( espera 0; echo "$(date -Iseconds) dosis baja es semillas 1,2 (GPU0, paralelo)" >> $LG
    nice -n 5 $PY -u $S/reenvio/ft_ld_r5.py --cand C2 --fase es --seeds 1,2 --micro 1 --device 0 >> $L/c2_ld_es_s12.log 2>&1 ) &
  ( sleep 30; espera 1; echo "$(date -Iseconds) dosis baja es semillas 3,4 (GPU1, paralelo)" >> $LG
    nice -n 5 $PY -u $S/reenvio/ft_ld_r5.py --cand C2 --fase es --seeds 3,4 --micro 1 --device 1 >> $L/c2_ld_es_s34.log 2>&1 ) &
  wait
  n=$(ls $D/es_s?_f?.npz 2>/dev/null | wc -l)
  if [ "$n" -eq 25 ]; then touch $S/LD_ES5_LISTO; echo "$(date -Iseconds) LD_ES5_LISTO" >> $LG; else echo "$(date -Iseconds) dosis baja es: solo $n/25, sin marca" >> $LG; exit 1; fi
fi
if [ ! -f $S/LD_5S_LISTO ]; then
  ( espera 1; echo "$(date -Iseconds) dosis baja final semillas 0,1,2 (GPU1)" >> $LG
    nice -n 5 $PY -u $S/reenvio/ft_ld_r5.py --cand C2 --fase final --seeds 0,1,2 --seeds-ek 0,1,2,3,4 --micro 1 --device 1 >> $L/c2_ld_final_s012.log 2>&1 ) &
  ( sleep 30; espera 0; echo "$(date -Iseconds) dosis baja final semillas 3,4 (GPU0)" >> $LG
    nice -n 5 $PY -u $S/reenvio/ft_ld_r5.py --cand C2 --fase final --seeds 3,4 --seeds-ek 0,1,2,3,4 --micro 1 --device 0 >> $L/c2_ld_final_s34.log 2>&1 ) &
  wait
  n=$(ls $D/fin_s?_f?.npz 2>/dev/null | wc -l)
  if [ "$n" -eq 25 ]; then touch $S/LD_5S_LISTO; echo "$(date -Iseconds) LD_5S_LISTO (PeriKAN dosis baja, 5 semillas)" >> $LG; else echo "$(date -Iseconds) dosis baja final: solo $n/25, sin marca" >> $LG; fi
fi
