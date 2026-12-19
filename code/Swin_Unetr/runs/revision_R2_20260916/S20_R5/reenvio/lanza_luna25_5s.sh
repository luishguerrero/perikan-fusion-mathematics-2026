#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio; LG=S20_R5/logs/lanza.log; S=S20_R5
espera () { ok=0; while [ $ok -lt 5 ]; do ram=$(free -g | awk '/^Mem/{print $7}'); gl=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1)
  if [ "$ram" -ge 20 ] && [ "$gl" -ge 6000 ]; then ok=$((ok+1)); else ok=0; fi; sleep 60; done; }
uno () {   # $1 marca, $2 dir, $3 tag, $4 GPU
  until [ -f $S/$1 ]; do sleep 300; done
  grep -q "LUNA25_PERIKAN5_${3^^}_LISTO" $L/luna25_perikan5_$3.log 2>/dev/null && return
  espera $4; echo "$(date -Iseconds) LUNA25 PeriKAN 5 semillas $3 (GPU$4)" >> $LG
  nice -n 5 $PY -u $S/reenvio/luna25_perikan5_r5.py --dir $2 --tag $3 --device $4 >> $L/luna25_perikan5_$3.log 2>&1
}
uno RC_5S_LISTO ft/C2_rc rc 1
uno LD_5S_LISTO ft/C2_rc_dosisbaja ld 1
