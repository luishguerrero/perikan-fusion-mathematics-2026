#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio; LG=S20_R5/logs/lanza.log; S=S20_R5
[ -f $S/COMP_CRIBADO_LISTO ] && exit 0
if [ ! -f $S/attn/comp/offsets.npz ]; then
  grep -q COMP_OFFSETS_LISTO $L/comp_offsets.log 2>/dev/null || nice -n 10 $PY -u $S/reenvio/comp_offsets_r5.py > $L/comp_offsets.log 2>&1
fi
[ -f $S/attn/comp/offsets.npz ] || { echo "$(date -Iseconds) PeriKAN complementaria: FALLÓ comp_offsets_r5.py" >> $LG; exit 1; }
ok=0
while [ $ok -lt 5 ]; do
  ram=$(free -g | awk '/^Mem/{print $7}'); gl=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
  if [ "$ram" -ge 14 ] && [ "$gl" -ge 6000 ]; then ok=$((ok+1)); else ok=0; fi; sleep 60
done
echo "$(date -Iseconds) PeriKAN complementaria: cribado comp_head_r5.py (GPU1, paralelo, solo desarrollo)" >> $LG
nice -n 5 $PY -u $S/reenvio/comp_head_r5.py --device cuda:1 >> $L/comp_head.log 2>&1
if grep -q COMP_CRIBADO_LISTO $L/comp_head.log; then touch $S/COMP_CRIBADO_LISTO; echo "$(date -Iseconds) COMP_CRIBADO_LISTO" >> $LG
else echo "$(date -Iseconds) PeriKAN complementaria: el cribado no terminó, ver $L/comp_head.log" >> $LG; fi
