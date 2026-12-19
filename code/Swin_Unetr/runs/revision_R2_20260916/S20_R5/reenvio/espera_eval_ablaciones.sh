#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio
for ab in sin_aumento sin_intensidad sin_geo; do
    until [ -f S20_R5/ft/C2_rc_$ab/fin_s0_f4.npz ]; do sleep 120; done
    sleep 60
    CUDA_VISIBLE_DEVICES= nice -n 10 $PY -u S20_R5/reenvio/ablaciones_gpu_eval_r5.py > $L/ablaciones_gpu_eval_$ab.log 2>&1
done
