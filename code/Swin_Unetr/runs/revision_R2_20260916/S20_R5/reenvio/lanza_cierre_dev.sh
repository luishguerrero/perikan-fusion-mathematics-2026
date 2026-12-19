#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio; LG=S20_R5/logs/lanza.log; S=S20_R5
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12   # no ahogar la CPU de los entrenamientos
[ -f $S/FUSION_DEFINITIVA_DEV_LISTA ] && exit 0
until [ -f $S/LD_5S_LISTO ] && grep -q "LUNA25_PERIKAN5_LD_LISTO" $L/luna25_perikan5_ld.log 2>/dev/null; do sleep 300; done
echo "$(date -Iseconds) cierre (desarrollo): fusion_definitiva_r5.py" >> $LG
nice -n 5 $PY -u $S/reenvio/fusion_definitiva_r5.py > $L/fusion_definitiva.log 2>&1
grep -q FUSION_DEFINITIVA_LISTA $L/fusion_definitiva.log || { echo "$(date -Iseconds) cierre (desarrollo): FALLÓ fusion_definitiva_r5.py" >> $LG; exit 1; }
ok=1
for sc in "tabla_definitiva_r5.py --seco" "luna25_definitivo_r5.py --seco" "ablaciones_definitivas_r5.py --seco" "novedad_definitiva_r5.py --prueba"; do
  echo "== $sc" >> $L/cierre_seco.log
  nice -n 5 $PY -u $S/reenvio/$sc >> $L/cierre_seco.log 2>&1
  tail -3 $L/cierre_seco.log | grep -q "SECO_OK\|PRUEBA_OK" || ok=0
done
if [ $ok = 1 ]; then touch $S/FUSION_DEFINITIVA_DEV_LISTA; echo "$(date -Iseconds) FUSION_DEFINITIVA_DEV_LISTA (test y LUNA25 SIN abrir)" >> $LG
else echo "$(date -Iseconds) cierre (desarrollo): alguna prueba en seco falló, ver $L/cierre_seco.log" >> $LG; fi
