#!/bin/bash
set -u
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/runs/revision_R2_20260916
PY=${PYTHON:-python}; L=S20_R5/logs_reenvio; LG=S20_R5/logs/lanza.log; S=S20_R5
[ "${1:-}" = "--ya" ] || sleep 120                                  # drivers y GPU tras el arranque
if pgrep -f "ft_rc_r5.py|ft_abl_r5.py|ft_ld_r5.py|ft_esc_r5.py" > /dev/null; then   # (pgrep desde cron: no se encuentra a sí mismo)
    echo "$(date -Iseconds) relanza_reenvio: ya hay entrenamientos corriendo; no relanzo" >> $LG; exit 0
fi
nvidia-smi > /dev/null 2>&1 || { echo "$(date -Iseconds) relanza_reenvio: nvidia-smi FALLA; no relanzo" >> $LG; exit 1; }
echo "$(date -Iseconds) relanza_reenvio: reanudando cadenas" >> $LG
espera_ram () { ok=0; until [ $ok -ge 5 ]; do av=$(free -g | awk '/^Mem:/{print $7}'); if [ "$av" -ge 14 ]; then ok=$((ok + 1)); else ok=0; fi; sleep 60; done; }
gpu1_definitiva () {   # = lanza_definitiva_v3.sh tras la adopción (ya decidida el 1-oct)
    if [ ! -f $S/RC_ES5_LISTO ]; then
        espera_ram; echo "$(date -Iseconds) relanza: C2_rc es semillas 1-4 (GPU1)" >> $LG
        $PY -u code/ft_rc_r5.py --cand C2 --fase es --seeds 1,2,3,4 --device 1 >> $L/c2_rc_es_s1234.log 2>&1 && touch $S/RC_ES5_LISTO
    fi
    if [ ! -f $S/RC_5S_LISTO ]; then
        espera_ram; echo "$(date -Iseconds) relanza: C2_rc final semillas 0,1,2 (GPU1)" >> $LG
        $PY -u code/ft_rc_r5.py --cand C2 --fase final --seeds 0,1,2 --seeds-ek 0,1,2,3,4 --device 1 >> $L/c2_rc_final_s012.log 2>&1
        until [ -f $S/RC_FIN34_LISTO ]; do sleep 60; done
        n=$(ls $S/ft/C2_rc/fin_s?_f?.npz 2>/dev/null | wc -l)
        if [ "$n" -eq 25 ]; then touch $S/RC_5S_LISTO; echo "$(date -Iseconds) relanza: C2_rc 5 semillas fin" >> $LG; fi
    fi
}
gpu0_definitiva () {   # = lanza_gpu0_v3.sh (ablaciones con R = 3 y luego final de las semillas 3 y 4)
    if [ ! -f $S/ABL_GPU_LISTAS ]; then
        for ab in sin_aumento sin_intensidad sin_geo; do
            for fase in es final; do
                [ "$fase" = final ] && [ -f $S/ft/C2_rc_$ab/fin_s0_f4.npz ] && continue
                [ "$fase" = es ] && [ -f $S/ft/C2_rc_$ab/es_s0_f4.npz ] && continue
                espera_ram; echo "$(date -Iseconds) relanza: GPU0 ablación $ab fase $fase" >> $LG
                $PY -u code/ft_abl_r5.py --cand C2 --ablacion $ab --R 3 --fase $fase --seeds 0 --device 0 >> $L/abl_${ab}_${fase}.log 2>&1
            done
        done
        touch $S/ABL_GPU_LISTAS
    fi
    if [ ! -f $S/RC_FIN34_LISTO ]; then
        until [ -f $S/RC_ES5_LISTO ]; do sleep 60; done
        espera_ram; echo "$(date -Iseconds) relanza: GPU0 C2_rc final semillas 3,4" >> $LG
        $PY -u code/ft_rc_r5.py --cand C2 --fase final --seeds 3,4 --seeds-ek 0,1,2,3,4 --device 0 >> $L/c2_rc_final_s34.log 2>&1
        [ -f $S/ft/C2_rc/fin_s4_f4.npz ] && [ -f $S/ft/C2_rc/fin_s3_f4.npz ] && touch $S/RC_FIN34_LISTO
    fi
}
eval_ablaciones () {   # = espera_eval_ablaciones.sh, solo las que aún no tienen evaluación
    for ab in sin_aumento sin_intensidad sin_geo; do
        grep -q . $L/ablaciones_gpu_eval_$ab.log 2>/dev/null && continue
        until [ -f $S/ft/C2_rc_$ab/fin_s0_f4.npz ]; do sleep 120; done
        sleep 60; CUDA_VISIBLE_DEVICES= nice -n 10 $PY -u $S/reenvio/ablaciones_gpu_eval_r5.py > $L/ablaciones_gpu_eval_$ab.log 2>&1
    done
}
brazo () {   # brazos nuevos de semilla 0 en paralelo (dosis baja GPU0, escala GPU1): lanza_ld.sh / lanza_esc.sh, que saltan lo hecho
    [ -f $S/$2 ] && return
    bash $S/reenvio/$1 > $L/${1%.sh}.out 2>&1
}
gpu1_definitiva > $L/relanza_gpu1.out 2>&1 &
gpu0_definitiva > $L/relanza_gpu0.out 2>&1 &
eval_ablaciones > $L/relanza_eval.out 2>&1 &
brazo lanza_ld.sh LD_S0_LISTO &
brazo lanza_esc.sh ESC_S0_LISTO &
brazo lanza_ld5.sh LD_5S_LISTO &
brazo lanza_abl_ld.sh ABL_LD_LISTAS &
brazo lanza_luna25_5s.sh LUNA25_5S_NUNCA &
brazo lanza_comp.sh COMP_CRIBADO_LISTO &          # [4-oct] cribado de la PeriKAN complementaria (solo desarrollo, GPU1)
brazo lanza_cierre_dev.sh FUSION_DEFINITIVA_DEV_LISTA &   # [4-oct] cierre, solo desarrollo: fusión definitiva + pruebas en seco (NO abre test/LUNA25)
( grep -q DESCARGA_LNDB_TERMINADA ../../datos_externos/LNDb/descarga.log 2>/dev/null || bash $S/reenvio/descarga_lndb_paralela.sh >> ../../datos_externos/LNDb/descarga.log 2>&1 ) &   # [5-oct] descarga de LNDb en paralelo (md5)
brazo lanza_lndb.sh LNDB_EVALUACION_TERMINADA &   # [5-oct] LNDb: prueba temprana, preparación, predicciones y evaluación única preregistrada
brazo lanza_blanda.sh BLANDA_S0_LISTO &      # [4-oct] PeriKAN dosis baja + máscara blanda, semilla 0   # [4-oct] inferencia LUNA25 de las PeriKAN de 5 semillas (sin etiquetas)       # [3-oct] ablaciones de descriptores con dosis baja (tras RC_5S_LISTO)        # [3-oct] PeriKAN con dosis baja en 5 semillas (adoptada)
wait
