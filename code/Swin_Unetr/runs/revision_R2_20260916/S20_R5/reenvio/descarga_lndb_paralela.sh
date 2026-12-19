#!/bin/bash
cd ${PERIKAN_ROOT:-.}/Swin_Unetr/datos_externos/LNDb
grep -q DESCARGA_LNDB_TERMINADA descarga.log 2>/dev/null && exit 0
ok_md5 () { [ -f "$1" ] && [ "$(md5sum "$1" | cut -d" " -f1)" = "$2" ]; }
uno () {   # $1 archivo, $2 url, $3 md5
  for intento in 1 2 3 4 5 6 7 8; do
    ok_md5 "$1" "$3" && { echo "$(date +%H:%M) OK $1"; return 0; }
    wget -q -c --tries=10 --timeout=60 --waitretry=30 -O "$1" "$2"
  done
  ok_md5 "$1" "$3" && echo "$(date +%H:%M) OK $1" || echo "$(date +%H:%M) FALLO_MD5 $1"
}
while IFS=$(printf "\t") read -r k url md5; do
  if ok_md5 "$k" "$md5"; then continue; fi
  uno "$k" "$url" "$md5" &
  sleep 2
done < archivos.tsv
wait
todo=1
while IFS=$(printf "\t") read -r k url md5; do ok_md5 "$k" "$md5" || todo=0; done < archivos.tsv
[ $todo = 1 ] && echo "$(date +%H:%M) DESCARGA_LNDB_TERMINADA" || echo "$(date +%H:%M) FALLO_MD5 (quedan archivos sin verificar; se reintenta al relanzar)"
