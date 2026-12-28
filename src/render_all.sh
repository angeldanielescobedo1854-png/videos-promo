#!/bin/bash
# Renderiza todas las tomas en bloques, 4 procesos de 1 hilo. Reanudable: omite los fotogramas ya hechos.
export KW=${KW:?} RES=${RES:-1600x900} TH=1 SPP=${SPP:-6}
D=$(dirname "$0"); mkdir -p $KW/fr
{ for s in s3a:96 s1b:72 s4h:60 s5b:72 s2a:48 s5a:48 s4g:36 s3b:72 s2c:48 s2b:48 s1a:48 s4a:12 s4b:12 s4c:12 s4d:12 s4e:12 s4f:12; do
  n=${s#*:}; for ((a=0;a<n;a+=24)); do echo "${s%:*} $a:$((a+24<n?a+24:n))"; done; done; } |
xargs -P4 -L1 sh -c 'python3 '"$D"'/shots.py $0 $1 $KW/fr 2>&1 | grep --line-buffered -E "Error|DONE" >> $KW/render.log'
