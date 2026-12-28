#!/bin/bash
# Composición 4K en 4 procesos + unión con el audio. uso: KW=<trabajo> finish.sh <salida.mp4>
set -e; D=$(dirname "$0"); cd "$KW"; rm -f seg_*.mp4
python3 $D/audio.py "$KW" mix.wav
seq 0 60 660 | xargs -P4 -I{} sh -c 'python3 '"$D"'/comp.py $KW {} $(({}+60)) $(printf seg_%03d.mp4 {}) > /dev/null'
for i in $(seq 0 60 660); do printf "file '%s/seg_%03d.mp4'\n" "$KW" $i; done > segs.txt
ffmpeg -y -v error -f concat -safe 0 -i segs.txt -i mix.wav -c:v libx264 -preset medium -b:v 20M -maxrate 30M -bufsize 40M -pix_fmt yuv420p -color_primaries bt709 -color_trc bt709 -colorspace bt709 -c:a aac -b:a 320k -movflags +faststart -t 30 "$1"
