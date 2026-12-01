#!/bin/bash
# Usage: ./vram.sh          -> runs until Ctrl+C
#        ./vram.sh 5        -> runs for 5 seconds
SECS=${1:-0}
i=0
echo "TIME      | GPU0 util  GPU0 used | GPU1 util  GPU1 used | TOTAL USED / TOTAL (MiB)"
while [ "$SECS" -eq 0 ] || [ "$i" -lt "$SECS" ]; do
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' -v t="$(date +%T)" '
    function ind(n, s,l,r,o){s=sprintf("%d",n);if(length(s)<=3)return s;l=substr(s,length(s)-2);r=substr(s,1,length(s)-3);o="";while(length(r)>2){o=","substr(r,length(r)-1)o;r=substr(r,1,length(r)-2)}return r o","l}
    {line=line sprintf(" | %4s%%  %10s", $1, ind($2)); u+=$2; tot+=$3}
    END{printf "%s%s | %s / %s\n", t, line, ind(u), ind(tot)}'
  i=$((i+1))
  sleep 1
done
