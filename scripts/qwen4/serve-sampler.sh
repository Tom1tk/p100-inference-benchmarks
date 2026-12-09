#!/usr/bin/env bash
# Analytics sampler for the Qwen4 serve (user, 2026-12-09): every 30 s, per-card power/temp/util/VRAM + the service's RAM.
# No request content. Output: logs/qwen4/serve-samples.csv (append). Run by qwen4-serve-sampler.service.
OUT=/root/p100-benchmarks/logs/qwen4/serve-samples.csv
[ -s $OUT ] || echo "time,unit,mem_gb,anon_gb,shmem_gb,swap_mb,c0_w,c0_c,c0_util,c0_mib,c1_w,c1_c,c1_util,c1_mib" > $OUT
while true; do
  u=$(systemctl is-active -q qwen4-atomic-vision && echo vision || { systemctl is-active -q qwen4-atomic-serve && echo serve || echo none; })
  cg=/sys/fs/cgroup/system.slice/qwen4-atomic-$u.service
  if [ -d $cg ]; then
    m=$(awk -v c=$(cat $cg/memory.current) '/^anon /{a=$2} /^shmem /{s=$2} END{printf "%.2f,%.2f,%.2f",c/1e9,a/1e9,s/1e9}' $cg/memory.stat)
  else m=",,"; fi
  sw=$(free -m | awk '/^Swap/{print $3}')
  g=$(nvidia-smi --query-gpu=power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ' | paste -sd,)
  echo "$(date -Is),$u,$m,$sw,$g" >> $OUT
  sleep 30
done
