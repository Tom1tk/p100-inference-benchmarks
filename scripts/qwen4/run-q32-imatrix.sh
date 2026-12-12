#!/usr/bin/env bash
# Q32 step 1: imatrix for the Q4_0-expert requant, collected on our AD-Q4_K_M (scale-1.8; AtomicChat publish no imatrix).
# Calibration: bartowski calibration_datav3 (general text), not the KLD/speed corpus. -sm layer: whole matmuls per card
# so the collector sees full activations (tensor split hands it partials). RAM watchdog 17.5 GB, abort 80 C.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN=/root/wisp-v552/build-p100/bin/llama-imatrix
M=/root/qwen4/atomic/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf
OUT=/root/qwen4/calib/q32-imatrix.gguf; L=logs/qwen4/q32-imatrix
ABORT_TEMP=80 INTERVAL=2 ./scripts/gpu-monitor.sh > $L-temps.log 2>/dev/null & MON=$!
GGML_CUDA_P2P=1 CUDA_DEVICE_ORDER=PCI_BUS_ID $BIN -m $M -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off \
    -f /root/qwen4/calib/calibration_datav3.txt -o $OUT -c 512 -b 512 -ub 512 -ngl 999 -fa on -sm layer > $L.log 2>&1 & P=$!
( while kill -0 $P 2>/dev/null; do
    a=$(awk '/^(anon|shmem) /{s+=$2} END{print s}' /sys/fs/cgroup/memory.stat)
    [ "$a" -gt 30000000000 ] && { echo "RAM WATCHDOG anon=$((a/1000000)) MB" | tee -a $L.log; kill $P; }
    sleep 2; done ) &
wait $P; rc=$?; kill $MON 2>/dev/null
echo "imatrix rc=$rc, peak $(tr '|' '\n' < $L-temps.log | awk -F', ' 'NF>=3{print $2}' | sort -n | tail -1)C"
grep -E 'Final estimate|chunks|storing' $L.log | tail -3; ls -l $OUT
