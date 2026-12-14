#!/usr/bin/env bash
# Q34 step 1 (2026-12-14): engram-only GGUFs (per_layer_token_embd) from the AtomicChat 1.8 BF16 safetensors, at BF16 and Q8_0.
# Source: /root/qwen4/atomic/q34-stage = config.json + an index filtered to the 131 ple_embedding tensors (symlinked shards 1-11, 33).
# CPU only, idle IO/CPU priority. qwen4exp streams one safetensors shard at a time (f32), so RAM stays ~15 GB; watchdog 30 GB.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY=/root/venvs/convert/bin/python; CONV=/root/p100-benchmarks/scripts/qwen4/q34-convert-ple.py
S=/root/qwen4/atomic/q34-stage; O=/root/qwen4/atomic/q34; mkdir -p $O logs/qwen4
for t in ${TYPES:-bf16 q8_0}; do
    out=$O/ple-AD-$t.gguf; log=logs/qwen4/q34-build-$t.log
    [ -s $out ] && { echo "$out exists, skip"; continue; }
    nice -n 19 ionice -c3 $PY $CONV $S --ple-only --outtype $t --outfile $out > $log 2>&1 & p=$!
    ( while kill -0 $p 2>/dev/null; do
        a=$(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat)
        [ "$a" -gt 30000000000 ] && { echo "RAM WATCHDOG anon=$((a/1000000)) MB" | tee -a $log; kill $p; }
        sleep 5; done ) &
    wait $p; rc=$?
    echo "$t rc=$rc $(stat -c %s $out 2>/dev/null) bytes"; tail -2 $log
    [ $rc -eq 0 ] || { rm -f $out; exit 1; }
done
