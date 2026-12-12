#!/usr/bin/env bash
# Q26/Q27 quality: KLD of quantised KV against f16 KV, same wisp binary and weights, so only the KV type differs.
# One 4096-token chunk of prompts/h26-100k-prompt.txt (the second half is scored, so KV holds 2-4k tokens of context).
# Yardstick: Q18 wisp vs mainline 0.0099-0.0101. RAM ceiling 18 GB (watchdog 17.5 GB).
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FORK=/root/wisp-llama.cpp-p100/build-p100/bin/llama-perplexity
M=/root/qwen4/atomic/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf
BASE=/root/qwen4/kld/q26-f16kv.kld; mkdir -p /root/qwen4/kld logs/qwen4
CSV=results/q26-kld.csv; KVS=${KVS:-"q8_0 q4_0"}

ppl() {  # label extra...
    local label=$1; shift; local log=logs/qwen4/q26-kld-$label.log
    ABORT_TEMP=80 INTERVAL=2 ./scripts/gpu-monitor.sh > logs/qwen4/q26-kld-$label-temps.log 2>/dev/null & local mon=$!
    GGML_CUDA_P2P=1 CUDA_DEVICE_ORDER=PCI_BUS_ID $FORK -m $M -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off --fit off \
        -sm tensor -f prompts/h26-100k-prompt.txt -c 4096 --chunks 1 -b 2048 -ub 1024 -ngl 999 -fa on "$@" > "$log" 2>&1 & local p=$!
    ( while kill -0 $p 2>/dev/null; do
        a=$(awk '/^(anon|shmem) /{s+=$2} END{print s}' /sys/fs/cgroup/memory.stat)
        [ "$a" -gt 30000000000 ] && { echo "RAM WATCHDOG anon=$((a/1000000)) MB" | tee -a "$log"; kill $p; }
        sleep 2; done ) &
    wait $p; local rc=$?; kill $mon 2>/dev/null
    echo "--- $label rc=$rc, peak $(tr '|' '\n' < logs/qwen4/q26-kld-$label-temps.log | awk -F', ' 'NF>=3{print $2}' | sort -n | tail -1)C ---"
    return $rc
}

echo "label,mean_kld,p99_kld,p999_kld,same_top_pct" > $CSV
ppl f16-base --kl-divergence-base $BASE || exit 1
for kv in $KVS; do
    f=logs/qwen4/q26-kld-$kv.log
    if ppl $kv -ctk $kv -ctv $kv --kl-divergence-base $BASE --kl-divergence; then
        printf '%s,%s,%s,%s,%s\n' $kv "$(grep -m1 'Mean    KLD:' $f | awk '{print $3}')" "$(grep -m1 '99.0%   KLD:' $f | awk '{print $3}')" \
            "$(grep -m1 '99.9%   KLD:' $f | awk '{print $3}')" "$(grep -m1 'Same top p:' $f | awk '{print $4}')" >> $CSV
    else echo "$kv,FAILED,,," >> $CSV; fi
done
rm -f $BASE
column -s, -t $CSV
