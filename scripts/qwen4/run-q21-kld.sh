#!/usr/bin/env bash
# Q21: KLD of AtomicChat Qwen4-35B-A3B-Uncensored AD-Q4_K_M (wisp fork, -sm tensor + P2P) vs our UD-Q4_K_XL on stock mainline.
# Measures the uncensoring edit plus quant difference against what Q1-Q20 ran. No gate: AtomicChat report 0.105 mean KLD vs BF16.
# Yardsticks: Q18 wisp on our own weights 0.0099-0.0101; 27B quant step 0.06. RAM ceiling 18 GB (user, 2026-12-07).
# 8x512 tokens of prompts/h26-100k-prompt.txt, as H30. MTP is not involved: it can't change the target's logits.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MAIN=/root/mainline-llama.cpp/build-cuda-p100/bin/llama-perplexity
FORK=/root/wisp-llama.cpp-p100/build-p100/bin/llama-perplexity
A=/root/qwen4/atomic/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf
M=/root/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
BASE=/root/qwen4/kld/q21-base.kld; mkdir -p /root/qwen4/kld logs/qwen4
CSV=results/q21-kld.csv

ppl() {  # label bin ub extra...
    local label=$1 bin=$2 ub=$3; shift 3
    local log=logs/qwen4/q21-$label.log
    ABORT_TEMP=80 INTERVAL=2 ./scripts/gpu-monitor.sh > logs/qwen4/q21-$label-temps.log 2>/dev/null & local mon=$!
    GGML_CUDA_P2P=1 CUDA_DEVICE_ORDER=PCI_BUS_ID "$bin" -m "${MODEL:-$M}" -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off \
        -f prompts/h26-100k-prompt.txt -c 512 --chunks 8 -b 512 -ub "$ub" -ngl 999 -fa on "$@" > "$log" 2>&1 & local p=$!
    ( while kill -0 $p 2>/dev/null; do   # anon RAM watchdog, 32 GB service cap since 2026-12-12
        a=$(awk '/^(anon|shmem) /{s+=$2} END{print s}' /sys/fs/cgroup/memory.stat)
        [ "$a" -gt 30000000000 ] && { echo "RAM WATCHDOG anon=$((a/1000000)) MB" | tee -a "$log"; kill $p; }
        sleep 2; done ) &
    wait $p; local rc=$?
    kill $mon 2>/dev/null
    echo "--- $label rc=$rc, peak $(tr '|' '\n' < logs/qwen4/q21-$label-temps.log | awk -F', ' 'NF>=3{print $2}' | sort -n | tail -1)C ---"
    return $rc
}
arm() {  # label bin ub
    local f=logs/qwen4/q21-$1.log
    if ppl "$@" --kl-divergence-base "$BASE" --kl-divergence; then
        printf '%s,%s,%s,%s,%s\n' "$1" "$(grep -m1 'Mean    KLD:' $f | awk '{print $3}')" \
            "$(grep -m1 '99.0%   KLD:' $f | awk '{print $3}')" "$(grep -m1 '99.9%   KLD:' $f | awk '{print $3}')" \
            "$(grep -m1 'Same top p:' $f | awk '{print $4}')" >> "$CSV"
    else echo "$1,FAILED,,," >> "$CSV"; fi
}

echo "label,mean_kld,p99_kld,p999_kld,same_top_pct" > "$CSV"
ppl ref-main-ub512 "$MAIN" 512 --kl-divergence-base "$BASE" || exit 1
MODEL=$A arm atomic-wisp-ub512 "$FORK" 512 -sm tensor --fit off   # one arm: decode-path numerics of the fork already passed in Q18
rm -f "$BASE"
column -s, -t "$CSV"
