#!/usr/bin/env bash
# Q18: quality gate for the wispoffates v5.51 fork (Q17a, -sm tensor + P2P). KLD of fork vs stock mainline, same Qwen4 UD-Q4_K_XL weights.
# Yardstick: H30 q5-fp16 (fp16 arithmetic alone, accepted on the 27B) = 0.018 mean KLD; 27B quant step = 0.06.
# 8x512 tokens of prompts/h26-100k-prompt.txt, as H30. MTP is not involved: it can't change the target's logits.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MAIN=/root/mainline-llama.cpp/build-cuda-p100/bin/llama-perplexity
FORK=/root/wisp-llama.cpp-p100/build-p100/bin/llama-perplexity
M=/root/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
BASE=/root/qwen4/kld/q18-base.kld; mkdir -p /root/qwen4/kld logs/qwen4
CSV=results/q18-kld.csv

ppl() {  # label bin ub extra...
    local label=$1 bin=$2 ub=$3; shift 3
    local log=logs/qwen4/q18-$label.log
    ABORT_TEMP=80 INTERVAL=2 ./scripts/gpu-monitor.sh > logs/qwen4/q18-$label-temps.log 2>/dev/null & local mon=$!
    GGML_CUDA_P2P=1 CUDA_DEVICE_ORDER=PCI_BUS_ID "$bin" -m "$M" -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off \
        -f prompts/h26-100k-prompt.txt -c 512 --chunks 8 -b 512 -ub "$ub" -ngl 999 -fa on "$@" > "$log" 2>&1 & local p=$!
    ( while kill -0 $p 2>/dev/null; do   # anon RAM watchdog, 16 GB user limit
        a=$(awk '/^(anon|shmem) /{s+=$2} END{print s}' /sys/fs/cgroup/memory.stat)
        [ "$a" -gt 15500000000 ] && { echo "RAM WATCHDOG anon=$((a/1000000)) MB" | tee -a "$log"; kill $p; }
        sleep 2; done ) &
    wait $p; local rc=$?
    kill $mon 2>/dev/null
    echo "--- $label rc=$rc, peak $(tr '|' '\n' < logs/qwen4/q18-$label-temps.log | awk -F', ' 'NF>=3{print $2}' | sort -n | tail -1)C ---"
    return $rc
}
arm() {  # label bin ub
    local f=logs/qwen4/q18-$1.log
    if ppl "$@" --kl-divergence-base "$BASE" --kl-divergence; then
        printf '%s,%s,%s,%s,%s\n' "$1" "$(grep -m1 'Mean    KLD:' $f | awk '{print $3}')" \
            "$(grep -m1 '99.0%   KLD:' $f | awk '{print $3}')" "$(grep -m1 '99.9%   KLD:' $f | awk '{print $3}')" \
            "$(grep -m1 'Same top p:' $f | awk '{print $4}')" >> "$CSV"
    else echo "$1,FAILED,,," >> "$CSV"; fi
}

echo "label,mean_kld,p99_kld,p999_kld,same_top_pct" > "$CSV"
ppl ref-main-ub512 "$MAIN" 512 --kl-divergence-base "$BASE" || exit 1
arm wisp-ub512 "$FORK" 512 -sm tensor --fit off   # prefill numerics, tensor split + in-kernel AllReduce
# skip rule: a clear fail at ub512 (above the quant step) already decides the gate
k=$(awk -F, '$1=="wisp-ub512"{print $2}' "$CSV")
if awk -v k="$k" 'BEGIN{exit !(k!="FAILED" && k+0 <= 0.06)}'; then
    arm wisp-ub1 "$FORK" 1 -sm tensor --fit off   # one-token decode graphs: hyper-connection + GDN fusions fire only here
else echo "skip wisp-ub1: ub512 KLD $k"; fi
rm -f "$BASE"
column -s, -t "$CSV"
