#!/usr/bin/env bash
# Q34 step 3 (2026-12-14): engram precision. Same base (production minus its engram) for every arm, only --ple changes:
#   ref = BF16 engram (AtomicChat 1.8 BF16 safetensors), arms = Q8_0 engram and production's Q5_0 engram.
# Method as Q31/Q32: llama-perplexity KLD, prompts/h26-100k-prompt.txt, 32x512 (4x Q31: the engram gap may be small, and chunks are cheap next to the load), wisp v5.52, -sm tensor + P2P, engram on CPU.
# RAM watchdog (anon+shmem, whole container): 52 GB for the BF16 ref (~41 GB engram), 30 GB otherwise. Abort 80 C.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN=/root/wisp-v552/build-p100/bin/llama-perplexity
D=/root/qwen4/atomic/q34; BASEM=$D/base-AD-Q4_K_M-no-ple.gguf
REF=/root/qwen4/kld/q34-ref-bf16.kld; mkdir -p /root/qwen4/kld logs/qwen4
CSV=results/q34-kld.csv

ppl() {  # label engram ram_limit extra...
    local label=$1 ple=$2 lim=$3; shift 3
    local log=logs/qwen4/q34-$label.log
    ABORT_TEMP=80 INTERVAL=2 ./scripts/gpu-monitor.sh > logs/qwen4/q34-$label-temps.log 2>/dev/null & local mon=$!
    GGML_CUDA_P2P=1 CUDA_DEVICE_ORDER=PCI_BUS_ID $BIN -m "$BASEM" --ple "$ple" -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off \
        -f prompts/h26-100k-prompt.txt -c 512 --chunks 32 -b 512 -ub 512 -ngl 999 -fa on -sm tensor --fit off "$@" > "$log" 2>&1 & local p=$!
    ( peak=0; while kill -0 $p 2>/dev/null; do
        a=$(awk '/^(anon|shmem) /{s+=$2} END{print s}' /sys/fs/cgroup/memory.stat)
        [ "$a" -gt "$peak" ] && { peak=$a; echo $peak > logs/qwen4/q34-$label-rampeak; }
        [ "$a" -gt "$lim" ] && { echo "RAM WATCHDOG anon+shmem=$((a/1000000)) MB" | tee -a "$log"; kill $p; }
        sleep 2; done ) &
    wait $p; local rc=$?
    kill $mon 2>/dev/null
    echo "--- $label rc=$rc, peak $(tr '|' '\n' < logs/qwen4/q34-$label-temps.log | awk -F', ' 'NF>=3{print $2}' | sort -n | tail -1)C, RAM $(( $(cat logs/qwen4/q34-$label-rampeak)/1000000 )) MB ---"
    return $rc
}

echo "label,mean_kld,p99_kld,p999_kld,same_top_pct,ppl,ppl_ref" > "$CSV"
ppl ref-bf16 $D/ple-AD-bf16.gguf 52000000000 --kl-divergence-base "$REF" || exit 1
for arm in q8_0 q5_0; do
    f=logs/qwen4/q34-$arm.log
    ppl $arm $D/ple-AD-$arm.gguf 30000000000 --kl-divergence-base "$REF" --kl-divergence || { echo "$arm,FAILED,,,,," >> "$CSV"; continue; }
    printf '%s,%s,%s,%s,%s,%s,%s\n' $arm "$(grep -m1 'Mean    KLD:' $f | awk '{print $3}')" "$(grep -m1 '99.0%   KLD:' $f | awk '{print $3}')" \
        "$(grep -m1 '99.9%   KLD:' $f | awk '{print $3}')" "$(grep -m1 'Same top p:' $f | awk '{print $4}')" \
        "$(grep -m1 'Mean PPL(Q)' $f | awk '{print $4}')" "$(grep -m1 'Mean PPL(base)' $f | awk '{print $4}')" >> "$CSV"
done
column -s, -t "$CSV"
