#!/usr/bin/env bash
# Q31: AtomicChat AD-IQ3_S vs our AD-Q4_K_M, both the scale-1.8 edit (ours = 12-04 upload, sha 3081f7; recompute-1.5 IQ3_S would be a second lever), wisp v5.52, -sm tensor + P2P (2026-12-09).
# Step 1: KLD of IQ3_S against Q4_K_M logits (Unsloth reference deleted, so relative only). 8x512 tokens, as Q21.
#   AtomicChat vs BF16: Q4_K_M 0.105, IQ3_S 0.139, IQ2_XS 0.338. Gate: mean KLD > 0.25 = IQ2-class loss, stop before the speed arm.
# Step 2: run-q28-v552.sh with M=IQ3_S, TAG=v552-iq3s. Control: banked results/q28-v552.csv (f16, same command).
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN=/root/wisp-v552/build-p100
Q4=/root/qwen4/atomic/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf
IQ3=${CAND:-/root/qwen4/atomic/iq3s/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf}  # CAND/Q/LABEL: reused by Q32 (Q4_0 experts)
Q=${Q:-q31}; LABEL=${LABEL:-iq3s}
BASE=/root/qwen4/kld/$Q-base.kld; mkdir -p /root/qwen4/kld logs/qwen4
CSV=results/$Q-kld.csv

ppl() {  # label model extra...
    local label=$1 model=$2; shift 2
    local log=logs/qwen4/$Q-$label.log
    ABORT_TEMP=80 INTERVAL=2 ./scripts/gpu-monitor.sh > logs/qwen4/$Q-$label-temps.log 2>/dev/null & local mon=$!
    GGML_CUDA_P2P=1 CUDA_DEVICE_ORDER=PCI_BUS_ID $BIN/bin/llama-perplexity -m "$model" -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off \
        -f prompts/h26-100k-prompt.txt -c 512 --chunks 8 -b 512 -ub 512 -ngl 999 -fa on -sm tensor --fit off "$@" > "$log" 2>&1 & local p=$!
    ( while kill -0 $p 2>/dev/null; do   # anon RAM watchdog, 32 GB service cap since 2026-12-12
        a=$(awk '/^(anon|shmem) /{s+=$2} END{print s}' /sys/fs/cgroup/memory.stat)
        [ "$a" -gt 30000000000 ] && { echo "RAM WATCHDOG anon=$((a/1000000)) MB" | tee -a "$log"; kill $p; }
        sleep 2; done ) &
    wait $p; local rc=$?
    kill $mon 2>/dev/null
    echo "--- $label rc=$rc, peak $(tr '|' '\n' < logs/qwen4/$Q-$label-temps.log | awk -F', ' 'NF>=3{print $2}' | sort -n | tail -1)C ---"
    return $rc
}

echo "label,mean_kld,p99_kld,p999_kld,same_top_pct,ppl" > "$CSV"
ppl ref-q4km "$Q4" --kl-divergence-base "$BASE" || exit 1
f=logs/qwen4/$Q-$LABEL.log
ppl $LABEL "$IQ3" --kl-divergence-base "$BASE" --kl-divergence || { echo "$LABEL,FAILED,,,," >> "$CSV"; exit 1; }
kld=$(grep -m1 'Mean    KLD:' $f | awk '{print $3}')
printf '%s,%s,%s,%s,%s,%s\n' $LABEL "$kld" "$(grep -m1 '99.0%   KLD:' $f | awk '{print $3}')" "$(grep -m1 '99.9%   KLD:' $f | awk '{print $3}')" \
    "$(grep -m1 'Same top p:' $f | awk '{print $4}')" "$(grep -m1 'Mean PPL(Q)' $f | awk '{print $4}')" >> "$CSV"
rm -f "$BASE"
column -s, -t "$CSV"
awk -v k="$kld" 'BEGIN{exit !(k>0.25)}' && { echo "GATE: mean KLD $kld > 0.25, speed arm skipped"; exit 0; }

BIN=$BIN/bin/llama-server TAG=v552-$LABEL M=$IQ3 ./scripts/qwen4/run-q28-v552.sh
