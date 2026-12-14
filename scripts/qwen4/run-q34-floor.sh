#!/usr/bin/env bash
# Q34 step 3b (2026-12-14): noise floor. The BF16-engram build again, scored against its own saved logits (q34-ref-bf16.kld).
# Two-card -sm tensor runs need not be bit-exact; if this KLD is near the Q8_0/Q5_0 values, their gap is noise.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN=/root/wisp-v552/build-p100/bin/llama-perplexity; D=/root/qwen4/atomic/q34; f=logs/qwen4/q34-bf16-self.log
ABORT_TEMP=80 INTERVAL=2 ./scripts/gpu-monitor.sh > logs/qwen4/q34-bf16-self-temps.log 2>/dev/null & mon=$!
GGML_CUDA_P2P=1 CUDA_DEVICE_ORDER=PCI_BUS_ID $BIN -m $D/base-AD-Q4_K_M-no-ple.gguf --ple $D/ple-AD-bf16.gguf -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off \
    -f prompts/h26-100k-prompt.txt -c 512 --chunks 32 -b 512 -ub 512 -ngl 999 -fa on -sm tensor --fit off \
    --kl-divergence-base /root/qwen4/kld/q34-ref-bf16.kld --kl-divergence > $f 2>&1 & p=$!
( while kill -0 $p 2>/dev/null; do
    a=$(awk '/^(anon|shmem) /{s+=$2} END{print s}' /sys/fs/cgroup/memory.stat)
    [ "$a" -gt 52000000000 ] && { echo "RAM WATCHDOG $((a/1000000)) MB" | tee -a $f; kill $p; }
    sleep 2; done ) &
wait $p; rc=$?; kill $mon 2>/dev/null
echo "bf16-self rc=$rc peak $(tr '|' '\n' < logs/qwen4/q34-bf16-self-temps.log | awk -F', ' 'NF>=3{print $2}' | sort -n | tail -1)C"
[ $rc -eq 0 ] && printf 'bf16_self,%s,%s,%s,%s,%s,%s\n' "$(grep -m1 'Mean    KLD:' $f | awk '{print $3}')" "$(grep -m1 '99.0%   KLD:' $f | awk '{print $3}')" \
    "$(grep -m1 '99.9%   KLD:' $f | awk '{print $3}')" "$(grep -m1 'Same top p:' $f | awk '{print $4}')" \
    "$(grep -m1 'Mean PPL(Q)' $f | awk '{print $4}')" "$(grep -m1 'Mean PPL(base)' $f | awk '{print $4}')" >> results/q34-kld.csv
column -s, -t results/q34-kld.csv
