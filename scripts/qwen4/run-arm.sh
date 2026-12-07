#!/usr/bin/env bash
# Usage: run-arm.sh <label> <reps> <llama-server args...>
# Starts a server on :8090, runs <reps> fixed requests, logs prefill/decode/VRAM/temp, stops the server.
set -u
LABEL=$1; REPS=$2; shift 2
cd /root/qwen4; mkdir -p logs
LOG=logs/$LABEL.server.log; OUT=logs/$LABEL.results.txt
BIN=${BIN:-/root/mainline-llama.cpp/build-cuda-p100/bin/llama-server}
CUDA_DEVICE_ORDER=PCI_BUS_ID $BIN "$@" --host 127.0.0.1 --port 8090 -np 1 --jinja > "$LOG" 2>&1 &
SRV=$!
# anon RAM watchdog: user limit 14 GB for model loads; kill at 13.5 GB to leave headroom
( while kill -0 $SRV 2>/dev/null; do
    a=$(awk '/^(anon|shmem) /{s+=$2} END{print s}' /sys/fs/cgroup/memory.stat)
    [ "$a" -gt 13500000000 ] && { echo "$LABEL: RAM WATCHDOG anon=$((a/1000000)) MB, killing server" | tee -a "$OUT"; kill $SRV; }
    sleep 2; done ) &
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
until curl -sf localhost:8090/health >/dev/null; do
  kill -0 $SRV 2>/dev/null || { echo "$LABEL: SERVER DIED"; grep -v 'unused tensor' "$LOG" | tail -5; exit 1; }
  sleep 5
done
echo "$LABEL: ready ($*)" | tee "$OUT"
PROMPT=$(python3 -c 'import json;print(json.dumps("Summarise the following in three bullet points.\n\n"+open("/root/p100-benchmarks/prompts/h11-depth-prompt.txt").read()[:2500]))')
for r in $(seq 1 "$REPS"); do
  T=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1)
  [ "$T" -ge 80 ] && { echo "$LABEL: ABORT temp ${T}C" | tee -a "$OUT"; exit 1; }
  curl -s localhost:8090/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":$PROMPT}],\"max_tokens\":200,\"temperature\":0,\"cache_prompt\":false,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
    | tee logs/$LABEL.resp.json | python3 -c 'import json,sys;t=json.load(sys.stdin)["timings"];print("rep prefill %.1f t/s (%d tok)  decode %.2f t/s (%d tok)"%(t["prompt_per_second"],t["prompt_n"],t["predicted_per_second"],t["predicted_n"]))' | tee -a "$OUT"
done
nvidia-smi --query-gpu=index,memory.used,temperature.gpu --format=csv,noheader | tee -a "$OUT"
awk '/^anon /{printf "cgroup anon %.1f GB\n",$2/1e9}' /sys/fs/cgroup/memory.stat | tee -a "$OUT"
