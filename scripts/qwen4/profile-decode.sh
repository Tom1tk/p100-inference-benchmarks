#!/usr/bin/env bash
# Usage: profile-decode.sh <label> <llama-server args...> — nsys-profile one short-prompt 300-token decode
set -u
LABEL=$1; shift
cd /root/qwen4; mkdir -p logs prof
BIN=/root/mainline-llama.cpp/build-cuda-p100/bin/llama-server
CUDA_DEVICE_ORDER=PCI_BUS_ID nsys profile -t cuda -s none --cpuctxsw=none -f true -o prof/$LABEL \
  $BIN "$@" --host 127.0.0.1 --port 8090 -np 1 --jinja -lv 4 > logs/$LABEL.server.log 2>&1 &
NS=$!
( while kill -0 $NS 2>/dev/null; do a=$(awk '/^(anon|shmem) /{s+=$2} END{print s}' /sys/fs/cgroup/memory.stat)
  [ "$a" -gt 13500000000 ] && { echo "RAM WATCHDOG $((a/1000000)) MB"; pkill -x llama-server; }; sleep 2; done ) &
until curl -sf localhost:8090/health >/dev/null; do kill -0 $NS 2>/dev/null || { echo DIED; tail -5 logs/$LABEL.server.log; exit 1; }; sleep 5; done
curl -s localhost:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a long story about a lighthouse keeper."}],"max_tokens":300,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' \
  | python3 -c 'import json,sys;t=json.load(sys.stdin)["timings"];print("decode %.2f t/s (%d tok, %.0f ms)"%(t["predicted_per_second"],t["predicted_n"],t["predicted_ms"]))'
pkill -INT -x llama-server; wait $NS
nsys stats -q -r cuda_gpu_kern_sum,cuda_api_sum --format csv -o prof/$LABEL prof/$LABEL.nsys-rep >/dev/null 2>&1
grep -E 'graph splits|graph nodes' logs/$LABEL.server.log | sort | uniq -c | head
