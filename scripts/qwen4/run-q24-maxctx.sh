#!/usr/bin/env bash
# Q24: max-context probe for the AtomicChat serve command (user, 2026-12-07): one load at -c $C, one fill near the top.
# Load VRAM vs Q22 (14,039 MiB at 102400) gives the per-token KV cost; the fill proves the depth actually serves.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN=/root/wisp-llama.cpp-p100/build-p100/bin/llama-server
M=/root/qwen4/atomic/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf
C=${C:-262144}; L=logs/qwen4/q24-ctx$C; CSV=results/q24-ctx$C.csv
DEPTHS=${DEPTHS:-$((C-6000))}

ABORT_TEMP=80 INTERVAL=2 ./scripts/gpu-monitor.sh > $L-temps.log 2>/dev/null & MON=$!
GGML_CUDA_P2P=1 CUDA_DEVICE_ORDER=PCI_BUS_ID $BIN -m $M -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off --fit off -sm tensor -ngl 999 -fa on \
    -ub 1024 -b 2048 --jinja -c $C -kvu -ctxcp 4 -sps 0.9 --cache-ram 2048 ${EXTRA:-} \
    --host 127.0.0.1 --port 8090 -np 2 > $L.server.log 2>&1 & SRV=$!
( while kill -0 $SRV 2>/dev/null; do
    a=$(awk '/^(anon|shmem) /{s+=$2} END{print s}' /sys/fs/cgroup/memory.stat)
    [ "$a" -gt 30000000000 ] && { echo "RAM WATCHDOG anon=$((a/1000000)) MB" | tee -a $L.server.log; kill $SRV; }
    sleep 2; done ) &
trap 'kill $SRV $MON 2>/dev/null; wait $SRV 2>/dev/null' EXIT
until curl -sf localhost:8090/health >/dev/null; do
  kill -0 $SRV 2>/dev/null || { echo "SERVER DIED"; grep -v 'unused tensor' $L.server.log | tail -5; exit 1; }
  sleep 5
done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo "(after load)"

echo "target,prompt_n,prefill_tps,decode_tps,draft_n,draft_accepted,vram0_mib,vram1_mib,peak_c,anon_gb" > $CSV
for d in $DEPTHS; do
  python3 - "$d" > $L.req.json <<'PY'
import json, sys, urllib.request
d = int(sys.argv[1]); text = open("prompts/h26-100k-prompt.txt").read() * 12
def ntok(s):
    r = urllib.request.urlopen(urllib.request.Request("http://localhost:8090/tokenize",
        json.dumps({"content": s}).encode(), {"Content-Type": "application/json"}))
    return len(json.load(r)["tokens"])
cut = int(len(text) * d / ntok(text))
print(json.dumps({"messages": [{"role": "user", "content": "Summarise the following in three bullet points.\n\n" + text[:cut]}],
    "max_tokens": 200, "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}))
PY
  curl -s -m 1800 localhost:8090/v1/chat/completions -H 'Content-Type: application/json' -d @$L.req.json > $L-$d.resp.json \
    || { echo "$d: request failed (server killed?)"; break; }
  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd,)
  peak=$(tr '|' '\n' < $L-temps.log | awk -F', ' 'NF>=3{print $2}' | sort -n | tail -1)
  anon=$(awk '/^(anon|shmem) /{s+=$2} END{printf "%.1f",s/1e9}' /sys/fs/cgroup/memory.stat)
  python3 -c 'import json,sys;t=json.load(open(sys.argv[1]))["timings"];print("%s,%d,%.1f,%.2f,%s,%s,%s,%s,%s"%(sys.argv[2],t["prompt_n"],t["prompt_per_second"],t["predicted_per_second"],t.get("draft_n",""),t.get("draft_n_accepted",""),sys.argv[3],sys.argv[4],sys.argv[5]))' \
    $L-$d.resp.json $d "$vram" "$peak" "$anon" | tee -a $CSV || { echo "$d: bad response"; head -c 300 $L-$d.resp.json; break; }
done
column -s, -t $CSV
