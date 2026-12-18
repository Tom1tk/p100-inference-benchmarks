#!/usr/bin/env bash
# Glimmer GL-series speed driver (2026-12-18), adapted from scripts/qwen4/run-q28-v552.sh.
# One arm per invocation: TAG=label, SM=split mode, EXTRA=extra server flags (one lever per run).
# Smoke prompt first (coherence), then per depth: rep 1 cold fill, reps 2-3 replay from the prompt cache (decode only).
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG=${TAG:?}; SM=${SM:-layer}
BIN=${BIN:-/root/glimmer-llama.cpp/build-p100/bin/llama-server}
M=${M:-/root/glimmer/meta-int4/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}
C=${C:-131072}; mkdir -p logs/glimmer results; L=logs/glimmer/gl-$TAG; CSV=results/gl-$TAG.csv
DEPTHS=${DEPTHS:-"16000"}

ABORT_TEMP=80 INTERVAL=2 ./scripts/gpu-monitor.sh > $L-temps.log 2>/dev/null & MON=$!
CUDA_DEVICE_ORDER=PCI_BUS_ID $BIN -m $M --load-mode none --fit off -sm $SM -ngl 999 -fa on \
    -ub 1024 -b 2048 --jinja -c $C -kvu --cache-ram 1024 ${EXTRA:-} \
    --host 127.0.0.1 --port 8090 -np 1 > $L.server.log 2>&1 & SRV=$!
( while kill -0 $SRV 2>/dev/null; do
    a=$(awk '/^(anon|shmem) /{s+=$2} END{print s}' /sys/fs/cgroup/memory.stat)
    [ "$a" -gt 30000000000 ] && { echo "RAM WATCHDOG anon=$((a/1000000)) MB" | tee -a $L.server.log; kill $SRV; }
    sleep 2; done ) &
trap 'kill $SRV $MON 2>/dev/null; wait $SRV 2>/dev/null' EXIT
until curl -sf localhost:8090/health >/dev/null; do
  kill -0 $SRV 2>/dev/null || { echo "SERVER DIED"; tail -8 $L.server.log; exit 1; }
  sleep 5
done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo "(after load)"

curl -s -m 600 localhost:8090/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number, then name the capital of Australia."}],"max_tokens":400,"temperature":0}' > $L-smoke.json
python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));m=d["choices"][0]["message"];print("SMOKE:", (m.get("content") or "").replace(chr(10)," ")[:300], "| reasoning chars", len(m.get("reasoning_content") or ""), "| %.1f t/s"%d["timings"]["predicted_per_second"])' $L-smoke.json \
  || { echo "smoke failed"; head -c 400 $L-smoke.json; exit 1; }

echo "target,rep,prompt_n,prefill_tps,decode_tps,draft_n,draft_accepted,vram0_mib,vram1_mib,peak_c,anon_gb" > $CSV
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
    "max_tokens": 200, "temperature": 0, "cache_prompt": False}))
PY
  for r in 1 2 3; do
    [ $r -gt 1 ] && sed -i 's/"cache_prompt": false/"cache_prompt": true/' $L.req.json
    curl -s -m 1800 localhost:8090/v1/chat/completions -H 'Content-Type: application/json' -d @$L.req.json > $L-$d-r$r.resp.json \
      || { echo "$d: request failed (server killed?)"; break 2; }
    vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd,)
    peak=$(tr '|' '\n' < $L-temps.log | awk -F', ' 'NF>=3{print $2}' | sort -n | tail -1)
    anon=$(awk '/^(anon|shmem) /{s+=$2} END{printf "%.1f",s/1e9}' /sys/fs/cgroup/memory.stat)
    python3 -c 'import json,sys;t=json.load(open(sys.argv[1]))["timings"];print("%s,%s,%d,%.1f,%.2f,%s,%s,%s,%s,%s"%(sys.argv[2],sys.argv[3],t["prompt_n"],t["prompt_per_second"],t["predicted_per_second"],t.get("draft_n",""),t.get("draft_n_accepted",""),sys.argv[4],sys.argv[5],sys.argv[6]))' \
      $L-$d-r$r.resp.json $d $r "$vram" "$peak" "$anon" | tee -a $CSV || { echo "$d: bad response"; head -c 300 $L-$d-r$r.resp.json; break 2; }
  done
done
column -s, -t $CSV
