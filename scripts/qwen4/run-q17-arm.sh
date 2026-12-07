#!/usr/bin/env bash
# Q17: wispoffates p100-series v5.51 vs the junk fork (Q11b short / Q13 16k depth as banked controls).
# Usage: run-q17-arm.sh <label> <llama-server args...>   (BIN and env such as GGML_CUDA_P2P=1 come from the caller)
# Per load: 4 short reps (first is warm-up), then 2 requests at a 16k-token prompt. 80 C abort, 15.5 GB anon RAM kill.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LABEL=$1; shift
BIN=${BIN:-/root/wisp-llama.cpp-p100/build-p100/bin/llama-server}
L=logs/qwen4/$LABEL; CSV=results/q17-wisp.csv
[ -f $CSV ] || echo "label,kind,prompt_n,prefill_tps,decode_tps,draft_n,draft_accepted,vram0_mib,vram1_mib,peak_c,anon_gb" > $CSV

ABORT_TEMP=80 INTERVAL=2 ./scripts/gpu-monitor.sh > $L-temps.log 2>/dev/null & MON=$!
CUDA_DEVICE_ORDER=PCI_BUS_ID $BIN "$@" --host 127.0.0.1 --port 8090 -np 1 --jinja > $L.server.log 2>&1 & SRV=$!
( while kill -0 $SRV 2>/dev/null; do
    a=$(awk '/^(anon|shmem) /{s+=$2} END{print s}' /sys/fs/cgroup/memory.stat)
    [ "$a" -gt 15500000000 ] && { echo "RAM WATCHDOG anon=$((a/1000000)) MB" | tee -a $L.server.log; kill $SRV; }
    sleep 2; done ) &
trap 'kill $SRV $MON 2>/dev/null; wait $SRV 2>/dev/null' EXIT
until curl -sf localhost:8090/health >/dev/null; do
  kill -0 $SRV 2>/dev/null || { echo "$LABEL: SERVER DIED"; grep -v 'unused tensor' $L.server.log | tail -8; exit 1; }
  sleep 5
done
echo "$LABEL: ready"

req() {  # $1 kind, $2 json file
  T=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1)
  [ "$T" -ge 80 ] && { echo "$LABEL: ABORT temp ${T}C"; exit 1; }
  curl -s -m 1800 localhost:8090/v1/chat/completions -H 'Content-Type: application/json' -d @$2 > $L.resp.json || { echo "request failed"; exit 1; }
  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd,)
  peak=$(tr '|' '\n' < $L-temps.log | awk -F', ' 'NF>=3{print $2}' | sort -n | tail -1)
  anon=$(awk '/^anon /{printf "%.1f",$2/1e9}' /sys/fs/cgroup/memory.stat)
  python3 -c 'import json,sys;t=json.load(open(sys.argv[1]))["timings"];print("%s,%s,%d,%.1f,%.2f,%s,%s,%s,%s,%s"%(sys.argv[2],sys.argv[3],t["prompt_n"],t["prompt_per_second"],t["predicted_per_second"],t.get("draft_n",""),t.get("draft_n_accepted",""),sys.argv[4],sys.argv[5],sys.argv[6]))' \
    $L.resp.json "$LABEL" "$1" "$vram" "$peak" "$anon" | tee -a $CSV || { echo "bad response"; head -c 400 $L.resp.json; exit 1; }
}
python3 - > $L.short.json <<'PY'
import json
p = "Summarise the following in three bullet points.\n\n" + open("prompts/h11-depth-prompt.txt").read()[:2500]
print(json.dumps({"messages": [{"role": "user", "content": p}], "max_tokens": 200, "temperature": 0, "cache_prompt": False,
                  "chat_template_kwargs": {"enable_thinking": False}}))
PY
python3 - > $L.d16k.json <<'PY'
import json, urllib.request
text = open("prompts/h26-100k-prompt.txt").read()
r = urllib.request.urlopen(urllib.request.Request("http://localhost:8090/tokenize", json.dumps({"content": text}).encode(), {"Content-Type": "application/json"}))
cut = int(len(text) * 16000 / len(json.load(r)["tokens"]))
print(json.dumps({"messages": [{"role": "user", "content": "Summarise the following in three bullet points.\n\n" + text[:cut]}],
    "max_tokens": 200, "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}))
PY
for r in 1 2 3 4; do req short $L.short.json; done
for r in 1 2; do req d16k $L.d16k.json; done
