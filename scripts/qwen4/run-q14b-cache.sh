#!/usr/bin/env bash
# Q14: prompt-cache reuse within the 14 GB RAM ceiling (H19 protocol on Qwen4). Q13 command, but:
#   --cache-ram 0 (no host prompt cache: the 11.5 GB engram leaves ~1.2 GB headroom)
#   -np 2 -kvu: a second slot sharing the 102400-token KV pool, so unrelated requests (opencode titles etc.)
#               land in slot 1 and the session's KV stays resident in slot 0 instead of being evicted to RAM
#   -ctxcp 4:   caps the host-RAM GDN state checkpoints (~0.14 GB each, per slot; Q14 measured)
#   -sps 0.9:   Q14 fix: a short unrelated prompt matched slot 0 at 0.47 on chat-template tokens alone and evicted the session
# Session: ~30k-token system prompt, turns 1-4, one unrelated request, turn 5, turn 5 with cache_prompt=false (control).
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN=/root/junk-llama.cpp-p100/build-p100/bin/llama-server
M=/root/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
L=logs/qwen4/q14b-cache; CSV=results/q14b-cache.csv

ABORT_TEMP=80 INTERVAL=2 ./scripts/gpu-monitor.sh > $L-temps.log 2>/dev/null & MON=$!
CUDA_DEVICE_ORDER=PCI_BUS_ID $BIN -m $M -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off -ngl 999 -fa on \
    -ub 1024 -b 2048 --spec-type draft-mtp --spec-draft-n-max 2 --jinja -c 102400 --cache-ram 0 \
    -np 2 -kvu -ctxcp 4 -sps 0.9 --host 127.0.0.1 --port 8090 > $L.server.log 2>&1 & SRV=$!
( while kill -0 $SRV 2>/dev/null; do
    a=$(awk '/^(anon|shmem) /{s+=$2} END{print s}' /sys/fs/cgroup/memory.stat)
    [ "$a" -gt 13500000000 ] && { echo "RAM WATCHDOG anon=$((a/1000000)) MB" | tee -a $L.server.log; kill $SRV; }
    sleep 1; done ) &
trap 'kill $SRV $MON 2>/dev/null; wait $SRV 2>/dev/null' EXIT
until curl -sf localhost:8090/health >/dev/null; do
  kill -0 $SRV 2>/dev/null || { echo "SERVER DIED"; grep -v 'unused tensor' $L.server.log | tail -5; exit 1; }
  sleep 5
done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; awk '/^anon /{printf "anon %.2f GB (after load)\n",$2/1e9}' /sys/fs/cgroup/memory.stat

python3 - "$CSV" <<'PY'
import json, sys, urllib.request
def post(path, body):
    r = urllib.request.urlopen(urllib.request.Request("http://localhost:8090" + path, json.dumps(body).encode(),
        {"Content-Type": "application/json"}), timeout=1800)
    return json.load(r)
def anon():
    return next(int(l.split()[1]) for l in open("/sys/fs/cgroup/memory.stat") if l.startswith("anon ")) / 1e9
text = open("prompts/h26-100k-prompt.txt").read()
cut = int(len(text) * 30000 / len(post("/tokenize", {"content": text})["tokens"]))
msgs = [{"role": "system", "content": "You are a code reviewer. Source files follow.\n\n" + text[:cut]}]
asks = ["Which file defines the model architecture registry? One sentence.",
        "What does the adapter file implement? One sentence.",
        "Name one function from the batch handling code. One sentence.",
        "Which file handles the KV cache? One sentence.",
        "Summarise what you have told me so far in one sentence."]
out = open(sys.argv[1], "w"); out.write("step,prompt_n,prompt_ms,cache_n,anon_gb\n")
def turn(label, messages, cache=True):
    r = post("/v1/chat/completions", {"messages": messages, "max_tokens": 60, "temperature": 0, "cache_prompt": cache,
        "chat_template_kwargs": {"enable_thinking": False}})
    t = r["timings"]; row = "%s,%d,%.0f,%s,%.2f" % (label, t["prompt_n"], t["prompt_ms"], t.get("cache_n", ""), anon())
    print(row, flush=True); out.write(row + "\n"); out.flush()
    return r["choices"][0]["message"]["content"]
for i, a in enumerate(asks[:4], 1):
    msgs.append({"role": "user", "content": a})
    msgs.append({"role": "assistant", "content": turn("turn%d" % i, msgs)})
turn("unrelated", [{"role": "user", "content": "Write a haiku about autumn."}])
msgs.append({"role": "user", "content": asks[4]})
turn("turn5", msgs)
for i in range(6, 10):
    msgs.append({"role": "assistant", "content": "ok"}); msgs.append({"role": "user", "content": "Name another file. One sentence."})
    turn("turn%d" % i, msgs)
turn("unrelated2", [{"role": "user", "content": "Name three rivers."}])
msgs.append({"role": "assistant", "content": "ok"}); msgs.append({"role": "user", "content": "One more file name."})
turn("turn10", msgs)
turn("turn10-nocache", msgs, cache=False)
PY
echo "peak $(tr '|' '\n' < $L-temps.log | awk -F', ' 'NF>=3{print $2}' | sort -n | tail -1)C"
grep -c "selected slot" $L.server.log || true
