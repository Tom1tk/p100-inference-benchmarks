#!/bin/bash
# Q33: --cache-ram 1024 -> 8192 with MemoryMax 18G -> 32G (container 64 GB, user 2026-12-12).
# Two chats alternate A, B, A, B on the live service. With 1 GB of host cache the second A turn
# was a full re-prefill; with 8 GB it should restore from the host cache (cache_n ~ prompt).
# Records cache_n / prompt_n / prefill / decode and the service's anon+shmem after each turn.
cd "$(dirname "$0")/../.." || exit 1
CSV=results/q33-cacheram.csv; LOG=logs/qwen4/q33; mkdir -p logs/qwen4
CG=/sys/fs/cgroup/system.slice/qwen4-atomic-vision.service/memory.stat
until curl -s localhost:8080/health | grep -q '"ok"'; do sleep 10; done
echo "turn,chat,prompt_n,cache_n,prefill_tps,decode_tps,svc_anon_shmem_gb" > "$CSV"
python3 - "$CSV" "$LOG" "$CG" <<'EOF'
import json, sys, urllib.request
csv, log, cg = sys.argv[1:]
docs = {'A': open('QWEN4.md').read()[:45000], 'B': open('HYPOTHESES.md').read()[:45000]}
hist = {k: [{'role': 'user', 'content': 'Read this document.\n\n' + v + '\n\nSummarise it in 3 bullets.'}] for k, v in docs.items()}
follow = 'Now name the single most important open item, in one sentence.'
def mem():
    s = dict(l.split() for l in open(cg))
    return (int(s['anon']) + int(s['shmem'])) / 1e9
for turn, chat in enumerate('ABAB', 1):
    req = json.dumps({'messages': hist[chat], 'max_tokens': 128, 'cache_prompt': True}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        'http://localhost:8080/v1/chat/completions', req, {'Content-Type': 'application/json'}), timeout=900))
    json.dump(r, open(f'{log}-t{turn}{chat}.resp.json', 'w'))
    t = r['timings']
    hist[chat] += [{'role': 'assistant', 'content': r['choices'][0]['message']['content'] or ''},
                   {'role': 'user', 'content': follow}]
    row = f"{turn},{chat},{t['prompt_n']},{t.get('cache_n', '')},{t['prompt_per_second']:.1f},{t['predicted_per_second']:.2f},{mem():.1f}"
    print(row); open(csv, 'a').write(row + '\n')
EOF
nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader
