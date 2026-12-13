#!/bin/bash
# Q34: fetch only what convert_hf_to_gguf.py --ple-only needs from the AtomicChat 1.8 BF16 safetensors:
# small config/tokenizer files, n-gram shards 1-11 and shard 33 (ngram_heads_* constants). ~43.5 GB to /root/qwen4/atomic/bf16-ple.
# Capped at 10 MB/s (user, 2026-12-13). Resumes with HTTP/1.1 (HTTP/2 died with curl 92 on the Q32 fetch) and checks every LFS file against the HF sha256.
REPO=https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/bf16
DST=/root/qwen4/atomic/bf16-ple; cd "$DST" || exit 1
curl -s "https://huggingface.co/api/models/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/main/bf16?recursive=1" > tree.json
python3 -I - > files.txt <<'PY'
import json
for f in json.load(open('tree.json')):
    if f['type'] != 'file': continue
    p = f['path'][len('bf16/'):]
    want = not p.endswith('.safetensors') or any(p == f'model-{i:05d}-of-00033.safetensors' for i in [*range(1, 12), 33])
    if want: print(p, (f.get('lfs') or {}).get('oid', '-'))
PY
while read -r p oid; do
  mkdir -p "$(dirname "$p")"
  for try in 1 2 3 4 5; do
    nice curl -sfL --http1.1 --limit-rate 10M -C - --retry 5 -o "$p" "$REPO/$p" && break
    echo "retry $try $p"; sleep 10
  done
  [ "$oid" = - ] || { [ "$(sha256sum "$p" | cut -d' ' -f1)" = "$oid" ] && echo "ok $p" || echo "SHA MISMATCH $p"; }
done < files.txt
du -sh "$DST"
