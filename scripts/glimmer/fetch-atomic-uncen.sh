#!/bin/bash
# Glimmer: fetch AtomicChat's Uncensored Q4_K_M GGUF (16.9 GB) + README to /root/glimmer/atomic-uncen.
# Same pattern as fetch-meta-int4.sh: single stream, 10 MB/s cap, HTTP/1.1 resume, sha256 check.
API=https://huggingface.co/api/models/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/tree/main
REPO=https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/resolve/main
DST=/root/glimmer/atomic-uncen; cd "$DST" || exit 1
curl -s "$API" > tree.json
python3 -I -c 'import json; [print(f["path"], (f.get("lfs") or {}).get("oid","-")) for f in json.load(open("tree.json")) if f["type"]=="file" and (f["path"].endswith("-Q4_K_M.gguf") or f["path"].endswith(".md"))]' > files.txt
while read -r p oid; do
  for try in 1 2 3 4 5; do
    nice curl -sfL --http1.1 --limit-rate 10M -C - --retry 5 -o "$p" "$REPO/$p" && break
    echo "retry $try $p"; sleep 10
  done
  [ "$oid" = - ] || { [ "$(sha256sum "$p" | cut -d' ' -f1)" = "$oid" ] && echo "ok $p" || echo "SHA MISMATCH $p"; }
done < files.txt
du -sh "$DST"
