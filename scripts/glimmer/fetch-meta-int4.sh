#!/bin/bash
# Glimmer: fetch Meta's INT4-Q4_K GGUF, its DFlash drafter and its mmproj (~19.2 GB) to /root/glimmer/meta-int4.
# Same pattern as q34-fetch-bf16-ple.sh: single stream, 10 MB/s cap (user, 2026-12-13), HTTP/1.1 resume, sha256 check.
API=https://huggingface.co/api/models/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main
REPO=https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main
DST=/root/glimmer/meta-int4; cd "$DST" || exit 1
curl -s "$API" > tree.json
python3 -I -c 'import json; [print(f["path"], (f.get("lfs") or {}).get("oid","-")) for f in json.load(open("tree.json")) if f["type"]=="file" and f["path"].endswith((".gguf",".md"))]' > files.txt
while read -r p oid; do
  for try in 1 2 3 4 5; do
    nice curl -sfL --http1.1 --limit-rate 10M -C - --retry 5 -o "$p" "$REPO/$p" && break
    echo "retry $try $p"; sleep 10
  done
  [ "$oid" = - ] || { [ "$(sha256sum "$p" | cut -d' ' -f1)" = "$oid" ] && echo "ok $p" || echo "SHA MISMATCH $p"; }
done < files.txt
du -sh "$DST"
