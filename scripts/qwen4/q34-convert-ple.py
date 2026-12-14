#!/usr/bin/env python3
# Q34 (2026-12-14): run wisp's convert_hf_to_gguf.py --ple-only on a partial checkout (only safetensors shards 1-11 and 33).
# The converter indexes every tensor in the present shards and then fails on merged pairs whose other half is in an
# absent shard. This wrapper keeps only the ple_embedding tensors after indexing; the converter is otherwise unchanged.
import sys
sys.path.insert(0, '/root/wisp-v552')
import convert_hf_to_gguf as c
from conversion.base import ModelBase

_orig = ModelBase.index_tensors
def _ple_only(self, *a, **k):
    t = _orig(self, *a, **k)
    keep = {n: g for n, g in t.items() if 'ple_embedding' in n}
    print(f'q34: kept {len(keep)} of {len(t)} tensors', file=sys.stderr)
    return keep
ModelBase.index_tensors = _ple_only
c.main()
