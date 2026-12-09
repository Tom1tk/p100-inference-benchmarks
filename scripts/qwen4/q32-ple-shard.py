#!/usr/bin/env python3
# Q32 (2026-12-09): llama-quantize dequantises a tensor fully to f32 before requantising it, so the 20.5B-param PLE
# table (82 GB as f32) can't be requantised here. Build a stand-in for the Q8_0 split's shard 2 (PLE only) carrying
# production's Q5_0 PLE, with shard 2's split KVs, so the quantizer copies it as-is (same type -> no requant, mmap).
# usage: q32-ple-shard.py <q8 shard2> <production gguf with Q5_0 PLE> <out>
import sys
sys.path.insert(0, '/root/wisp-v552/gguf-py')
from gguf import GGUFReader, GGUFWriter, GGUFValueType

shard2, prod, out = sys.argv[1:4]
s2, p = GGUFReader(shard2), GGUFReader(prod)
src = next(t for t in p.tensors if t.name == 'per_layer_token_embd.weight')
ref = next(t for t in s2.tensors if t.name == 'per_layer_token_embd.weight')
assert list(src.shape) == list(ref.shape), (src.shape, ref.shape)
print('PLE', src.tensor_type.name, list(src.shape), src.n_bytes)

w = GGUFWriter(out, arch=s2.fields['general.architecture'].contents() if 'general.architecture' in s2.fields else 'qwen4exp')
for k, f in s2.fields.items():
    if k.startswith('GGUF.') or k == 'general.architecture':
        continue
    w.add_key_value(k, f.contents(), f.types[0], f.types[-1] if f.types[0] == GGUFValueType.ARRAY else None)
w.add_tensor(src.name, src.data, raw_shape=src.data.shape, raw_dtype=src.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(progress=True); w.close()

o = GGUFReader(out)
t = o.tensors[0]
assert (t.name, t.tensor_type, list(t.shape), t.n_bytes) == (src.name, src.tensor_type, list(src.shape), src.n_bytes)
print('ok', {k: o.fields[k].contents() for k in o.fields if k.startswith('split')})
