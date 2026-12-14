#!/usr/bin/env python3
# Q34 (2026-12-14): split production AD-Q4_K_M (single file, sha 3081f7) into an engram-free base plus its Q5_0 engram,
# so every Q34 arm loads the same way: base + --ple <engram>. All KVs are copied as-is; tensors are copied byte for byte.
# usage: q34-split-prod.py <production gguf> <out base> <out q5_0 engram> <a ple-only gguf from the converter, for its KVs>
import sys
sys.path.insert(0, '/root/wisp-v552/gguf-py')
from gguf import GGUFReader, GGUFWriter, GGUFValueType

PLE = 'per_layer_token_embd.weight'
prod, out_base, out_ple, ref_ple = sys.argv[1:5]
p, r = GGUFReader(prod), GGUFReader(ref_ple)
arch = p.fields['general.architecture'].contents()

def copy_kvs(w, src):
    for k, f in src.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture':
            continue
        w.add_key_value(k, f.contents(), f.types[0], f.types[-1] if f.types[0] == GGUFValueType.ARRAY else None)

def write(path, src_kv, tensors):
    w = GGUFWriter(path, arch=arch)
    copy_kvs(w, src_kv)
    for t in tensors:
        w.add_tensor(t.name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(progress=True); w.close()

ple = [t for t in p.tensors if t.name == PLE]
rest = [t for t in p.tensors if t.name != PLE]
assert len(ple) == 1 and list(ple[0].shape) == list(next(t for t in r.tensors if t.name == PLE).shape)
print('PLE', ple[0].tensor_type.name, list(ple[0].shape), 'base tensors', len(rest))
write(out_ple, r, ple)      # engram file: converter's ple-only KVs + production's Q5_0 bytes
write(out_base, p, rest)    # base: every production KV, every tensor but the engram

# verify: the two outputs together hold exactly production's tensors, byte for byte
o = {t.name: t for f in (out_base, out_ple) for t in GGUFReader(f).tensors}
assert set(o) == {t.name for t in p.tensors}
for t in p.tensors:
    u = o[t.name]
    assert (u.tensor_type, list(u.shape)) == (t.tensor_type, list(t.shape)), t.name
    assert (u.data == t.data).all(), t.name
print('ok: base + engram == production,', len(o), 'tensors byte-identical')
