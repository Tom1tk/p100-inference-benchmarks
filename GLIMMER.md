# Muse Glimmer 1.5 30B

## Summary

**What this is.** A model track (user call, 2026-12-18): Meta's Muse Glimmer 1.5 30B on the P100 pair. Qwen4 inference
was halted for it and **resumed 2026-12-19** (`qwen4-atomic-vision` started by hand, config unchanged, still disabled at boot).

**Status: closed 2026-12-19, not adopted.** Uncensored Q4_K_M was hosted briefly on request, then swapped back; Glimmer works on the rig (Meta INT4, tensor split) at **22.4 t/s decode at
16k and 21.4 t/s at 96k**, but Qwen4-35B-A3B does 72.2 / 55.3. **User rule (2026-12-19): a model replaces Qwen4 only
if it is uncensored and faster.** Meta's INT4 is neither (stock alignment, ~2.6x slower decode). The AtomicChat
Uncensored GGUFs (not yet published) would be the same dense 30B, so the same speed class; even a Q3 can't close a
2.6x gap. Re-open only for a build that is both uncensored and faster than Qwen4 at 96k.

### Uncensored Q4_K_M: web bench and service (2026-12-19)

The user asked to host the AtomicChat Uncensored build and run the web bench on it, knowing it can't beat Qwen4 on speed.
`Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf` (16.94 GB, sha256 ok) is in `/root/glimmer/atomic-uncen/`
(`scripts/glimmer/fetch-atomic-uncen.sh`).

**Web bench `p5-glimmer-uncen`** (`results/web/p5-glimmer-uncen.json`, site live on :4005): `GGML_CUDA_ALLREDUCE=internal
CTX=131072 ./scripts/run-web-bench.sh glimmer <gguf> tensor p5-glimmer-uncen 5 --load-mode none --fit off -ub 1024 -b 2048
-kvu -np 1 --cache-ram 4096 --temp 1.0 --top-p 0.95 --top-k 64`.

| | Glimmer Uncensored Q4_K_M | Qwen4 AtomicChat AD-Q4_K_M (Q23) |
|---|---:|---:|
| Outcome | **3/3 stages, ok** | 3/3, ok |
| End to end | 1588 s | **799 s** |
| Stages 1 / 2 / 3 | 431 / 759 / 384 s | 97 / 223 / 97 s |
| Requests / generated tokens | 33 / 29,900 | 25 / 24,148 |
| Decode, average | 21.2 t/s | 62.0 t/s |
| Prefill, average (small uncached tails) | 146 t/s | — |
| Cache hit rate | 96.2 % | 97.8 % |
| Load | 10 s (weights in page cache) | 378 s |
| Peak temperature | 70 °C | 57 °C |

- Meta's "~3x fewer tokens per task" did not show up on this task: Glimmer generated **24 % more** tokens than Qwen4, so
  the 2.9x decode gap passed straight through (~2x slower end to end, task time only).
- User play-test: works, but **the Qwen4 site is better**, and the 2x task time is the deciding factor (user, 2026-12-19).

**Service:** `glimmer-uncen-serve.service` (`scripts/glimmer/glimmer-uncen-serve.service`, installed in
`/etc/systemd/system`) served the uncensored Q4_K_M on 0.0.0.0:8080, `-sm tensor`, 128k, text only, Meta's sampling,
`--cache-ram 4096`, MemoryMax 40G. `Conflicts=` both Qwen4 units. **Stopped and disabled 2026-12-19** after the play-test; unit and weights kept, not deleted. It was
started by hand earlier that day (smoke test 391 at 21.7 t/s). To host it again: check `/slots`, then
`systemctl start glimmer-uncen-serve` (stops Qwen4 via the conflict). Back to Qwen4: `systemctl start qwen4-atomic-vision` (stops Glimmer via the conflict; check `/slots` first).

Vision: not enabled. Meta's mmproj (1.7 GB, on disk) is the first thing to try; AtomicChat's F16 mmproj gives garbage
on CUDA per their card (BF16, or F16 with `--no-mmproj-offload`). Awaiting the user's go-ahead.

### Results (2026-12-18/19, 200 W cap, both cards, c 131072, `-fa on -ub 1024 -b 2048 -kvu`)

| Run | Config | Depth | Prefill t/s | Decode t/s | VRAM per card | Peak | Verdict |
|---|---|---:|---:|---:|---|---:|---|
| GL1 | `-sm layer` | 16k | 301.5 | 14.00 | 9.9 / 10.2 GB | 66 °C | works |
| GL2 | `-sm tensor`, NCCL | — | — | — | — | — | NCCL crash |
| **GL2b** | **`-sm tensor`, `GGML_CUDA_ALLREDUCE=internal`** | 16k | **345.9** | **22.43** | 9.0 / 9.0 GB | 66 °C | **best, +60 % vs layer** |
| GL3 | tensor + DFlash-2 drafter | — | — | — | — | — | meta-backend assert |
| GL4 / 4b | layer + drafter (± `-devd CUDA0`) | — | — | — | — | — | CUDA OOM card 1 |
| GL4c | layer + drafter, `-devd CUDA0 -ts 60,40` | 16k | 218.3 | 4.12 | 14.8 / 14.9 GB | 65 °C | 3.4x slower, parked |
| **GL5** | **tensor, internal allreduce** | 96k | **270.7** | **21.38** | 9.0 / 9.0 GB | 70 °C | -4.5 % vs 16k |

Decode is the mean of 3 reps (spread ≤ 0.03 t/s); prefill is the cold rep. Every run's smoke test answered
correctly (391, Canberra) with ~1.3-1.7k reasoning chars at default reasoning effort.

Against Qwen4-35B-A3B on this rig (QWEN4.md, AtomicChat 1.8 edit + MTP): decode 72.2 / 55.3 t/s at 16k / 96k vs
22.4 / 21.4, prefill ~3.8x slower at 96k. Meta's claimed ~3x fewer tokens per task (AA) would only partly offset that,
and the real-task web bench was not run (rule zero: it could not change the outcome under the user's faster+uncensored rule).

### What was learned (carries over to any future model on this engine)

- **Mainline `af0cdb0` needs two local patches on sm_60** (`scripts/glimmer/p100-local-patches.diff`, applied
  uncommitted in `/root/glimmer-llama.cpp`):
  1. `ggml-cuda/internal-ops.cu`: `immintrin.h` -> `xmmintrin.h`. nvcc 12.0 + gcc 12 fail on the AMX intrinsics.
  2. `ggml-cuda/norm.cu`: `__launch_bounds__(block_size)` on `rms_norm_f32`. Without it the fused RMS-norm's
     1024-thread launch needs more registers than sm_60 has (`too many resources requested for launch` at first compute).
- **`-sm tensor` needs `GGML_CUDA_ALLREDUCE=internal`.** The default NCCL 2.18.3 allreduce fails with
  `CUDA driver is a stub library` (no stub library is installed). ggml's internal allreduce also fails to init here
  and falls back to the meta-backend butterfly, which works and is what produced the numbers above.
- **Tensor split beat layer split by 60 % on a dense model** (22.4 vs 14.0), with less VRAM per card.
- **DFlash-2 is a loss on Pascal.** Under `-sm tensor` it asserts (`ggml-backend-meta.cpp:587`, per-row op on a
  row-split tensor during target-feature extraction). Under `-sm layer` the 16-token verify batch takes the cuBLAS
  f16-dequant path (sm_60 has no dp4a, so no MMQ), needs GBs of scratch on the card holding the 202k-vocab output
  head (OOM until `-ts 60,40`), and costs far more than it saves: 4.1 t/s at 20-27 % acceptance (mean accepted
  length ~4 of 16). Smaller `--spec-draft-n-max` was not tried (parked, rule zero).
- Long context is cheap: KV is ~13 KB/token (13 global layers x 2 KV heads); 128k used ~1.8 GB in total.

### Files

- Weights: `/root/glimmer/meta-int4/` (INT4-Q4_K 15.7 GB, dflash drafter 1.9 GB, mmproj 1.7 GB; sha256 verified,
  `fetch.log`). Kept for now; ~19 GB that can be deleted on request.
- Engine: `/root/glimmer-llama.cpp` (worktree of `/root/mainline-llama.cpp`, `af0cdb0`, `build-p100`).
- Driver: `scripts/glimmer/run-gl.sh`; results `results/gl-*.csv`; logs `logs/glimmer*`.

## The model

From Meta's `config.json` (revision 4bc2b40) and llama.cpp `src/models/muse-glimmer.cpp`:

| | |
|---|---|
| Type | **Dense** 30B (no MoE), text + image + video |
| Layers | 52; hidden 6656, FFN 19968, 32 Q heads / **2 KV heads**, head_dim 128 |
| Attention | 13 global layers (every 4th: 3, 7, ... 51) + 39 sliding-window layers (window 2048); sigmoid output gate |
| Context | 1,048,576 trained positions |
| Vocab | 202,048; final logit softcap 20 |
| Extras | none of Qwen4's engram/PLE; Meta ships a separate DFlash drafter (1.9 GB) for its INT4 GGUF |

What this means here:
- **Decode will be bandwidth-bound and much slower than Qwen4-35B-A3B.** Every token reads all ~17 GB of a Q4_K_M,
  where Qwen4 reads ~3B active. Rough ceiling at 732 GB/s per card is low tens of t/s. To be measured.
- **KV is tiny.** Only 13 layers hold full-context KV, at 2 heads: about 13 KB/token at f16, so 128k context is ~1.7 GB
  (plus a fixed 2048-token window on the SWA layers). Long context is cheap in VRAM.

## Why it's worth a look (Meta's numbers, xhigh)

| | Glimmer 1.5 | Qwen4-35B-A3B |
|---|---:|---:|
| Artificial Analysis Intelligence Index v5.0.2 | **34** | 25 |
| Output tokens per task (AA) | **66.2K** | 205.1K |
| DeepSWE v1.1 | **74.1** | 63.0 |
| AutomationBench | **65.0** | 57.9 |

About a third of the tokens per task, so a slower decode doesn't mean slower end-to-end answers. Meta's INT4 is
quantisation-aware-distilled from BF16 (Meta: ~2.0 % average accuracy loss for INT4, 1.3 % for NVFP4); W4A16 on hardware
without INT8 activation support, which is our case.

## Releases

| Repo | Contents | Notes |
|---|---|---|
| [AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) | **no GGUFs yet** (README + LICENSE, "in preparation", 2026-12-18) | the wanted build; no KLD or refusal numbers yet |
| [AtomicChat/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF) | Q3_K_M 13.68, Q4_K_M 16.94, Q5_K_M 19.81, Q6_K 22.87, Q8_0 29.61 GB; mmproj BF16/F16 3.85 GB | stock weights, no imatrix |
| [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | INT4-Q4_K 15.69 GB, dflash drafter 1.88 GB, mmproj 1.66 GB | Meta's low-precision-trained INT4 checkpoint |

AtomicChat stock ladder (vs BF16 GGUF, 16 x 2048 tokens of their neutral set, H100, their numbers):

| GGUF | GB | Top-1 | Mean KLD | PPL ratio |
|---|---:|---:|---:|---:|
| Q8_0 | 29.61 | 99.359 % | 0.00046 | 1.0012 |
| Q6_K | 22.87 | 98.705 % | 0.00181 | 1.0013 |
| Q5_K_M | 19.81 | 97.440 % | 0.00491 | 1.0041 |
| Q4_K_M | 16.94 | 95.534 % | 0.01728 | 1.0114 |
| Q3_K_M | 13.68 | 91.612 % | 0.05795 | 1.0502 |

## Engine

AtomicChat tested mainline llama.cpp `af0cdb0a1e50` (2026-12-18). Built the same commit as a worktree of
`/root/mainline-llama.cpp` at `/root/glimmer-llama.cpp`, `build-p100` (CUDA, sm_60, Release, -j4).

- Text support (`muse-glimmer` arch) and vision (PR #35153, merged 2026-12-18) are in that commit.
- PR #35154 (`--cache-type-k-swa/-v-swa`, separate KV types for SWA layers) is still open; only needed for Meta's
  4-bit-KV recipe.
- Mainline has `--spec-type draft-dflash` and `draft-dflash2`. Meta's README calls its drafter **DFlash-2** (~2.8B,
  5 layers, W4A16 INT4), which is in scope here (DFlash v1 is excluded). Its getting-started command uses
  `--spec-type draft-dflash`; which type mainline wants for this file needs checking on load.

Local patches needed on the P100 (uncommitted in the worktree):

- `ggml-cuda/internal-ops.cu`: `immintrin.h` → `xmmintrin.h` (nvcc 12.0 + gcc 12 AMX intrinsics build error).
- `ggml-cuda/norm.cu`: `__launch_bounds__(block_size)` on `rms_norm_f32`. Without it the fused RMS-norm kernel's
  1024-thread launch needs more registers than sm_60 has: `too many resources requested for launch` at first compute.
- `-sm tensor`: the default NCCL allreduce (NCCL 2.18.3) dies with `CUDA driver is a stub library` (no stub is installed);
  `GGML_CUDA_ALLREDUCE=internal` avoids it (internal init also fails on this rig and falls back to the meta-backend
  butterfly allreduce, which works).

Upstream recommended run (AtomicChat):

```
llama-server -m Muse-Glimmer-1.5-30B-Q4_K_M.gguf --jinja -ngl 99 -c 8192 -np 1 -fa on
```

Meta's sampling: temperature 1.0, top_p 0.95, top_k 64; `reasoning_effort` low/medium/high/xhigh (default xhigh).

## Log

- 2026-12-18: track opened. Qwen4 service stopped (idle). Engine build started. Uncensored GGUFs not yet published;
  user chose Meta INT4 + DFlash-2 drafter for now.
- 2026-12-18 GL1/GL2 (first try): both aborted at first compute, `too many resources requested for launch` in fused
  `rms_norm_mul_f32`. Fixed with the `__launch_bounds__` patch above.
- 2026-12-18 GL1 `-sm layer`, c 131072, 16k prompt (`results/gl-gl1-layer.csv`): prefill 301.5 t/s cold, decode
  14.00/14.00/14.01 t/s, VRAM 9.9 + 10.2 GB, peak 66 °C, anon 3.0 GB. Smoke answers coherent (391, Canberra).
  Bandwidth-bound as expected (~16 GB of weights per token).
- 2026-12-18 GL2 `-sm tensor`: NCCL allreduce crash (`CUDA driver is a stub library`); rerun with
  `GGML_CUDA_ALLREDUCE=internal`.
- 2026-12-18 GL2b `-sm tensor`, `GGML_CUDA_ALLREDUCE=internal` (fell back to butterfly), same settings
  (`results/gl-gl2-tensor-int.csv`): prefill 345.9 t/s, decode 22.42/22.45/22.43 t/s (**+60 % vs layer**), VRAM
  9.0 + 9.0 GB, peak 66 °C, anon 2.1 GB. Smoke coherent. Tensor split wins.
- 2026-12-18 GL3 `-sm tensor` + Meta DFlash-2 drafter (`--spec-type draft-dflash --spec-draft-n-max 15 -ngld 999`):
  drafter loads (block_size 16, n_extract 5) then aborts at the first target ubatch:
  `ggml-backend-meta.cpp:587 GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0)` (DFlash target-feature
  extraction hits a per-row op on a row-split tensor). Mainline limitation; DFlash + tensor split not usable at
  `af0cdb0`. Next: drafter on `-sm layer` (needs ≥1.6× over 14.0 to beat tensor's 22.4).
- 2026-12-18 GL4 `-sm layer` + drafter: loads (11.3 + 11.8 GB), then CUDA OOM on card 1 at the first generation in
  `ggml_cuda_mul_mat_cublas` (VMM pool). sm_60 has no dp4a, so batched quantized matmuls dequantize to f16 for cuBLAS;
  the 16-token verify batch through the 202k-vocab output head needs GBs of scratch.
- 2026-12-18 GL4b + `-devd CUDA0` (drafter on card 0): same OOM on card 1 (target verify graph).
- 2026-12-19 GL4c + `-devd CUDA0 -ts 60,40` (`results/gl-gl4c-layer-dflash-ts60.csv`): runs, smoke coherent, but
  **decode 4.12/3.98/4.15 t/s vs 14.0 without the drafter** (prefill 218 vs 301). Acceptance 20-27 %, mean
  accepted length ~4 of 16. The batch-16 verify takes the cuBLAS dequant path on Pascal and costs far more than
  the tokens it saves. VRAM 14.8 + 14.9 GB.
  **Parked (rule zero):** a smaller `--spec-draft-n-max` (≤ 7, staying on MMVQ) can't plausibly beat tensor's
  22.4 with ~21 % acceptance on layer split, and tensor + DFlash is blocked by the GL3 assert. Re-open only if
  mainline fixes DFlash under `-sm tensor`.
- 2026-12-19 GL5 `-sm tensor` (`GGML_CUDA_ALLREDUCE=internal`), c 131072, 96k prompt (`results/gl-gl5-tensor-96k.csv`):
  prefill 270.7 t/s cold (96097 tok, ~6 min), decode 21.32/21.39/21.43 t/s (-4.5 % vs 16k), VRAM 9.0 + 9.0 GB,
  peak 70 °C, anon 2.1 GB. Smoke coherent. ~6.5 GB free per card: room for the mmproj and more context.

Serve command used for GL5 (never installed as a service; Glimmer closed 2026-12-19):

```
GGML_CUDA_ALLREDUCE=internal CUDA_DEVICE_ORDER=PCI_BUS_ID /root/glimmer-llama.cpp/build-p100/bin/llama-server \
  -m /root/glimmer/meta-int4/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --load-mode none --fit off -sm tensor -ngl 999 \
  -fa on -ub 1024 -b 2048 --jinja -c 131072 -kvu --cache-ram 1024 -np 1 \
  --temp 1.0 --top-p 0.95 --top-k 64
```
- 2026-12-19: **closed, not adopted.** User: switch back to Qwen4; replace it only with an uncensored model that is
  also faster. Glimmer (Meta INT4) is neither. `qwen4-atomic-vision` restarted by hand.
- 2026-12-19: user asked to host the AtomicChat Uncensored GGUF and web-bench it. Q4_K_M fetched; web bench
  `p5-glimmer-uncen` 1588 s, 3/3 ok (Qwen4 Q23: 799 s). `glimmer-uncen-serve` now serving on :8080 (by hand, disabled at
  boot); `qwen4-atomic-vision` stopped.
- 2026-12-19: user play-tested :4005: works, Qwen4's site is better and the time gap decides it. Swapped back:
  `glimmer-uncen-serve` stopped + disabled (kept), `qwen4-atomic-vision` started by hand (smoke 391, 65.4 t/s).
