# Muse Glimmer 1.5 30B

## Summary

**What this is.** A new model track (user call, 2026-12-18): try Meta's Muse Glimmer 1.5 30B on the P100 pair. Qwen4
inference halted the same day (`qwen4-atomic-vision` stopped by hand; nothing changed in its config). Wanted build: the
AtomicChat Uncensored edit.

**Status:** setup. Engine building at `af0cdb0`; downloading Meta's INT4 GGUF + DFlash-2 drafter (user pick while the
uncensored GGUFs are pending) to `/root/glimmer/meta-int4` via `scripts/glimmer/fetch-meta-int4.sh`.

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

Upstream recommended run (AtomicChat):

```
llama-server -m Muse-Glimmer-1.5-30B-Q4_K_M.gguf --jinja -ngl 99 -c 8192 -np 1 -fa on
```

Meta's sampling: temperature 1.0, top_p 0.95, top_k 64; `reasoning_effort` low/medium/high/xhigh (default xhigh).

## Log

- 2026-12-18: track opened. Qwen4 service stopped (idle). Engine build started. Uncensored GGUFs not yet published;
  user chose Meta INT4 + DFlash-2 drafter for now.
