# Qwen4-35B-A3B

## Summary

**What this is.** A track beside the Qwen3.8-27B objective and the Gemma 4 track (user call, 2026-12-04): serve the
Qwen4-35B-A3B MoE over both P100s with the fastest command that holds quality. Since Q21 the model is the AtomicChat
Uncensored edit (scale 1.8; user call 2026-12-09: stay on 1.8 until further notice).

**Inference engine:** [wispoffates/llama.cpp](https://github.com/wispoffates/llama.cpp) tag `p100-series-v5.52`
(02a6b0d04), built at `/root/wisp-v552/build-p100` (Q28). v5.51 at `/root/wisp-llama.cpp-p100` is the rollback.
Tensor split with the fork's in-kernel P2P AllReduce, no MTP.

**Current serve config** (`qwen4-atomic-vision.service`, enabled at boot, :8080):

```
GGML_CUDA_P2P=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
/root/wisp-v552/build-p100/bin/llama-server \
  -m /root/qwen4/atomic/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-no-ple.gguf \
  --ple /root/qwen4/atomic/Qwen4-35B-A3B-Uncensored-AD-ple-Q8_0.gguf \
  -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off --fit off \
  -sm tensor -ngl 999 -fa on -ub 1024 -b 2048 \
  -c 131072 -kvu -np 1 -ctxcp 4 -sps 0.9 --cache-ram 8192 \
  --mmproj /root/qwen4/atomic/mmproj-Qwen4-35B-A3B-F16.gguf \
  --jinja --host 0.0.0.0 --port 8080
```

- systemd: `MemoryMax=40G` (Q8_0 engram since 2026-12-14, Q34; container 64 GB, user budget ~44 GB of the host's 88), `MemorySwapMax=0`, `Restart=on-failure`. f16 KV (quantised KV rejected, Q26/Q26b).
- `qwen4-atomic-serve.service` (text only, `-c 204800`, Q24) is the disabled alternative; the two conflict.
**Headline numbers** (this command, 200 W):

| | Value | Source |
|---|---|---|
| Decode at 16k / 96k context | **72.2 / 55.3 t/s** | Q28 (bench) |
| Prefill at 16k / 96k | **1,133 / 1,062 t/s** | Q28 (bench) |
| Decode by depth, real opencode use: 0-20k / 40-60k / 80-113k | 66.2 / 61.3 / 55.3 t/s (median) | hosting notes (v5.51, before Q28's +6 %) |
| Prompt-cache hit rate, real use | **92.6 %**; median request prefills ~570 new tokens on a 64k context | hosting notes |
| Full re-prefill on a cache miss | ~70 s at 20-78k tokens | hosting notes |
| MTP | **off**: costs this fork 10-18 % (Q17b); v5.52 MTP at best break-even (Q29 parked) | Q17b, Q29 |
| Quality: fork vs stock mainline | KLD 0.0099, same top token 96.8 % (gate 0.018) | Q18 |
| Opencode web bench (3 stages) | 799 s, 3/3, 62.0 t/s average decode, 97.8 % cache hits | Q23 |
| Max context | 128k with vision (card 0 has ~410 MiB left); 200k text only | Q25, Q24 |
| VRAM after a 96k fill, card 0 / 1 | 15.6 / 14.4 GB | Q28 |
| Host RAM (anon + shmem) | ~24.0 GB at 16k, ~25.1 GB at 96k with the Q8_0 engram (+8 GB host prompt cache in use), against a 40 GB cap | Q34 |
| Engram | Q8_0 (KLD 0.0098 vs a BF16 engram; Q5_0 was 0.0139); no speed cost | Q34 |
| Peak temperature | ~65 °C | Q25, Q31 |

**Open items:**
- Q34 done (2026-12-14): engram precision. Q5_0 → BF16 is a real but small gap (KLD 0.014, same top 98.0 %, PPL unchanged); Q8_0 closes 30 % of it (0.0098). No speed cost. ADOPTED (user, 2026-12-14): Q8_0 engram, `MemoryMax=40G`.
- Q32 done (rejected): Q4_0 routed experts give flat decode, +3 % prefill, −1.1 GB VRAM per card, KLD 0.041. Files deleted 2026-12-10.
- RAM upgrade done 2026-12-12 (Q33): `--cache-ram 8192`, `MemoryMax=32G`. Not yet re-measured: real-use cache hit rate and the 96k depth arm under the new cap.
- 220 W, after the user's plug-meter check.
- Watch upstream #28734 / ik_llama #2738 / 2x4ever #8 (sparse QSA), the only lever on depth decay.

**Drivers** (stop the service first, see README quick start):
- Depth A/B on the serve command: `BIN=/root/wisp-v552/build-p100/bin/llama-server TAG=<label> ./scripts/qwen4/run-q28-v552.sh`
  (`M` = model, `EXTRA` = extra flags).
- KLD vs the production Q4_K_M, then the speed arm, for a candidate quant:
  `CAND=<gguf> Q=<qNN> LABEL=<label> ./scripts/qwen4/run-q31-iq3s.sh`.
- Live service analytics: `scripts/qwen4/serve-stats.py` writes `logs/qwen4/serve-samples.csv`.

## Rules for this track

Runs are numbered **Q1, Q2, ...** so they never collide with the H-series or G-series. The standing rules all apply:
rule zero, 200 W cap, 80 °C abort, at least 3 reps per arm, one lever per run. Specific to this track:
- **No disk placement** (user, 2026-12-04). The drives are slow HDDs. No `--lazy-mode on/auto`, no mmap page cache
  that can fall back to disk mid-run. Weights and the engram go in VRAM or pinned RAM: `--load-mode none --lazy-mode off`.
- **RAM ceiling for model loads: 18 GB, anon + shmem** (the pinned engram shows as shmem). Watchdogs kill at 17.5 GB.
  History: 14 GB through Q14b, 16 GB from Q15 (2026-12-05), 18 GB from Q21 (2026-12-07); 20 GB tried and reverted
  on 2026-12-08 (host swapped).
- `gemma-chat.service` was stopped and disabled to free both cards (2026-12-04).

## Journal

Oldest first. Each entry is as written at the time; later entries supersede earlier ones.

### Model and files (2026-12-04)

*Unsloth files below were deleted on 2026-12-09 (see Housekeeping); production moved to AtomicChat in Q21.*

**Architecture:**
- 40 layers in 10 blocks: 3 Gated DeltaNet layers plus 1 Qwen Sparse Attention (QSA) layer with an indexer. The
  GGUF arch is `qwen4exp`.
- MoE: 256 experts, 8 routed plus 1 shared, about 3B active. Hidden size 2048, vocab 248,320.
- **Engram:** `per_layer_token_embd`, an n-gram embedding table of 20B params. It is a single 11.5 GB tensor at
  IQ4_NL.
- MTP head built into each GGUF: `--spec-type draft-mtp`, no `-md`.

All files live in `/root/qwen4/` (from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF),
sha256-verified against the HF API):

| File | Size | Note |
|---|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24.7 GB | Core weights. Types by bytes: Q5_K 38%, Q4_K 29%, Q6_K 23%, Q8_0 7.5% |
| `Qwen4-35B-A3B-engram-IQ4_NL-00002-of-00002.gguf` | 11.5 GB | The engram. Identical to the UD-Q4_K_XL shard 2 |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | symlink | Points at the engram, so the fork (no `--ple`) finds it as split 2 |

**Downloads:** `hf download` with several globs stalled, so I used aria2c (`-x 16 -s 16 -c`).
**Deleted after testing:** UD-Q3_K_XL, UD-IQ4_XS and lmstudio Q4_K_M.

### Engram placement (2026-12-04)

**The engram can't go on the GPU.** It is one 11.5 GB tensor, which can't be split across two 16 GB cards next to the
core weights.

It stays in host RAM. On mainline, `--ple` places it on the CPU; on the fork, use `-ot per_layer_token_embd=CPU`.

**Disk is out.** With mmap or lazy loading, the engram was IO-bound: the server sat in D state at about 40 MB/s and
decode fell to 1-5 t/s. Pinned with `--load-mode none --lazy-mode off`, it costs about 12.3 GB of anon RAM and
nothing per token. It adds only 3 graph splits per token, since it is one row lookup per token.

### Research notes (2026-12-04)

- **2xP100, Qwen3.6-35B-A3B UD-Q4_K_XL, `-sm layer`: 91-95 t/s**
  ([Strata #3294](https://github.com/Niko1221/Strata/issues/3294)). That model has no engram or QSA indexer, so it
  runs fewer ops per token.
- **1xP100 Qwen4 on the junkgpulab base** ([bRadfordd](https://huggingface.co/bRadfordd/qwen4-35b-a3b-p100)):
  - 33 t/s with `--n-cpu-moe 12`.
  - `-ub 1024` gave a big prefill gain; we confirmed it (Q7).
  - It reported flash attention as a decode disaster and MTP as -44%. Both are contradicted here (Q8, Q5, Q11b).
- **7900 XTX on mainline: Qwen4 about 35 t/s, against 50-60 for the 27B**
  ([HN](https://news.ycombinator.com/item?id=50755448)). Same pattern as ours.
- **Engram placement** (same HN thread): 79 vs 81 t/s with the table on disk vs in RAM, on NVMe. That doesn't apply
  to our HDDs (see above).
- **[freshie77](https://github.com/freshie77/p100-llama-cpp):** `-sm layer` beats `-sm tensor` on A3B (50 vs 21 t/s),
  and CUDA graphs measured -1.4% on the 27B.

### The junkgpulab fork (2026-12-04; superseded by wisp in Q17-Q20)

[junkgpulab/llama.cpp-p100](https://github.com/junkgpulab/llama.cpp-p100), branch `p100` at c89a8dc. It is upstream
6050b467c (2026-10-25) plus Kmic-68's sm_60 kernels: matvec, fold-GEMM prefill, Pascal flash attention, and
delta-net, recurrent and norm kernels. It already has the `qwen4exp` arch with QSA and the engram.

Clone at `/root/junk-llama.cpp-p100`, with push disabled. **Local changes:**
- `patches/junk-p100-qwen4-tokenizer.patch`: the 5-line `qwen4` pre-tokenizer entry copied from mainline
  (`LLAMA_VOCAB_PRE_TYPE_QWEN35`, `ignore_merges = true`). Without it, the fork can't read Qwen4's tokenizer type.
- Built with `-DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF`. The "latest" web UI it downloads doesn't match this
  older server, and the build fails.
- **No `--ple`:** the engram is found through the split-2 symlink and placed with `-ot per_layer_token_embd=CPU`.

**Gaps:**
- It is about 1,000 commits behind mainline, so later Qwen4 fixes may be missing.
- Upstream [#28734](https://github.com/ggml-org/llama.cpp/issues/28734): `qwen4exp` top-k attention ships as a dense
  mask, so decode slows linearly with context. Expect this to hurt at 100k.

**freshie77/p100-llama-cpp was considered:** a patch set from 2026-10-16. Its tree has almost none of the Qwen4 code
(7 matches for kpool/engram in `qwen4exp.cpp` against 85 in mainline), so it wasn't built.

### Q1-Q11b: first sweep (2026-12-04)

16k context, prompt `prompts/h11-depth-prompt.txt` (first 2,500 chars, 887 tokens), 200 tokens out, temp 0, thinking
off, both cards, `-sm layer` (default), 200 W. The first rep of each arm is a warm-up and is excluded. Driver:
`scripts/qwen4/run-arm.sh`. Logs: `logs/qwen4/<label>.*`.

Stock mainline is ggml-org a4e5552d, built `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60`.

| Run | Label | Build | Change | Prefill t/s | Decode t/s | Verdict |
|---|---|---|---|---|---|---|
| Q1 | `UD-Q3_K_XL-base-16k` | mainline | UD-Q3_K_XL | 466 | 43.7 | Same speed as Q4_K_XL. Engram on page cache, not pinned |
| Q2 | `UD-IQ4_XS-base-16k` | mainline | UD-IQ4_XS | 467 | 42.7 | Same. H53 already failed IQ4_XS on quality |
| Q3 | `UD-Q4_K_XL-pinned-16k` | mainline | UD-Q4_K_XL, engram pinned | 459 | 43.2 | **Baseline**. Kept for quality |
| Q4 | `lms-Q4_K_M-16k` | mainline | lmstudio Q4_K_M (only Q4_K and Q6_K on the GPU) | 437 | 43.1 | Refuted, see below |
| Q5 | `UD-Q4_K_XL-mtp2-16k` | mainline | MTP depth 2 | 440 | 56.8 | +31%, acceptance 0.70 |
| Q6 | `UD-Q4_K_XL-mtp3-16k` | mainline | MTP depth 3 | 440 | 48.4 | Worse, acceptance 0.49 |
| Q7 | `q4kxl-ub1024-16k` | mainline | `-ub 1024 -b 2048` | 547 | 43.2 | **Adopted**, +19% prefill |
| Q8 | `q4kxl-faoff-16k` | mainline | `-fa off` | 458 | 40.8 | Refuted, -5.5% decode |
| Q9 | `q4kxl-graphs-ub1024-16k` | mainline | CUDA graphs forced on (patch, since reverted) | 547 | 42.3 | Refuted, -2.1%. Matches H73 on the 27B |
| Q10 | `junk-ub1024-16k` | fork | junkgpulab fork, Q7 config | 602 | 49.2 | +14% decode, +10% prefill |
| Q11 | `main-ub1024-mtp2-16k` | mainline | Q7 plus MTP depth 2 | 514 | 58.2 | Control for Q11b, acceptance 0.74 |
| Q11b | `junk-ub1024-mtp2-16k` | fork | Q10 plus MTP depth 2 | 560 | **70.5** | **Adopted**, +21% over Q11, acceptance 0.74 |

**Q4, the homogeneous-quant theory (H62 analogue).** On the dense 27B, a plain Q4_K_M was 5-6.5% faster per step
than UD. On this MoE it is no faster.

The lmstudio file embeds a 14.1 GB Q5_0 engram, which would break the RAM ceiling. So the arm loaded our IQ4_NL engram
through `--ple`; mainline lets a one-tensor engram file replace the built-in table. RAM stayed at 12.3 GB, which
confirms the swap. No KLD check was run, because a quant with no speed gain can't win.

### Why the MoE is not 3-4x faster (2026-12-04)

**The 27B comparison has to be like for like:**

| | 27B dense | Qwen4-35B-A3B |
|---|---|---|
| Stock llama.cpp, no drafting | 28.7 t/s | 43.2 t/s |
| Best | 47.5 t/s (our fork plus drafter) | 70.5 t/s (junkgpulab fork plus MTP) |

**Decode profile (nsys).** One 300-token decode on mainline, Q3 config: `scripts/qwen4/profile-decode.sh`, summaries in
`logs/qwen4/p_*.csv`.
- **About 2,600 kernels per token, averaging 9.5 µs each.** 81% of them run under 10 µs. Each token runs routing over
  256 experts, delta-net, the QSA indexer and the engram, across 40 layers. On Pascal that per-kernel fixed cost
  dominates, not the weight bytes, which is why quant type made no difference in Q1-Q4.
- **Mainline turns CUDA graphs off below Volta** (`ggml-cuda.cu`, `ggml_cuda_graph_set_enabled`). In this run that was
  800k `cudaLaunchKernel` calls taking 4.5 s, plus about 40 `cudaStreamSynchronize` per token. Forcing graphs on did
  not help (Q9).
- **The largest single kernel is the Q6_K output head:** the 248k-row vocab projection, 0.42 GB, about 2.1 ms per
  token or 8% of the step.

### Q12: KLD gate for the fork (2026-12-05)

The reference is stock mainline running the same UD-Q4_K_XL weights at ub 512. Each arm is 8x512 tokens of
`prompts/h26-100k-prompt.txt`, the same as H30. Driver: `scripts/qwen4/run-q12-kld.sh`. Data: `results/q12-kld.csv`.
MTP plays no part here, because it can't change the target model's logits.

| Arm | Path exercised | Mean KLD | p99 | p99.9 | Same top | PPL ratio |
|---|---|---|---|---|---|---|
| `fork-ub512` | prefill (fold-GEMM, Pascal FA) | 0.0102 | 0.174 | 0.302 | 96.5% | 0.996 ± 0.004 |
| `fork-ub8` | decode (sm_60 matvec) | 0.0122 | 0.161 | 0.407 | 96.5% | 0.999 ± 0.004 |

**Pass.** Both arms are below the yardstick, which is H30 `q5-fp16`: 0.018 for fp16 arithmetic alone, accepted on the
27B. They are also far below the 27B quant step, 0.06. The mainline reference PPL is 2.254 ± 0.095. Peak temperature
was 55 °C.

### Q13: depth sweep (2026-12-05)

One load of the Q11b command at `-c 102400 --cache-ram 0`, then one request per depth with `cache_prompt` off. The
prompt is a prefix of `prompts/h26-100k-prompt.txt`, with 200 tokens out. Driver: `scripts/qwen4/run-q13-depth.sh`.
Data: `results/q13-depth.csv`. `--cache-ram 0` stops the host prompt cache (8 GB by default) from breaking the RAM
ceiling. Anon RAM stayed at 12.8 GB.

| Prompt tokens | Prefill t/s | Decode t/s | MTP acceptance | Peak °C |
|---|---|---|---|---|
| 887 (Q11b) | 560 | 70.5 | 0.74 | 54 |
| 16,129 | 608 | 53.5 | 0.60 | 57 |
| 33,358 | 581 | 46.8 | 0.58 | 60 |
| 65,235 | 498 | 40.7 | 0.69 | 62 |
| 96,247 | 437 | 33.4 | 0.69 | 64 |

- **Decode falls about 38% from 16k to 96k**, roughly linearly with depth. That fits the dense-mask QSA attention of
  upstream #28734. A real sparse top-k kernel would be the lever, if one lands.
- **Acceptance did not fall with depth**, so the decode drop comes from the target model's step, not from MTP.
- **Prefill falls 28% from 16k to 96k.** That is gentler than the 27B's 34% from 16k to 100k (H13), and starts about
  2x higher.
- **The output was coherent at every depth.** Each response is a proper three-bullet summary of the source files
  (`logs/qwen4/q13-depth-*.resp.json`).
- **VRAM:** card 1 reaches 15.4 of 16.3 GB, so there is no room for a bigger context or a larger `-ub`. KV q8_0 would
  free some, but it is a separate lever with a quality cost, and nothing needs it yet.

### Q14 and Q14b: prompt cache within the RAM ceiling (2026-12-05)

Q13 needed `--cache-ram 0`, because the host prompt cache (8 GB by default) can't fit next to the 11.5 GB engram.
That only disables parking a slot in host RAM.

**How reuse works without the RAM cache (H19 on the 27B):** the next turn in the same session reuses the KV still in
its slot, plus the GDN state checkpoints. The catch is that an unrelated request (opencode titles and the like) takes
over the slot, and the next turn then re-prefills from scratch. That costs 54 s at 31k and about 3.7 minutes at 96k.

**The fix:**
- A second slot, `-np 2 -kvu`. Both slots share the one 102,400-token KV pool, so unrelated requests land in slot 1
  and the session stays in VRAM. This costs no RAM.
- `-ctxcp 4` caps the checkpoints. Each one is about 0.14 GB of host RAM, per slot. The default of 32 would break the
  ceiling.

**The protocol** follows H19:
- A 31k-token system prompt, then multi-turn chat.
- Unrelated short requests in between.
- A final turn with `cache_prompt=false` as the cold control.

Drivers: `scripts/qwen4/run-q14-cache.sh` and `run-q14b-cache.sh`. Data: `results/q14-cache.csv` and
`results/q14b-cache.csv`.

| Step | Q14 (`-ctxcp 8`) re-prefilled / ms | Q14b (`-ctxcp 4 -sps 0.9`) re-prefilled / ms |
|---|---|---|
| turn 1 (cold) | 31,294 / 53,898 | 31,294 / 53,964 |
| turns 2-4 | 21-25 / 281-360 | 21-25 / 280-295 |
| unrelated request | 30 / 314, **went to slot 0** | 30 / 314, slot 1 |
| turn 5 | **31,605 / 54,198 (miss)** | 27 / 288 |
| turns 6-9, unrelated, turn 10 | – | 17-24 / 229-282 |
| control (`cache_prompt=false`) | 31,605 / 54,262 | 31,710 / 62,288 |
| anon RAM peak | 13.13 GB, still climbing | **12.96 GB, flat** |

- **Q14 failed on slot choice.** The 48-token haiku prompt matched slot 0 at a similarity of 0.467, from the shared
  chat-template tokens alone. That beat the default threshold of 0.1, so it took over the session's slot.
  **`-sps 0.9` fixes it:** real session turns score 0.999, and unrelated prompts fall through to LRU, which picks
  slot 1.
- **Turns after the first are 99.5% faster than the control.** About 0.28 s is a floor for restore and launch, the
  same as H19 found.
- **Known edge case: two unrelated requests in a row.** If they arrive with no session turn between them, LRU will
  pick slot 0 for the second one and evict the session. The real check is a Phase 5-style opencode session on this
  command, which also tests a second long session. Peak temperature was 62 °C.

### Q15: 2 GB host prompt cache (2026-12-05)

The user raised the RAM ceiling to 16 GB, and the watchdog now kills the server at 15.5 GB. Q15 is Q14b plus
`--cache-ram 2048`, a single lever. It tests the Q14b gap: two unrelated requests back to back, so LRU hands slot 0 to
the second one. Driver: `scripts/qwen4/run-q15-cache.sh`. Data: `results/q15-cache.csv`.

| Step | Re-prefilled | prompt_ms | Slot | Anon RAM |
|---|---|---|---|---|
| turn 1 (cold) | 31,294 | 53,967 | 0 | 12.77 GB |
| turns 2-3 | 23-25 | 288-294 | 0 | 12.85 GB |
| unrelated A | 30 | 275 | 1 | 14.01 GB (slot 0 saved to the cache) |
| unrelated B | 27 | 234 | **0 (session evicted)** | 14.08 GB |
| turn 4 | **21** | **284** | 1, restored from the cache | 13.20 GB |
| turn 5 | 27 | 294 | 1 | 13.22 GB |
| control (`cache_prompt=false`) | 31,611 | 54,009 | 1 | 13.21 GB |

- **Pass.** The session survives a double eviction. It is restored from host RAM in about 0.24 s and then
  re-prefills only the new turn.
- **Size:** a cached 31.5k-token session takes about 1.16 GB, around 37 KB per token including the GDN state. So 2048
  MiB holds one session of up to about 55k tokens; a longer session falls back to re-prefill after an eviction.
- **Why not a bigger cache:** the step to 2.5 GB would put the peak at about 15.4 GB, against the 15.5 GB watchdog,
  for not much gain. A 96k session would need about 3.5 GB, which doesn't fit under 16 GB in any case.
- Peak temperature was 60 °C.

### Status after Q15 (2026-12-05; superseded)

Best command at this point: the junkgpulab fork plus MTP on Unsloth UD-Q4_K_XL.

```
/root/junk-llama.cpp-p100/build-p100/bin/llama-server \
  -m /root/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ot per_layer_token_embd=CPU \
  --load-mode none --lazy-mode off -ngl 999 -fa on -ub 1024 -b 2048 \
  --spec-type draft-mtp --spec-draft-n-max 2 --jinja
```

**70.5 t/s decode and 560 t/s prefill at 16k**, versus 43.2 / 459 t/s on stock mainline. VRAM is 11.9 + 13.6 GB and
anon RAM 12.6 GB. That is about 48% faster than the 27B's best decode (47.5 t/s, fork plus drafter).

**Quality gate passed (Q12, 2026-12-05).** Against stock mainline, the fork's KLD is 0.010 on the prefill path and
0.012 on the decode path, under the 0.018 that fp16 arithmetic alone cost the 27B (H30). Perplexity is unchanged
within noise. Its greedy text still drifts from mainline after about 90 words, but that is ordinary fp16 reordering.

**Serve command for real work (Q15, 2026-12-05):** the command above plus
`-c 102400 -np 2 -kvu -ctxcp 4 -sps 0.9 --cache-ram 2048`. That needs the 16 GB RAM ceiling: RAM peaks at about
14.1 GB. Two unrelated requests back to back still push the session out of its slot, but it comes back from the RAM
cache in 0.28 s. The cache covers sessions up to about 55k tokens; a longer one re-prefills after an eviction. Without
the 16 GB ceiling, Q14b's version (`--cache-ram 0` in place of `--cache-ram 2048`) is the fallback. Prompt reuse keeps working inside the 14 GB RAM ceiling. A
turn after a 31k-token prompt takes 0.23-0.30 s, against 54-62 s cold, and this holds after unrelated requests too.
RAM levels off at 12.96 GB. See Q14 below.

**100k works (Q13, 2026-12-05).** The same command with `-c 102400 --cache-ram 0`. At a 96k prompt it gives 33.4
t/s decode and 437 t/s prefill, against 20.0 / 207 t/s for the 27B at 100k (`h26-100k-mtp-kvq8`). Time to first token
is 3.7 minutes, against 7.7 minutes for the 27B. VRAM is 13.2 + 15.4 GB, so card 1 has less than 1 GB to spare.

### Q16: real opencode session (Phase 5 web bench) (2026-12-05)

The three-stage opencode v2 web build from [WEB_BENCH.md](WEB_BENCH.md), using the Q15 serve command with `CTX=102400`, index 2, site on :4002.
Run with `CTX=102400 ./scripts/run-web-bench.sh junk <gguf> layer p5-qwen4-junk 2 <Q15 flags>`. The script gained a `junk` engine entry and a 15.5 GB anon RAM watchdog.

| | Stage 1 | Stage 2 | Stage 3 | Total |
|---|---|---|---|---|
| Wall time | **119 s** | 696 s | 918 s | **2055 s** (includes the 322 s cold load) |
| 27B Phase 5 (p5-fork-opencode) | 364 s | 689 s | 759 s | 2136 s |
| Requests | 14 | 13 | 11 | 38 |
| Generated tokens | 4,161 | 32,879 | 28,708 | 65,748 |
| Prompt-cache hit rate | 92.9% | 99.1% | 91.1% | 94.0% (27B: 98.8%) |
| Decode t/s (avg) | 56.1 | 45.5 | 38.8 | 47.5 (14.9–65.5) |

- **Pass, 3/3 stages, one-shot, no malformed tool calls.** The site serves, `p5-qwen4-junk.service` is active, `public/game.js` is loaded via `<script src>`,
  and the agent wrote and ran its own headless tests of the game logic. **User play-test (2026-12-05): fish are catchable and the score increments cleanly, no issues.**
- MTP acceptance over the run: 68.8% (24,409/35,466). Hottest card 61 °C. The RAM watchdog never fired.
- **It is only 4% faster end to end than the 27B**, even though decode is faster at every depth. Stage 1 was 3x faster, but stages 2–3 generated about as many
  tokens as the 27B did, and decode slows with depth (38.8 t/s average in stage 3 at 50–69k context).
- **One cache miss cost 140 s.** At the start of stage 3, after a 19,202-token generation, slot 1 held 68,471 tokens. The next request matched it below the
  `-sps 0.9` threshold, so it went to empty slot 0 by LRU and re-prefilled all 68,496 tokens. Slot 1's 2,161 MiB state was also too big for the 2,048 MiB
  RAM cache, so it was dropped. The reason the prefix diverged isn't confirmed; the likeliest cause is opencode rewriting the history of the long turn,
  for example by dropping its reasoning. The only other miss was the 6.8k first request (11 s).

### Research notes (2026-12-07)

- **[wispoffates/llama.cpp `p100-series`](https://github.com/wispoffates/llama.cpp) v5.50/v5.51 (2026-12-04/05) adds Qwen4** on upstream `59b716523`. It was measured on 2xP100 at 150 W with `-sm tensor`, `GGML_CUDA_P2P=1` and no MTP, against stock master:
  - UD-Q4_K_XL served decode 43.5 -> 63.2 (v5.50) -> **70.8-71.6 t/s** (v5.51: three hyper-connection fusions, -24% kernel launches).
  - A 20K-token prompt: prefill 654 -> **799 t/s**, decode at that depth 42.5 -> 58.4 (v5.51 adds about +6% at 16K).
  - Ours at 16k (Q11b/Q13): 70.5 t/s short-context decode, 53.5 decode and 560-608 prefill after a 16k prompt.
  - It also ships P100 GDN fusions, sparse QSA attention in the tile FA kernel, and an in-kernel P2P AllReduce tensor-split engine (it beats layer split there: qwen36 A3B 93 vs 64 t/s).
  - **MTP costs this fork 10-18%** at about 45% acceptance; their recommendation is to serve without it.
  - Their PLE table is read through the page cache, which is ruled out here (HDDs). We'd keep `-ot per_layer_token_embd=CPU --load-mode none`, and need `--fit off` or `-ot` is ignored (upstream #33908).
- **Our P2P works:** `nvidia-smi topo -p2p r` reports OK between the two cards (PHB).
- **[llama.cpp #33945](https://github.com/ggml-org/llama.cpp/issues/33945)** (closed 2026-12-07): Qwen4 decode of about 12 t/s at depth turned out to be the PLE table mmapped from an HDD; the SSD gave 4-5x. This confirms the no-disk rule. Upstream sparse FA for q8_0 K/V (#33682) gave nothing there.
- **[qr0n #2](https://github.com/qr0n/p100-llama-cpp/issues/2)**: on 4xP100 with a Qwen3.6 A3B, MTP cost about 20% at 0.86 acceptance on a fast fork. Same pattern as wispoffates.
- Unchecked leads: [ik_llama.cpp #2738](https://github.com/ikawrakow/ik_llama.cpp/pull/2738) (CUDA sparse FA for QSA prefill) and [2x4ever #8](https://github.com/2x4ever/llama.cpp/pull/8) (native QSA kernels plus an incremental indexer cache).

### Q17: wispoffates p100-series v5.51 (2026-12-07)

The fork from the 2026-12-07 research notes: [wispoffates/llama.cpp](https://github.com/wispoffates/llama.cpp), tag `p100-series-v5.51` (`cce344b`, upstream `59b716523`).
Cloned to `/root/wisp-llama.cpp-p100`, built `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60` with CUDA 12.0 and -j4.

- Flags: `GGML_CUDA_P2P=1`, then `-ot per_layer_token_embd=CPU --load-mode none --lazy-mode off --fit off -ngl 999 -c 16384 -fa on -ub 1024 -b 2048 -sm tensor`.
- Each load ran 4 short reps (the first is a warm-up) plus 2 requests on a 16k-token prompt. Driver: `scripts/qwen4/run-q17-arm.sh`. Data: `results/q17-wisp.csv`.
- The server log confirms the fork's engine is active: one host thread per device, plus an in-kernel P2P AllReduce with a fused RMS norm.
- Controls are banked results, not rerun: Q11b (short) and Q13 (16k prompt). Q13 ran at `-c 102400`.

| | Short prefill | Short decode | 16k prefill | 16k decode | VRAM/card |
|---|---|---|---|---|---|
| Junk fork + MTP 2, `-sm layer` (Q11b / Q13) | 560 | 70.5 | 608 | 53.5 | 11.9 / 13.6 GB |
| **Q17a wisp, `-sm tensor`, no MTP** | **1,055** | **72.7** | **1,122** | **67.7** | 12.8 GB |
| Q17b wisp, `-sm tensor`, MTP 2 | 957 | 64.1 | 990 | 57.4 | 13.4 GB |

- **Q17a wins on every measure.** Prefill is +88% short and +85% at 16k. Decode is +3% short and **+27% at 16k**.
- **MTP costs this fork 12-15%** (acceptance 0.62-0.71), as its docs warned.
- Peak temperature was 61 °C and anon RAM 12.9 GB.
- **Not adopted yet.** It still needs a KLD gate against mainline, a depth sweep to 96k, and a rerun of the opencode web bench.

### Q18: KLD gate for the wisp fork (2026-12-07)

`scripts/qwen4/run-q18-kld.sh`, the same method as Q12: wikitext logits from mainline as the reference, then the fork against them. `GGML_CUDA_P2P=1 -sm tensor --fit off`.

| Arm | Mean KLD | p99 | p99.9 | Same top token |
|---|---|---|---|---|
| wisp ub512 | 0.0101 | 0.151 | 0.376 | 96.57% |
| wisp ub1 (the decode path, with the hyper-connection fusions on) | **0.0099** | 0.156 | 0.359 | 96.81% |
| Junk fork (Q12) | 0.0102 / 0.0122 | | | |

**Pass**: under the 0.018 gate and level with the junk fork. Peak temperature was 55 °C.

### Q19: wisp depth sweep at 100k context (2026-12-07)

`scripts/qwen4/run-q19-depth.sh`, the same method as Q13: one request per depth, `-c 102400 -np 2 -kvu -ctxcp 4 -sps 0.9 --cache-ram 2048 -ub 1024`, no MTP.

| Depth | Prefill t/s | Decode t/s | Q13, junk fork with MTP (prefill / decode) |
|---|---|---|---|
| 16k | 1,110 | 67.4 | 608 / 53.5 |
| 32k | 1,101 | 63.0 | 581 / 46.8 |
| 64k | 1,069 | 58.8 | 498 / 40.7 |
| 96k | **1,039** | **55.2** | 437 / 33.4 |

- At 96k this is +138% prefill and +65% decode. Depth decay is much flatter: prefill drops 6% from 16k to 96k (the junk fork dropped 28%), and decode drops 18% (the junk fork dropped 38%).
- VRAM is 14.4 GB on each card, evenly split. Host anon RAM peaked at 14.8 GB at 96k, under the 15.5 GB watchdog but with little room to spare. Peak temperature was 65 °C.
- **Candidate serve command:** the wisp fork with the Q19 flags. The next step is a Q16-style web bench on it, which needs the user's go-ahead.

### Q20: real opencode session on the wisp fork (Phase 5 web bench) (2026-12-07)

`GGML_CUDA_P2P=1 CTX=102400 ./scripts/run-web-bench.sh wisp <gguf> tensor p5-qwen4-wisp 3 <Q19 flags>` (the script gained a `wisp` engine). This was the first run on the opencode background service, so it could be watched live. A mock diff showed the prompt is the same as Q16's.

| | Q16 junk + MTP | **Q20 wisp** |
|---|---|---|
| End to end | 2055 s | **1311 s (-36%)** |
| Stages 1 / 2 / 3 | 119 / 696 / 918 s | 125 / 501 / 359 s |
| Cache hit rate | 94.0% | 98.4% |
| Decode, average | 47.5 t/s | 61.7 t/s |
| Requests / generated tokens | | 24 / 58,112 |
| Peak temperature | 61 °C | 56 °C |

- 3/3 stages, one-shot, 0 malformed tool calls. The site is live on :4003. User play-test passed: "works perfectly", arguably better quality than the Q16 site.
- No full re-prefill this time: the largest single prefill in stage 3 was 114-485 t/s on small uncached tails. The Q16 140 s stage-3 miss didn't recur. Q20 has no MTP draft state to save; whether that is why, or `-sps` routing luck, is unconfirmed.
- **The wisp fork with the Q19 flags is now the best Qwen4 serve command.**

### Q21-Q23: AtomicChat Qwen4-35B-A3B-Uncensored, AD-Q4_K_M (2026-12-07)

The model is [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) AD-Q4_K_M (38.6 GB, sha256 verified), stored in `/root/qwen4/atomic/`.
- It is the same base model with a refusal-removal edit applied at scale 1.8. AtomicChat report 0/20 refusals, against 19/20 for the base.
- Its experts use the same Q4_K/Q5_K/Q6_K mix as our UD-Q4_K_XL. The engram is Q5_0, 14.1 GB (ours is IQ4_NL, 11.5 GB).
- The user raised the RAM ceiling to 18 GB for it.
- All three tests ran in series on the Q19/Q20 serve command (`scripts/qwen4/run-q21-q23-chain.sh`).

- **Q21 KLD** against our UD-Q4_K_XL on mainline: mean **0.071**, p99 1.00, same top token 92.9%. That is about 7x the fork-only gap in Q18 (0.010), as expected from an edit meant to change outputs. AtomicChat report 0.105 against BF16. No gate applies.
- **Q22 depth:** 16k prefill 1,086 / decode 67.5; 96k 1,040 / 55.3. This is level with Q19 (1,110 / 67.4 and 1,039 / 55.2). VRAM is 14.0 GB per card.
- **Q23 web bench** (`p5-qwen4-atomic`, :4004): **799 s**, all 3 stages OK. The breakdown is 378 s load, then stages of 97 / 223 / 97 s. Cache hit rate was 97.8%, average decode 62.0 t/s, peak 57 °C, no full re-prefill.
  - It generated 24,148 tokens over 25 requests, against 58,112 for Q20. That makes it much faster end to end, but it did less work. **Play-test pending.**
- **RAM watchdog gap, found during Q23:** this run held the pinned engram as **shmem** (server RssShmem 14.7 GB), not anon. Both are RAM, not disk.
  - The watchdogs counted anon only, so Q22's `anon_gb` column (1.0 / 1.6) is wrong.
  - Observed total during Q23 was anon 1.7 + shmem 15.0 = **16.7 GB**, under the 18 GB ceiling.
  - Fixed: every watchdog in `scripts/` now counts anon + shmem.

### Q24: maximum context for the AtomicChat serve command (2026-12-07)

The command is the Q23 serve command unchanged except for `-c`. Each probe was one load and one fill (`scripts/qwen4/run-q24-maxctx.sh`).

| `-c` | Result | Fill tokens | Prefill (t/s) | Decode (t/s) | Peak VRAM per card | RAM (anon+shmem) |
|---|---|---|---|---|---|---|
| 262144 | OOM: compute buffer of 1,466 MiB on card 0 | - | - | - | - | - |
| 229376 | OOM: compute buffer of 1,297 MiB on card 0 | - | - | - | - | - |
| 172032 | pass | 166,889 | 977.8 | 48.92 | 15,419 MiB | 16.6 GB |
| **204800** | **pass** | **198,748** | **952.4** | **46.47** | **16,099 / 16,269 MiB** | **16.6 GB** |

- **Per-token cost:** the KV cache is 25 KiB/token in total. That is attention K+V at 20 KiB across 10 layers plus the indexer K at 5 KiB, split across both cards. The compute buffer adds about 5.3 KiB/token per card, so each card pays about 17.8 KiB/token.
- **Limit:** VRAM sets the limit, not RAM. RAM stays at 16.6 GB whatever the context.
- **Max context: `-c 204800` (200k).** About 170 MiB per card is left after a full fill, and the answer was coherent.

### Q25: vision for the AtomicChat serve command (2026-12-08)

The vision add-on is AtomicChat's `mmproj-Qwen4-35B-A3B-F16.gguf` (0.9 GB, sha256 verified). It runs on CUDA0 and its compute buffer is 248 MiB.
- Settings: Q24 command plus `--mmproj`, at `-c 131072`.
- **Image:** the test image (`prompts/q25-vision.png`) was described correctly: red circle on the left, blue square on the right, white background. The image took 805 prompt tokens.
- **Fill:** 126,271 tokens at 1,010.2 prefill / 50.38 decode t/s.
- **Resources:** VRAM 15,855 / 14,627 MiB (card 0 / card 1), 65 °C, RAM 16.5 GB.
- **Limit:** card 0 carries the whole mmproj, so card 0 sets the limit: about 410 MiB is left. The estimated ceiling is about 144k, but that is untested. 128k is kept: it clears the 100k goal, and the extra 16k is not worth another load.
- **Services:** both use :8080 and exclude each other with `Conflicts=`.
  - `qwen4-atomic-vision` (vision, 128k) is the hosted one and is enabled at boot (user, 2026-12-08).
  - `qwen4-atomic-serve` (text, 200k) is installed but disabled.

**Services moved to `-np 1` (2026-12-08):**
- With `-np 2 -kvu`, two concurrent opencode requests from one client (main agent plus subagent, 67.8k + 65.4k tokens) overflowed the shared 131k KV pool, even though each slot was allowed 131k.
- The server failed both with "Context size has been exceeded". Opencode retried both together, so they collided on every retry.
- With one slot, a single conversation gets the whole context and concurrent requests queue.
- Benchmarks (Q19-Q25) were measured at `-np 2`.

### Real-world hosting notes: `qwen4-atomic-vision` (2026-12-08)

These figures come from about 5 hours of real opencode use by one client over the LAN. Source: the service journal.

| | `-np 2` (10:23-11:41) | `-np 1` (11:41-15:20) |
|---|---|---|
| Completed requests | 35 | 263 |
| Failed requests | 19 ("Context size has been exceeded") | 0 |
| Prompt tokens served / prefilled | 1.32M / 264k | 16.5M / 1.22M |
| **Prompt cache hit rate** | 80.0% | **92.6%** |
| Context per request: median / max | 40k / 68k | 64k / **113k** |
| Prefill t/s, requests with at least 4k new tokens: median (min-max) | 1,067 (968-1,118) | 1,002 (779-1,120) |
| Decode t/s, median (min-max) | 61.5 (9.8-66.8) | 58.9 (41.5-67.6) |
| Tokens generated | 39k | 437k |
| Time spent in prefill / decode | 4.4 / 10.9 min | 20.9 / 124.1 min |

**Decode by context depth** (`-np 1`, median): 0-20k 66.2, 20-40k 63.5, 40-60k 61.3, 60-80k 58.5, 80-113k 55.3 t/s. This matches the Q19/Q22 depth curves, so the bench numbers hold in real use.

- **Decode dominates.** Decode took 86% of busy time. Prefill is cheap because the cache hits about 93% of the time: the median request prefilled only 569 new tokens on a 64k context.
- **Cache misses.** 21 requests prefilled more than 20k tokens. 9 were full re-prefills, at 20-78k tokens and about 70 s each at around 1,000 t/s. The rest were partial: the context was edited or compacted mid-conversation, and the cache rolled back to an earlier checkpoint (46 checkpoint rotations at `-ctxcp 4`).
- **`--cache-ram 2048` is too small for this workload.** One prompt state is 0.9-2.1 GB at these depths. 18 states were too big to store, and 5 evictions dropped the only stored entry. In practice the RAM prompt cache holds about one conversation, or none.
- **OOM kill at 15:20.** systemd's `MemoryMax=18G` killed the server after it had served about 3.5 h at `-np 1`.
  - The pinned engram (about 15 GB shmem) plus anon plus a nearly full 2 GB prompt cache crossed the ceiling. This is the risk flagged in Q24.
  - `Restart=on-failure` brought it back in about 30 s plus a 7-minute reload. The in-flight request was lost and the next one re-prefilled from cold.
  - **Fix applied (user, 2026-12-08):** `MemoryMax=20G` and `--cache-ram 3072` on both units. There is spare host RAM before the 80 GB upgrade. 3 GB holds one full conversation state (up to 2.1 GB seen).
  - **Reverted (user, 2026-12-08 evening):** at 20G plus a 3 GB cache the host hit 90% RAM with swap maxed out and stalled on IO, and the user disabled the service. Both units are now `MemoryMax=18G`, `MemorySwapMax=0` and `--cache-ram 1024`. If the limit is hit, the service is OOM-killed and restarts instead of swapping the whole host.
- **`-np 2` failure mode.** Covered above: two concurrent 65k requests overflowed the shared 131k pool, and opencode's retries collided again on every attempt. `-np 1` had no context errors in 263 requests at up to 113k.
- **Vision:** images worked through opencode with no errors. On startup llama.cpp warns that Qwen-VL grounding tasks want at least N image tokens (`--image-min-tokens`). Not tuned.
- **Thermals and power:** no 80 °C abort and no throttling events in the log. The 200 W cap is unchanged.

### Optimisation plan (2026-12-09; user approved, GPUs released)

One lever per run, ≥3 reps, commit after each. Controls are banked f16 runs on wisp v5.51: Q22 (16k 67.46 / 96k 55.28 t/s decode,
1086 / 1040 prefill) and Q25 (125k 50.38 / 1010, 15,855 / 14,627 MiB with mmproj).

| # | Lever | Why | Adopt if |
|---|---|---|---|
| 0 | Analytics logger (`scripts/qwen4/serve-stats.py`, no GPU) | Real-use split of re-prefills, cache hits, decode by depth, RAM, power | n/a |
| Q26 | KV q8_0 (`-ctk q8_0 -ctv q8_0`) | KV is ~20 of 25 KiB/token: frees VRAM (more ctx with vision) and shrinks `--cache-ram` states | decode loss < 3 %, KLD small, depth fills coherent |
| ~~Q27~~ rejected | KV q4_0 | Same again; dequant cost on sm_60 unknown | Q26 lost nothing and more ctx is wanted |
| Q28 ✅ | Wisp v5.52 (`p100-series-v5.52`, 02a6b0d04): upstream claims +3-6 % served decode, +3-9 % prompts | Free, gated upstream (G52) | A/B positive, KLD within Q18 noise |
| ~~Q29~~ parked | MTP on v5.52 (verify batches -30 %, MTP +12.7 % vs v5.51+MTP) | MTP was -12-15 % on v5.51 (Q17b) | beats no-MTP served decode |
| ~~Q30~~ parked | `GGML_CUDA_AR_WIRE_MIN=0` (fp16 allreduce wire) | Halves PCIe allreduce bytes | decode > +2 %, KLD unchanged |
| later | `--cache-ram`/MemoryMax up after the 80 GB RAM; 220 W after the plug-meter check | Cache cut is the biggest real-world loss | user call |

Build constraint: the host has 24 GB and the service holds ~16.8 GB, so v5.52 builds only with the service stopped (`-j4`) or `-j2`.
Parked: `-ub`/`-b`, engram placement (settled); ctx > 128k with vision until Q26 frees VRAM; sparse QSA (#28734, ik_llama #2738,
2x4ever #8) is watch-only.

### Q26: KV q8_0 on the vision serve command (2026-12-09): REJECTED, decode loss grows with depth

`scripts/qwen4/run-q26-kvq.sh`, `results/q26-kvq8_0.csv`. Wisp v5.51, `-ctk q8_0 -ctv q8_0`, otherwise the Q25 command.

| depth | prefill t/s (f16 → q8_0) | decode t/s, mean of reps (f16 → q8_0) |
|---|---|---|
| 16k | 1086 → 1119 (+3 %) | 67.46 → 60.60 (-10 %), 3 reps |
| 96k | 1040 → 1035 (flat) | 55.28 → 43.23 (-22 %), 2 reps |

- **Decode loses 10 % at 16k and 22 % at 96k.** The loss grows with depth: on sm_60, dequantising q8_0 inside the FA vec
  kernel costs more than reading half the bytes saves. Aborted before the 125k fill (verdict settled; service anon was
  17.2 GB, near the 17.5 GB watchdog). The KLD check was skipped: quality cannot rescue a 22 % decode loss.
- **VRAM:** 14,983 / 13,755 MiB after the 96k fill vs Q25's 15,855 / 14,627 f16 at 125k: ~0.9 GB/card freed.
- **Vision works** with q8_0 KV (image described correctly).
- **Q27 (q4_0):** first parked, then run at the user's request: same loss as q8_0 (below). Controls are single-rep f16 (Q22/Q25), but the gap
  is 2-4x the rig's ~1-2 % run-to-run noise.

### Q27: KV q4_0, run anyway for the numbers (user, 2026-12-09): REJECTED

`results/q26-kvq4_0.csv`, same driver and v5.51 build as Q26 (`KV=q4_0 DEPTHS="16000 96000" ABORT_TPS=0`). f16 column is the
Q28 v5.51 arm (same build, back to back the same day).

| depth | decode t/s f16 / q8_0 / q4_0 | prefill t/s f16 / q8_0 / q4_0 | VRAM after fill, MiB (card 0 / 1) |
|---|---|---|---|
| 16k | 67.89 / 60.60 / 62.09 (-8.5 %) | 1120 / 1119 / 1111 | f16 15,613 / 14,385 |
| 96k | 54.52 / 43.23 / 43.09 (-21 %) | 1040 / 1035 / 1036 | q8_0 14,983 / 13,755 |
| | | | q4_0 14,503 / 13,277 |

- **q4_0 decodes no slower than q8_0** (slightly faster at 16k), so the cost is the quantised-KV FA path itself, not the
  dequant width. Both lose ~21 % at 96k. Prefill is unaffected by KV type.
- **VRAM:** q4_0 frees ~1.1 GB/card vs f16 (q8_0 ~0.6 GB at this fill). Not worth a fifth of decode at depth.
- **Output changes:** the image reply rewords under q4_0 (still correct); q8_0's was identical to f16's.

### Q28: wisp v5.52 vs v5.51, back to back on the vision serve command (2026-12-09): ADOPTED

`scripts/qwen4/run-q28-v552.sh`, `results/q28-v55{1,2}.csv`. Service flags (`-np 1 --cache-ram 1024`), build at `/root/wisp-v552`
(tag `p100-series-v5.52`, 02a6b0d04, `-j4`, server/bench/perplexity targets only).

| depth | prefill t/s (v5.51 → v5.52) | decode t/s, mean (v5.51 → v5.52) |
|---|---|---|
| 16k | 1120 → 1133 (+1 %) | 67.89 → 72.15 (+6.3 %), 3 reps each, spread < 0.3 t/s |
| 96k | 1040 → 1062 (+2 %) | 54.52 → 55.28 (+1.4 %, within noise), 3 / 2 reps |

- **Decode +6 % at 16k, flat at 96k:** the gain is in the per-token fixed cost (one-token kernel remaps, cheaper rebuilds),
  which attention dilutes at depth. Matches the fork's claim (+5.6 % at 16k depth in llama-bench).
- **Quality:** the image reply is byte-identical; the long-context replies match for their first sentences, then reword
  (both coherent). The fork documents this: 2..8-token batches (the 4-token checkpoint batch) now round closer to F32
  (KLD vs F32 0.0144 → 0.0126). No KLD run: prompt processing is bit-identical by the fork's gate.
- **RAM:** the v5.52 arm hit the 17.5 GB anon watchdog on its third 96k rep (17,568 MB); v5.51 peaked at 17.5 too. Same
  footprint; the 96k fill sits right at the ceiling with mmproj + 1 GB cache.
- **Adopted:** both service units now run `/root/wisp-v552/build-p100/bin/llama-server`; the v5.51 build stays as rollback.

### Q26b: KV quant re-run on wisp v5.52, the production build (user, 2026-12-09): REJECTED

Supersedes the v5.51 numbers in Q26/Q27 above. `scripts/qwen4/run-q28-v552.sh` with `EXTRA="-ctk $kv -ctv $kv"`,
`results/q28-v552{,-q8_0,-q4_0}.csv`. Service flags (`-np 1 --cache-ram 1024`), 3 reps per depth (f16 96k: 2).

| | f16 | q8_0 | q4_0 |
|---|---|---|---|
| decode 16k, t/s | 72.15 | 65.73 (-8.9 %) | 65.30 (-9.5 %) |
| decode 96k, t/s | 55.28 | 45.07 (-18.5 %) | 44.59 (-19.3 %) |
| prefill 16k / 96k, t/s | 1133 / 1062 | 1143 / 1061 | 1149 / 1060 |
| VRAM after 96k fill, MiB (card 0 / 1) | 15,615 / 14,389 | 14,999 / 13,773 | 14,519 / 13,293 |

- **Same verdict as on v5.51:** q8_0 and q4_0 cost the same (~9 % at 16k, ~19 % at 96k), so the loss is the quantised-KV
  FA path on sm_60, not the dequant width. v5.52 narrows the 96k loss slightly (-21 % on v5.51).
- **VRAM freed:** q8_0 ~0.6 GB/card, q4_0 ~1.1 GB/card at a 96k fill. Prefill is unaffected.
- f16 stays. Reopen only if a fork ships a Pascal-tuned quantised-KV FA kernel.

### Q29 / Q30 parked by rule zero (2026-12-09)

- **Q29 MTP on v5.52:** the fork's own numbers put v5.51 MTP at -10..18 % vs no MTP and v5.52 MTP at +12.7 % vs v5.51 MTP,
  i.e. 0.92..1.01x of no-MTP at best. Neither outcome would change the serve command. Revisit when the fork reports MTP
  beating no-MTP on Qwen4.
- **Q30 `GGML_CUDA_AR_WIRE_MIN=0`:** per the fork (SETTINGS.md), it only helps MTP verify-width reductions (82 KB). Without
  MTP the one-token reductions are ~8 KB (latency-bound, not bytes), and prefill reductions above 1 MiB already take the fp16
  wire by default. Moot unless Q29 reopens.

### Housekeeping (2026-12-09)

Unsloth `UD-Q4_K_XL` (shard 1) and its `engram-IQ4_NL` shard deleted (user call: abliterated models only).
`scripts/qwen4/run-q21-kld.sh` used them as its reference, so Q21 can't be re-run as written. Disk free went from 13 GB to 46 GB. Later the same day (user call) ROCm, the Gemma 4 files, old forks (junk/ik/buun/llama.cpp-Pascal/DFlash2) and caches were removed too, leaving 121 GB free; mainline llama.cpp kept.
AtomicChat edit version: production is the scale-1.8 edit (Q4_K_M sha 3081f7, 12-04 upload; repo-root quants are the same weights, PLE split into shard 2 on 12-08, headers verified). The `recompute-20261205/` scale-1.5 build is a separate model. User call 2026-12-09: stay on 1.8 until further notice.

### Q31: AD-IQ3_S vs AD-Q4_K_M (2026-12-09): REJECTED, Q4_K_M stays

Both scale-1.8 edit, wisp v5.52, serve command, f16 KV. IQ3_S = repo-root shards (sha 01b51176 / 49b857ad). Driver `scripts/qwen4/run-q31-iq3s.sh`.
Control: banked `results/q28-v552.csv` (Q4_K_M, same command; not re-taken).

KLD vs Q4_K_M logits (8x512, relative only; Unsloth reference deleted): mean **0.055**, p99 0.71, same top 93.8 %, PPL ratio 1.033 ± 0.009. Gate (> 0.25) passed.

| | Q4_K_M | IQ3_S | Δ |
|---|---|---|---|
| decode 16k (t/s, reps 2-3) | 72.15 | 65.20 | −9.6 % |
| decode 96k | 55.28 | 51.45 | −6.9 % |
| prefill 16k / 96k (t/s) | 1132.9 / 1062.4 | 1157.6 / 1068.7 | +2.2 % / +0.6 % |
| VRAM after 96k fill (MiB, card 0/1) | 15,615 / 14,389 | 13,213 / 11,987 | −2.4 GB per card |
| anon+shmem after 16k / 96k fill (GB) | 16.4 / 17.5 | 13.9 / 15.0 | −2.5 GB |

The 96k run completed all 3 reps (the Q4_K_M run lost rep 3 to the 17.5 GB RAM watchdog). Image and summary replies are coherent and match Q4_K_M in content. Peak 66 °C.
Verdict: no switch. Q4_K_M stays the serve model, as it is ~7-10 % faster at decode with less quant loss. IQ3_S is the fallback if the 18 GB RAM cap bites in serve (sampler peak 18.01 GB on 2026-12-09 11:17). IQ3_S files deleted afterwards (user call, 2026-12-09).

### Kmic-68 fork check (2026-12-09): PARKED by rule zero

User question: has [Kmic-68/llama.cpp](https://github.com/Kmic-68/llama.cpp) pushed Qwen4 work worth a test? It has:
branch `p100-moe` (tile-mm expert kernels, in-kernel P2P AllReduce, MoE LRU, MTP on by default) was merged into
`p100-optimizations` on upstream 59b716523 (the same base as wisp), with Qwen4 tuning in OPTLOG 356 (last push 2026-12-05).
Its own 2xP100 numbers, `-sm tensor`:

| | Kmic (OPTLOG 356) | Wisp v5.52 (Q28 / Q17a) |
|---|---|---|
| Decode, no MTP, short context | 52.8 t/s | 72.7 (v5.51, Q17a) |
| Decode with MTP n-max 2, 16k | ~72 code / ~58 chat | 72.2 at 16k depth, no MTP |
| Prefill | 537 t/s at 4k (`-ub 1024`: 1,097 at pp4096) | 1,133 at 16k |
| Decode at 260k with MTP | 41.2 t/s | 55.3 at 96k (no 260k run) |

Not run: on its own numbers it at best ties wisp, and only with MTP on code-heavy prompts. Its older kernels were already
measured through junkgpulab (Q10/Q11b), which wisp beat in Q17-Q20. Unpark if Kmic publishes a Qwen4 number above wisp's.

### Q32: AD-Q4_0X, routed experts at Q4_0 (2026-12-09): REJECTED, Q4_K_M stays

Idea: Q4_0 experts hit the wisp fork's Pascal fp16 no-dp4a matvec path, so decode might gain over the K-quant experts.
Build: AtomicChat scale-1.8 Q8_0 (sha dc98531b / 537fac73), imatrix from our Q4_K_M on calibration_datav3 (129 chunks, PPL 7.29),
`llama-quantize` with the 240 expert tensors of layers 0-39 at Q4_0 and every other tensor pinned to production's type
(PLE Q5_0 copied from production via a stand-in shard 2, `scripts/qwen4/q32-ple-shard.py`, as requantising it needs ~82 GB of f32;
indexer k/q_proj and ple_conv1d pinned BF16). Verified with GGUFReader: 792 of 912 tensors identical in type to production, only the 240 experts differ.
Output 36.2 GB, sha be5766c0. Driver `scripts/qwen4/run-q32-quant.sh`, then `run-q31-iq3s.sh` (CAND/Q/LABEL). Control: banked `results/q28-v552.csv`.

KLD vs Q4_K_M logits (8x512, relative): mean **0.041**, p99 0.59, same top 95.0 %, PPL ratio ~1.02. Gate passed, closer to production than IQ3_S (0.055).

| | Q4_K_M | Q4_0X | Δ |
|---|---|---|---|
| decode 16k (t/s, reps 2-3) | 72.18 | 72.01 | −0.2 % |
| prefill 16k (t/s) | 1132.9 | 1167.0 | +3.0 % |
| VRAM after 16k fill (MiB, card 0/1) | 15,615 / 14,389 | 14,485 / 13,257 | −1.1 GB per card |
| anon+shmem after 16k fill (GB) | 16.4 | 16.5 | same |

96k arm: killed by the RAM watchdog during the fill (17.56 GB; the control ran at 17.5 GB and lost one rep the same way). Not re-run (rule zero):
at 16k decode is flat, so the fp16 matvec path gives no decode gain here, and 96k cannot change the verdict.
Verdict: no switch. Decode is the target and it does not move; the +3 % prefill and −1.1 GB/card VRAM do not pay for 0.041 KLD.
If more context is ever needed within VRAM, Q4_0X beats IQ3_S on quality (0.041 vs 0.055) with half its VRAM saving.

### Paused for RAM upgrade (2026-12-09)

New RAM stick arrived; host reboot needed. Everything paused: no runs in flight, `qwen4-atomic-vision` stopped cleanly (idle, `/slots` not processing).
It stays enabled, so it comes back at boot on the unchanged 18 GB cap. State before the reboot: container sees 24 GB, 18 GB free on `/` (91 % used).
Q32 files still on disk, awaiting the user's call: Q8_0 source (~50 GB), `q32stage` PLE shard (14 GB), `AD-Q4_0X` (36 GB).

After the reboot:
1. Check that `free -g` in the container and the Proxmox LXC memory limit show the new total (raising the container limit is a host-side step).
2. Confirm both P100s with `nvidia-smi`, the 200 W cap and P2P (`GGML_CUDA_P2P=1`) still apply, and the service is active with `/health` ok.
3. Then the open item above: raise `MemoryMax` and `--cache-ram` (and the 17.5 GB watchdogs in the drivers) to fit the new RAM, as one lever per run.

Back from the reboot (2026-12-09): the user asked to disable `qwen4-atomic-vision` and stay paused. It was idle; now stopped and **disabled at boot** (`qwen4-atomic-serve` also disabled). Container `free -g` still shows 24 GB total, so the LXC memory limit has not been raised yet (host-side). Re-enable with `systemctl enable --now qwen4-atomic-vision` once the checklist above is done.

RAM update (user, 2026-12-09): the new 16 GB stick doesn't run alongside all the old ones, so the host is now 2x8 + 1x16 GB = 32 GB, the same total as before (4x8). Two 32 GB sticks arrive 2026-12-10 or 12-11. Those do work together, giving 8 + 16 + 32 + 32 = 88 GB on the host. Stay paused and keep the 18 GB cap until then; the post-reboot checklist above applies after that reboot.

Model back up (user, 2026-12-09): `qwen4-atomic-vision` started by hand and left **disabled at boot** (user call: start it manually after each reboot from now on, `systemctl start qwen4-atomic-vision`). The 18 GB cap stays until the 2x32 GB sticks arrive.

Q32 files deleted (user, 2026-12-10): Q8_0 source, `q32stage` PLE shard, `AD-Q4_0X` (sha be5766c0) and `q32-imatrix.gguf`. Rebuild from the scripts and logs if ever needed. The IQ3_S/Q4_0X context-headroom fallback is now a rebuild, not a file on disk.

### Q33: `--cache-ram 1024` → 8192, `MemoryMax` 18G → 32G (2026-12-12): ADOPTED

The host RAM upgrade landed (88 GB host). The user raised the container from 24 to 64 GB with no swap, then approved both changes.
The unit was edited in place (repo copy synced), and the drivers' RAM watchdogs were raised from 17.5 to 30 GB. It is still disabled at boot.
The check ran on the live service (`scripts/qwen4/run-q33-cacheram.sh`): two different ~17k-token chats alternating A, B, A, B, 128-token replies.

| turn | chat | new prompt tokens | restored from cache | prefill t/s | decode t/s | service anon+shmem (GB) |
|---|---|---|---|---|---|---|
| 1 | A | 18,175 | 0 | 1,111 | 70.4 | 15.8 |
| 2 | B | 16,608 | 0 | 1,144 | 70.2 | 16.9 |
| 3 | A | 77 | 18,171 | 46 | 71.0 | 17.0 |
| 4 | B | 29 | 16,604 | 142 | 69.9 | 17.1 |

Switching back to an evicted chat restored it from the host cache, saving a ~16 s re-prefill per switch. With 1 GB, turn 3 would have re-read all 18k tokens.
RAM grew by ~1.2 GB for the two states and stayed far under 32 GB. Decode was unchanged (70-71 t/s at ~17k depth). GPUs peaked at 56 °C.
One run of each arm, as this checks a capacity setting rather than speed; each outcome is binary (restored or not).

Text unit `qwen4-atomic-serve` (2026-12-12, user): given the same `--cache-ram 8192` / `MemoryMax=32G`. Not run (user call); still disabled at boot.

### Q34 plan: higher-precision engram, Q8_0 and BF16 (2026-12-13, user asked; done, results below)

The 64 GB container makes a bigger engram possible. Production's `per_layer_token_embd` is Q5_0 (14.1 GB pinned). The alternatives are Q8_0 (~21.8 GB) and BF16 (~41 GB).
The user has read that the engram's precision makes a big difference; we expect it to be small. The engram is only looked up, not multiplied, and decode speed should not change either way.
- **Source:** the AtomicChat 1.8 BF16 safetensors (`bf16/` in the GGUF repo). The n-gram table is 128 `ngram_embedding.shard_N` tensors in safetensors shards 1-11; the `ngram_heads_*` constants are in shard 33.
  `scripts/qwen4/q34-fetch-bf16-ple.sh` fetches only those (~43.5 GB, sha-checked, capped at 10 MB/s per the user; it gets 1-7 MB/s per connection).
- **Build:** `convert_hf_to_gguf.py --ple-only` (wisp v5.52; `conversion/qwen4exp.py` streams one shard at a time, so RAM stays low), run with `--outtype bf16` and `q8_0`.
  The engram-free base is production minus its PLE, written with gguf-py. Serving uses `--ple <file>`. Check that base plus the Q5_0 shard is byte-identical to production.
- **Measure:** the BF16-engram build is the KLD reference. KLD of the Q8_0 engram and of production's Q5_0 against it shows what the engram quantisation actually costs. Speed is checked only if quality moves.
- **RAM if BF16 is adopted:** ~41 GB pinned plus ~3 GB plus the 8 GB cache needs `MemoryMax` ~56G, which a 64 GB container barely fits (it would want ~80 GB). Q8_0 fits within 32G.
- **Side note:** on 2026-12-11 AtomicChat replaced its root GGUFs with "v6" builds (a shared-expert update plus a separate Repair LoRA). Production is the pre-v6 single-file AD-Q4_K_M (sha 3081f7). Not acted on: the user's call is to stay on the 1.8 edit.

### Q34: engram precision, BF16 vs Q8_0 vs Q5_0 (2026-12-14): Q8_0 ADOPTED, a small quality gain at no speed cost

**Build.** The BF16 n-gram table came from the AtomicChat 1.8 BF16 safetensors (shards 1-11 and 33, sha-checked, 43.9 GB).
`scripts/qwen4/q34-build-ple.sh` runs wisp's converter `--ple-only` at `bf16` and `q8_0` through `q34-convert-ple.py`.
That wrapper keeps only the `ple_embedding` tensors, because the partial checkout breaks the converter's merged-pair checks.
The outputs are 41.0 GB and 21.8 GB. `q34-split-prod.py` splits production into an engram-free base (24.5 GB) plus its Q5_0 engram (14.1 GB).
That split is verified byte-identical to production across all 912 tensors. On 64 sampled rows, the new engram matches production's.
The relative RMS error against BF16 is 4.2 % for Q5_0 and 0.53 % for Q8_0, and the 9 engram KVs are identical. The download was deleted after the check.
Every arm runs as `-m base --ple <engram>`, so the engram is the only lever.

**Quality.** Driver `scripts/qwen4/run-q34-kld.sh` (Q31 method at 32x512 tokens) and `run-q34-floor.sh`. Data: `results/q34-kld.csv`. BF16 engram = reference.

| Engram | Mean KLD | p99 | p99.9 | Same top token | PPL ratio |
|---|---|---|---|---|---|
| BF16 vs itself (noise floor) | 0.000000 | 0.000 | 0.000 | 100.0 % | 1.000 |
| Q8_0 | **0.0098** ± 0.0006 | 0.21 | 0.76 | 98.25 ± 0.15 % | 1.0017 ± 0.0019 |
| Q5_0 (production) | **0.0139** ± 0.0008 | 0.29 | 0.81 | 98.02 ± 0.15 % | 1.0005 ± 0.0024 |

The runs are bit-exact, so both gaps are real. In scale, the Q5_0 engram costs ~0.014 KLD, against ~0.105 for the whole Q4_K_M quant vs BF16 (AtomicChat's figure).
It is about the same size as the fork-vs-mainline gap (Q18, 0.0099). Perplexity does not move for either.
Q8_0 recovers only ~30 % of the gap, even though its weight error is 8x smaller, so the engram's KLD is not proportional to its RMS error.
The "big difference" claim does not hold here: the next-token pick changes on ~2 % of tokens, and perplexity is unchanged.

**Speed** (`run-q28-v552.sh`, serve command, `--cache-ram 1024`, same day, 3 reps per depth). Data: `results/q28-v552-ple-q8.csv` and `results/q28-v552-ple-q5.csv`.

| | Q5_0 engram (control) | Q8_0 engram |
|---|---|---|
| decode 16k / 96k (t/s) | 72.43 / 58.87 | 72.45 / 58.87 |
| prefill 16k / 96k (t/s) | 1152.8 / 1064.2 | 1149.2 / 1064.2 |
| anon+shmem after 96k fill | 17.4 GB | 25.1 GB |
| VRAM, card 0/1 | 15,615 / 14,389 | 15,629 / 14,403 |

Speed is identical, and image and summary replies match. Peak 65 °C.
Side finding: both arms decode 58.9 t/s at 96k, against 55.3 in the banked Q28 control (09-12, production single file, 24 GB container).
Today's same-command arms differ from it in two ways: the split loading (base + `--ple`) and the bigger container. Which one gives the +6.5 % at 96k is not tested; re-check it on the live service before claiming it.

**RAM to adopt.** Q8_0 is +7.7 GB pinned. Service peak in real use (sampler, 12-14 Dec) is ~27 GB anon+shmem, so it would reach ~35 GB and needs `MemoryMax` ~40G (container 64 GB).
BF16 would add +27 GB, reaching ~54 GB, which is too close to the 64 GB container. Not recommended.
Files kept in `/root/qwen4/atomic/q34/` (98 GB: base, BF16, Q8_0, Q5_0 engrams) pending the user's call; 25 GB free on `/`.

**Adopted (user, 2026-12-14).** Both units now run `-m …AD-Q4_K_M-no-ple.gguf --ple …AD-ple-Q8_0.gguf` with `MemoryMax=40G` (text unit not run).
The user's RAM budget is about half the host's 88 GB, which rules out BF16. Smoke test passed: correct reply, service at 23.4 GB right after load.
Deleted: the Q5_0 and BF16 engram files and the KLD reference (disk 77 GB free). The original single-file `AD-Q4_K_M.gguf` (38.6 GB, Q5_0 engram inside) is kept as the rollback.
Context from model cards (self-reported, unverified): Unsloth finds a Q8_0 engram ~6 % lower mean KLD than IQ4_NL on UD-Q4_K_XL, and BF16 no better than Q8_0 against the full BF16 model. No card isolates the engram as Q34 does.


## 2026-12-18/19: paused for Glimmer, resumed

`qwen4-atomic-vision` was stopped (idle) on 2026-12-18 to free both cards for the [Glimmer 1.5](GLIMMER.md) track, and
restarted by hand on 2026-12-19 with its config unchanged; still disabled at boot. Glimmer was closed and not adopted
(22.4 / 21.4 t/s decode vs Qwen4's 72.2 / 55.3, stock alignment). **User rule (2026-12-19): Qwen4 is replaced only by a
model that is uncensored and faster.**
