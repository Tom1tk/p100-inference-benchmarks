# Nemotron-Labs Cascade-3 30B-A3B

## Summary

**What this is.** A new model track (user call, 2026-12-19). Preliminary research only so far: no downloads and no GPU runs.

**Status (2026-12-20): stock version measured. Not faster overall.** Its decode speed is close to Qwen4's, but the web
bench takes 1.7x longer because the model writes about 3x more tokens.

| | Qwen4 (serve) | Cascade-3 stock Q4_K_M |
|---|---:|---:|
| Decode at 16k (CN1) | **72.2** | 68.4 t/s |
| Decode at 96k (CN1) | 55.3 | **59.9** t/s |
| Prefill at 16k / 96k (CN1) | 1,086 / 1,040 | 1,069 / 747 t/s |
| VRAM per card | ~14-15 GB | 13.0 / 14.1 GB at 131k (fits 512k) |
| Web bench total | **799 s** (Q23) | 1,347 s (`p5-nemotron-stock`, 512k ctx, :4006) |
| Web bench requests / tokens generated | 25 / 24.1k | 76 / 77.8k |
| Web bench avg decode / prefill | 62.0 / 278 | 64.2 / 200 t/s |

CN1 ran on glimmer-llama.cpp with layer split, c 131072 and 3 reps (`results/gl-nemotron-cn1-layer.csv`). Peak was 68 °C.
Smoke test: 391 / Canberra, 70.6 t/s. The web bench ran at c 524288 with temp 1.0 / top_p 0.95. Its stages took
119 / 577 / 637 s, all OK, peak 66 °C.

| | |
|---|---|
| Source | [nvidia/Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B), released 2026-12-18, OpenMDW 1.1 licence |
| Lineage | Post-trained from Nemotron-3-Nano-30B-A3B-Base, the same base as Cascade-2. Agentic-coding focus, Cascade RL + MOPD |
| Type | Hybrid Mamba-2 / MoE / attention, `NemotronHForCausalLM` (`nemotron_h`), 31.6B total, about 3B active (Qwen4: 35B / 3B) |
| Shape (`config.json`) | 52 layers: 23 Mamba, 23 MoE, 6 attention. MoE is 128 routed experts, top-6, plus 1 shared. hidden 2688; 32 Q / 2 KV heads, head_dim 128; 1M ctx; vocab 131,072; no MTP head |
| Uncensored | [synthetic0x Heretic](https://huggingface.co/synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic): refusals 39/40 → 1/40 (think) and 37/40 → 5/40 (no-think), KL-64 0.067, coherence 3.72 → 3.24 (1-4 scale). The author measured this on vLLM BF16; we haven't verified it |
| Heretic GGUFs | [synthetic0x/…-Heretic-GGUF](https://huggingface.co/synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic-GGUF): Q4_0 18.1, Q4_0_L 19.0, Q4_1 19.9, Q5_0 22.0, Q5_1 23.8, Q8_0 33.6 GB (plus IQ4_NL, MXFP4_MOE, Q2_0) |
| Stock GGUFs | Jpluethe Q4_K_M 24.5 / Q4_0-experts-Q8_0 18.9 GB; Me-Daniel IQ4_NL 18.8 GB |

### Can we run it?

On paper, yes, and the numbers look better than for any model we've checked so far:

- **Weights fit in VRAM.** Heretic Q4_0 to Q5_1 (18-24 GB) fits on 2× 16 GB with no experts in RAM. Q8_0 (33.6 GB) does not.
- **Context is almost free.** Only 6 attention layers × 2 KV heads × 128 dims comes to about 6 KB/token at f16. 96k is about 0.6 GB and 128k about 0.8 GB, and the Mamba state is fixed-size. Long context should cost much less than it does on Qwen4.
- **Decode should match or beat Qwen4.** Active weights are about the same (3B). Decode on this rig is bandwidth-bound, so 16k should land in Qwen4's range (72 t/s). 96k should fall off less, because few layers read the KV cache. That is the most likely place to beat Qwen4's 55.3 t/s.
- **Engine support.** `/root/glimmer-llama.cpp` (mainline af0cdb0 + P100 patches, GLIMMER.md) already has `nemotron_h` / `nemotron_h_moe`. The wisp forks know the arch too, but they are older (2026-12-05/08) than this checkpoint.

### Risks, all unmeasured

- **Mamba on sm_60.** The `ssm_scan` / `ssm_conv` CUDA kernels have never run on this rig. They might be slow on Pascal, or hit launch limits like the rms_norm one Glimmer needed.
- **`-sm tensor` on SSM layers** probably doesn't work. Plan for layer split.
- **Quality cost of abliteration.** Coherence drops 3.72 → 3.24, and 10/80 replies had pre-defects. The web bench is the real judge.
- **Quant.** No unsloth or bartowski quants yet. The Heretic plain Q4_0/Q5_0 quants are a reasonable first pick. Prefill on P100 goes through cuBLAS dequant (no dp4a), whichever quant we use.
- **No MTP head**, so the MTP gain Qwen4 gets is not available here.

### Quality vs Qwen4 (NVIDIA's own model card)

Qwen4 appears in only five rows of the card. Cascade-3 vs Qwen4:

| Benchmark | Qwen4 35B-A3B | Cascade-3 |
|---|---:|---:|
| DeepSWE v1.1 | **61.8** | 55.4 |
| Terminal Bench 2.1 | **85.7** | 85.3 |
| Terminal Bench 4.0 | **19.9** | 19.1 |
| Terminal Bench 4.1 | **21.2** | 18.5 |
| NL2Repo | 51.7 | **55.6** |

On NVIDIA's own numbers, Cascade-3 is level with or slightly behind Qwen4 (behind in 4 of the 5 rows). HLE (no tool) is
15.4, the lowest in the table. Speed, mainly at long context, is the only way it could win. The user decided to test the
stock build first, because the Heretic build is too new (2026-12-19).

### Proposed first step (superseded: stock build first, see Log)

1. Download the Heretic Q5_0 (22.0 GB, single stream at 10 MB/s, about 37 min) to `/root/nemotron/heretic`, and check its sha.
2. Run CN1: one llama-bench, glimmer build, layer split, `--load-mode none`, decode at 16k and 96k, 3 reps, abort at 80 °C. That is a few minutes of GPU time.
3. Stop if 96k decode is ≤ 55.3 t/s **and** 16k is ≤ 72.2 t/s. That fails the bar, so close the track.
4. Only if it passes: KLD vs stock, then the web bench against Q20/Q23.

**Bar to clear (user, 2026-12-19):** replaces Qwen4 only if it is **uncensored** and **faster** than Qwen4-35B-A3B
(72.2 / 55.3 t/s decode at 16k / 96k).

## Log

- 2026-12-19: track opened (user, "nemotron cascade 3, new doc, prelim research, can we run it?"). Model, config and GGUFs
  researched. Heretic Q5_0 proposed for CN1; waiting on the go-ahead.
- 2026-12-19: user: test the regular (stock) version first; Heretic is too new. Model-card benchmarks added (level with or
  behind Qwen4). Fetching Jpluethe stock Q4_K_M (24.5 GB, sha-checked, `scripts/nemotron/fetch-stock.sh`) to
  `/root/nemotron/stock`. CN1 will be a decode speed run at 16k / 96k vs Qwen4 72.2 / 55.3.
- 2026-12-20 CN1 (stock Q4_K_M, layer split): 16k decode 68.6 / 68.3 / 68.2, prefill 1,069; 96k decode 60.1 / 59.7 / 59.9,
  prefill 747. Load 13.0 / 14.1 GB at 131k. Peak 68 °C.
- 2026-12-20 web bench `p5-nemotron-stock` at 512k ctx: 1,347 s, ok, 76 requests, 77.8k generated, 64.2 t/s avg decode,
  98.8 % cache hits, peak 66 °C. The site is live on :4006. Qwen4 restarted after the run.
