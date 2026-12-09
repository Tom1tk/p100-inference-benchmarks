# Dual Tesla P100: serving benchmarks

Finding the fastest stable way to serve the best current open model on a dual Tesla P100 (sm_60) rig, for real
coding work through opencode. Each model gets its own track and document; when a better model arrives, it gets a new
one and the old track becomes history.

**Current model: Qwen4-35B-A3B** (AtomicChat Uncensored edit, scale 1.8), active since 2026-12-04. It superseded the
Qwen3.8-27B and Gemma 4 tracks. Its live state is the summary at the top of [QWEN4.md](QWEN4.md).

**Agents: read [RUNBOOK.md](RUNBOOK.md) before running anything.** It has the hard limits (80 °C abort, electricity,
rule zero) and the procedure.

---

## The current answer (Qwen4-35B-A3B)

Engine: [wispoffates/llama.cpp](https://github.com/wispoffates/llama.cpp) `p100-series-v5.52`, built at
`/root/wisp-v552/build-p100`. Hosted as `qwen4-atomic-vision.service` (enabled at boot, :8080, `MemoryMax=18G`,
no swap). Power cap 200 W per card.

```
GGML_CUDA_P2P=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
/root/wisp-v552/build-p100/bin/llama-server \
  -m /root/qwen4/atomic/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf \
  -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off --fit off \
  -sm tensor -ngl 999 -fa on -ub 1024 -b 2048 \
  -c 131072 -kvu -np 1 -ctxcp 4 -sps 0.9 --cache-ram 1024 \
  --mmproj /root/qwen4/atomic/mmproj-Qwen4-35B-A3B-F16.gguf \
  --jinja --host 0.0.0.0 --port 8080
```

| | Value | Run |
|---|---|---|
| Decode at 16k / 96k context | **72.2 / 55.3 t/s** (stock mainline at 16k: 43.2) | Q28, Q3 |
| Prefill at 16k / 96k | **1,133 / 1,062 t/s** (stock mainline: 459) | Q28, Q3 |
| Prompt-cache hit rate, real opencode use | **92.6 %** | hosting notes |
| Opencode web bench, 3 stages | **799 s, 3/3** | Q23 |
| Quality: fork vs stock mainline | KLD 0.0099, same top token 96.8 % | Q18 |
| Context | 128k with vision; 200k text-only (`qwen4-atomic-serve.service`) | Q25, Q24 |
| MTP | Off: it costs this fork 10-18 % | Q17b, Q29 |
| KV cache | f16: q8_0 / q4_0 cost 9 % of decode at 16k and 19 % at 96k | Q26b |

Rules specific to the Qwen4 track: no weights or engram on disk (slow HDDs, VRAM or pinned RAM only), and an 18 GB RAM
ceiling (anon + shmem) for model loads. See [QWEN4.md](QWEN4.md).

## Status

| Model track | State |
|---|---|
| **Qwen4-35B-A3B** | **Active.** Q1-Q31 done; Q32 (Q4_0 routed experts for the Pascal matvec path) in progress. Open items: RAM upgrade then a bigger prompt cache, 220 W after the plug-meter check ([QWEN4.md](QWEN4.md)) |
| Qwen3.8-27B | **Closed, superseded.** Best was 47.5 t/s decode at 16k, 33.1 at 100k, 2136 s web bench, on the Tom1tk/llama.cpp-Pascal fork plus MTP drafter (deleted). History in [RESULTS.md](RESULTS.md), [HYPOTHESES.md](HYPOTHESES.md) |
| Gemma 4 QAT | **Closed, superseded.** Files deleted 2026-12-09 ([GEMMA4.md](GEMMA4.md)) |

## Documents

| File | What's in it |
|---|---|
| [QWEN4.md](QWEN4.md) | **Active track.** Summary (serve config, headline numbers, open items), then a chronological journal of the Q-series |
| [RUNBOOK.md](RUNBOOK.md) | **Start here.** Procedure, safety, failure modes, git protocol, parked-by-rule-zero table |
| [WEB_BENCH.md](WEB_BENCH.md) | Opencode web bench procedure: port scheme, metrics, quality scoring |
| [RUNLOG.md](RUNLOG.md) | Chronological: what ran, what broke, what changed |
| [METHODOLOGY.md](METHODOLOGY.md) | Hardware, engines, fixed parameters (27B era; hardware facts still hold) |
| [RESULTS.md](RESULTS.md), [HYPOTHESES.md](HYPOTHESES.md), [QUALITY-PLAN.md](QUALITY-PLAN.md) | Qwen3.8-27B history: data, H1-H67, quality gate |
| [GEMMA4.md](GEMMA4.md) | Gemma 4 history: G-series runs |
| `Research/` | Deep dives from the 27B era |
| `results/` | Run data (`q*.csv`: Qwen4; `h*`/`raw/`: 27B; `g*`: Gemma 4) |
| `logs/qwen4/` | Qwen4 server logs, GPU telemetry, `serve-samples.csv` (live service analytics) |
| `scripts/qwen4/` | Qwen4 drivers: `run-q28-v552.sh` (depth A/B on the serve command), `run-q31-iq3s.sh` (KLD + speed for a candidate quant), `serve-stats.py` |

## Quick start

```bash
cd /root/p100-benchmarks
# The service holds both GPUs: check it is idle, then stop it before any run and restart it afterwards.
curl -s localhost:8080/slots | grep -o '"is_processing":[a-z]*'
systemctl stop qwen4-atomic-vision
# Depth A/B (16k and 96k fills) on the serve command; M / EXTRA override model / flags
BIN=/root/wisp-v552/build-p100/bin/llama-server TAG=<label> ./scripts/qwen4/run-q28-v552.sh
# KLD vs the production Q4_K_M, then the speed arm, for a candidate quant
CAND=<gguf> Q=<qNN> LABEL=<label> ./scripts/qwen4/run-q31-iq3s.sh
systemctl start qwen4-atomic-vision
```

Model loads take 4-8 minutes with no output; that is not a hang. Commit and push after every run, pass or fail.

## Prior knowledge

`/root/p100_inference_knowledge_handover.md` predates these builds. Its hardware facts are reliable; its performance
claims were treated as hypotheses (H1-H7) and several proved wrong. Verify, don't assume.
