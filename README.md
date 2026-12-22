# Dual Tesla P100: serving benchmarks

**Goal:** the best model possible on this rig, served as fast as possible at the best quality the hardware allows,
for real coding work through opencode. The deliverable is one `llama-server` command (and the service that runs it).

## Sign-off (2026-12-22)

**This repo is finished.** The two P100s have been sold and removed, and the work moves to a pair of V100s in
[v100-inference-benchmarks](https://github.com/Tom1tk/v100-inference-benchmarks).

Where the rig ended up: **Qwen4-35B-A3B (uncensored, Q4_K_M) with 128k context and vision, at 72.2 t/s decode at 16k and
55.3 at 96k, 1,133 t/s prefill, and a 799 s opencode web bench.** That is two 2016 cards with no dp4a at 200 W each.
Along the way they also ran Qwen3.8-27B, Gemma 4 QAT, Muse Glimmer 1.5 and Nemotron Cascade-3.

Everything below was measured on the P100s and stays as history. Good cards. Thanks for the tokens.

---

Rig (until 2026-12-22): two Tesla P100 16 GB (sm_60, no dp4a, P2P over PCIe), 200 W cap per card, slow HDDs (nothing served from disk).
When a better model arrives it gets its own document and Q/H/G-style run series; the previous model's document stays
as history.

**Agents: read [RUNBOOK.md](RUNBOOK.md) before running anything.** It has the hard limits (80 °C abort, electricity,
rule zero, one lever per run) and the procedure.

---

## Current best

**Qwen4-35B-A3B** (AtomicChat Uncensored, AD-Q4_K_M) on the wispoffates `p100-series-v5.52` fork, tensor split,
128k context with vision, hosted as `qwen4-atomic-vision.service`:
**72.2 t/s decode at 16k, 55.3 at 96k; 1,133 t/s prefill; 92.6 % prompt-cache hits in real use; opencode web bench
799 s.** The serve command, every number behind it, and open items are at the top of [QWEN4.md](QWEN4.md).

## Models

Each model has its own document: setup, serve command, quality gates and a chronological run journal. Model-specific
work and notes go there, not here.

| Model | Document | Runs | State | Best result |
|---|---|---|---|---|
| Muse Glimmer 1.5 30B | [GLIMMER.md](GLIMMER.md) | GL1-GL5 | Closed 2026-12-19, not adopted (uncensored Q4_K_M hosted briefly; Qwen4 site better, 2x slower) | 22.4 / 21.4 t/s decode at 16k / 96k, 1588 s web bench |
| Mistral 5 Nano (NemoChonk) | [MISTRAL5-NANO.md](MISTRAL5-NANO.md) | — | Parked 2026-12-19 (95B-A7B: too big for VRAM, can't beat Qwen4) | — |
| Nemotron-Labs Cascade-3 30B-A3B | [NEMOTRON-CASCADE3.md](NEMOTRON-CASCADE3.md) | — | Stock tested 2026-12-20: 68.4 / 59.9 t/s, web bench 1,347 s vs 799 (verbose) | — |
| **Qwen4-35B-A3B** | [QWEN4.md](QWEN4.md) | Q1- | **Best on P100**; not serving (P100s removed 2026-12-22); first model for V100 bring-up | 72.2 / 55.3 t/s decode at 16k / 96k, 799 s web bench |
| Gemma 4 QAT (12B, E4B) | [GEMMA4.md](GEMMA4.md) | G-series | Closed, superseded by Qwen4 | single card only; see doc |
| Qwen3.8-27B | [RESULTS.md](RESULTS.md), [HYPOTHESES.md](HYPOTHESES.md), [QUALITY-PLAN.md](QUALITY-PLAN.md) | H1-H67 | Closed, superseded by Gemma 4 | 47.5 / 33.1 t/s decode at 16k / 100k, 2136 s web bench |

## Shared documents

| File | What's in it |
|---|---|
| [V100.md](V100.md) | Pointer to the V100 successor repo |
| [RUNBOOK.md](RUNBOOK.md) | **Start here.** Procedure, safety, failure modes, git protocol, parked-by-rule-zero table |
| [WEB_BENCH.md](WEB_BENCH.md) | Opencode web bench procedure (the end-to-end real-task test for any model) |
| [METHODOLOGY.md](METHODOLOGY.md) | Hardware, engines, fixed parameters |
| [RUNLOG.md](RUNLOG.md) | Chronological: what ran, what broke, what changed |
| `Research/` | Deep dives |
| `results/`, `logs/`, `scripts/` | Run data, logs and telemetry, drivers. Per-model subfolders where they exist (`scripts/qwen4/`, `logs/qwen4/`) |

## Quick start

```bash
cd /root/p100-benchmarks
# The serving service holds both GPUs: check it is idle, stop it before any run, restart it afterwards.
curl -s localhost:8080/slots | grep -o '"is_processing":[a-z]*'
systemctl stop qwen4-atomic-vision
# ... run a driver from the current model's document ...
systemctl start qwen4-atomic-vision
```

Model loads take 4-8 minutes with no output; that is not a hang. Commit and push after every run, pass or fail.

## Prior knowledge

`/root/p100_inference_knowledge_handover.md` predates these builds. Its hardware facts are reliable; its performance
claims were treated as hypotheses (H1-H7) and several proved wrong. Verify, don't assume.
