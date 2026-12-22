# CLAUDE.md

Benchmark repo for serving the best model possible on a dual Tesla P100 rig, fastest at the best quality.
**Hardware swap: the P100s were removed 2026-12-22 (sold). Two V100s arrive in a few weeks. No GPUs until then; see
[V100.md](V100.md) (new repo: `/root/v100-benchmarks`).** The thermal and power limits below are P100 values. The user sets V100 limits at bring-up, so
don't load anything on the V100s before that.
Current model: **Qwen4-35B-A3B** ([QWEN4.md](QWEN4.md)), not serving (no GPUs). **A new model replaces it only if it
is uncensored and faster (user, 2026-12-19).** Muse Glimmer 1.5 (incl. uncensored) was not adopted ([GLIMMER.md](GLIMMER.md));
[Mistral 5 Nano](MISTRAL5-NANO.md) is parked (too big); [Nemotron Cascade-3](NEMOTRON-CASCADE3.md) stock was tested and is slower in real use. Each model has its own doc, listed in [README.md](README.md).
**Read [RUNBOOK.md](RUNBOOK.md) before running anything.** This file only
restates the rules that must never be re-derived from context.

## Hard limits

1. **Abort any run at 80 °C.** At 83 °C a P100 drops off the PCIe bus and needs
   a host reboot to come back, and the fan controller loses its reading and
   runs the fans at 100%.
2. **Every run costs the user real electricity.** Rule zero, asked of every arm,
   sweep and open hypothesis: **"do we really need to test this?"** A test earns
   its power only if it can change what goes in the serve command. Stop at the
   first "no": do we already know the answer / would either outcome change the
   command / is there a cheaper way to the same confidence / is this the
   smallest run that answers it. A hypothesis that fails rule zero is **parked
   with the reason** (RUNBOOK "Parked by rule zero"), never silently dropped.
   Then, before launching:
   - Prefer many short runs to few long ones.
   - Never re-measure a settled lever. Audit every arm against `results/` first
     and delete the ones that re-answer a closed question; cite the banked
     result as the control instead of re-taking it.
   - Abort early. If the conclusion is clear partway through, cancel the rest —
     and build that skip condition into the driver script so an unattended run
     stops itself.
   - Full detail and the worked example: RUNBOOK §2.1.
3. **Commit and push after every run, pass or fail.** A failed run is data.
4. **Don't change two variables at once.** One lever per run.

## Scope

- **PFlash is closed** — product, fork and technique. Do not reopen it.
- **DFlash2 v1 is excluded**; DFlash2 (v2) is in scope.
- Power cap is approved to **220 W per card, not 250 W**, and is gated on the
  user's own in-person PSU plug-meter check. Do not raise it unprompted.
- **Single card is dropped (user call, 2026-10-17).** It is not the use case: no
  1-card arms, no 1-card hypotheses. Earlier 1-card results (`UD-IQ3_S`, `-sm none`)
  stay in the record as history.
- **Qwen4-35B-A3B is the active model (user call, 2026-12-04)**: Q-series runs, both cards, all other rules apply.
  Never place weights or the engram on disk (slow HDDs); RAM ceiling 40 GB anon + shmem for the serve service (Q8_0 engram, Q34, 2026-12-14; container 64 GB, user budget ~44 GB of the host's 88; 32 GB from 2026-12-12; was 18 GB from 2026-12-07, 16 GB before, 14 GB before 2026-12-05). See [QWEN4.md](QWEN4.md).
- **Qwen3.8-27B (H-series) and Gemma 4 QAT (G-series) are closed**: Gemma 4 superseded the 27B, and Qwen4 superseded Gemma 4. Do not reopen them; their
  docs stay as history.
- **This repo is for benchmarks only.** Fork plans and design docs live in the
  fork repo (`docs/pascal/`), never here.

## Gotchas

- **Never edit a `.sh` file while a background job is executing it.** Bash reads
  scripts incrementally; the run corrupts and the file still passes `bash -n`.
- **`qwen4-atomic-vision.service` (Q25, 128k + mmproj; disabled at boot since 2026-12-09, start it by hand) or `qwen4-atomic-serve.service` (Q24, 200k text) holds both GPUs**, as would `glimmer-uncen-serve.service` (GLIMMER.md; stopped and disabled 2026-12-19, kept; conflicts with both Qwen4 units). Both use 0.0.0.0:8080 and `-np 1`. Both run base + `--ple` Q8_0 engram (Q34) and `--cache-ram 8192` under MemoryMax=40G (2026-12-14; the text unit is unmeasured at these settings) and MemorySwapMax=0 (user, 2026-12-08: 20G + 3 GB cache swapped the host when the container had 24 GB), and conflict with each other. Stop whichever is running before any benchmark run and restart it afterwards. Don't stop it while it is serving: check `/slots` first.
- Model loads take 4–8 minutes cold with no output. That is not a hang.
- Read the results CSV for progress, not the driver's stdout — the sweep script
  writes rows incrementally, but its summary block only prints at the end.
