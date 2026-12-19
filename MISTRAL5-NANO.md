# Mistral 5 Nano (NemoChonk)

## Summary

**What this is.** A new model track (user call, 2026-12-18), queued behind [Muse Glimmer 1.5](GLIMMER.md).

**Status: parked by the replacement bar (2026-12-19), no runs.** Found: [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(released 2026-12-17 with NemoChonk Flash 422B; Mistral 5 Ecosystem Open-Weight License).

| | |
|---|---|
| Type | MoE, 95B total, ~7B active (Qwen4: 35B / 3B active) |
| Shape (`params.json`) | 72 layers, dim 3072, 16 Q / 1 KV heads, head_dim 256, vocab 262,144, 1M ctx, DSA sparse attention |
| Quants (unsloth) | UD-IQ2_XXS 26.8, UD-Q2_K_XL 38.3, UD-IQ3_XXS 41.4, UD-Q3_K_XL 49.9, UD-Q4_K_XL ~53 GB; MTP head 3.5-5 GB |
| Uncensored | AtomicChat repo has only the mmproj so far (2026-12-19); mudler Uncensored APEX 39.5-52.9 GB; Xylolabs, Heretic, OBLITERATED, aimlapi variants |

Why it fails "uncensored and faster": ~2.3x Qwen4's active weights per token caps decode near ~30 t/s even fully in VRAM
(Qwen4: 72 t/s); only a 2-bit stock quant fits in 32 GB, so any sane uncensored quant needs 10-25 GB of experts in
pinned RAM on the CPU (expected ~10-15 t/s). Cheapest look if wanted anyway: mudler Uncensored APEX-I-Mini (39.5 GB).

**Bar to clear (user, 2026-12-19):** replaces Qwen4 only if it is **uncensored** and **faster** than Qwen4-35B-A3B
(72.2 / 55.3 t/s decode at 16k / 96k). Engine notes from the Glimmer track (sm_60 patches, `-sm tensor` needs
`GGML_CUDA_ALLREDUCE=internal`, DFlash is a loss on Pascal) are in [GLIMMER.md](GLIMMER.md).

## Log

- 2026-12-18: track opened, waiting for the model link.
- 2026-12-19: model found and sized; parked by the uncensored-and-faster bar, user asked whether it fits.
