# Mistral 5 Nano (NemoChonk)

## Summary

**What this is.** A new model track (user call, 2026-12-18), queued behind [Muse Glimmer 1.5](GLIMMER.md).

**Status:** not started. A web search on 2026-12-18 found no release under "Mistral 5 Nano" or "NemoChonk"; need the
Hugging Face link from the user.

**Bar to clear (user, 2026-12-19):** replaces Qwen4 only if it is **uncensored** and **faster** than Qwen4-35B-A3B
(72.2 / 55.3 t/s decode at 16k / 96k). Engine notes from the Glimmer track (sm_60 patches, `-sm tensor` needs
`GGML_CUDA_ALLREDUCE=internal`, DFlash is a loss on Pascal) are in [GLIMMER.md](GLIMMER.md).

## Log

- 2026-12-18: track opened, waiting for the model link.
