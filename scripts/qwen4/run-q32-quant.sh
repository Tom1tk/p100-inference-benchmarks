#!/usr/bin/env bash
# Q32 step 2: requant AtomicChat Q8_0 (scale-1.8) -> routed experts Q4_0 (blk 0-39 gate/up/down), everything else as production:
# attention/shared/router stay Q8_0 (copied), MTP layer 40 stays Q8_0, PLE Q5_0 (as our Q4_K_M). Q4_0/Q8_0 = the fork's
# fp16 no-dp4a matvec path (mmvq-h1.cu). CPU only, in its own scope capped at 6 GB so it can't touch the serve's RAM.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IN=/root/qwen4/atomic/q32stage/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf  # shard 2 = production Q5_0 PLE (q32-ple-shard.py); requantising the PLE needs 82 GB of f32
OUT=/root/qwen4/atomic/Qwen4-35B-A3B-Uncensored-AD-Q4_0X.gguf
systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 nice \
  /root/wisp-v552/build-p100/bin/llama-quantize --allow-requantize --imatrix /root/qwen4/calib/q32-imatrix.gguf \
    --tensor-type 'blk\.([0-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps=q4_0' --tensor-type per_layer_token_embd=q5_0 --tensor-type 'blk\.[0-9]+\.(indexer\.[kq]_proj|ple_conv1d)=bf16' \
    $IN $OUT Q8_0 4 > logs/qwen4/q32-quant.log 2>&1
grep -E 'model size|quant size' logs/qwen4/q32-quant.log; ls -l $OUT; sha256sum $OUT
