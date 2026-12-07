#!/usr/bin/env bash
# AtomicChat Qwen4-35B-A3B-Uncensored AD-Q4_K_M, all tests in series (user, 2026-12-07): Q21 KLD -> Q22 depth -> Q23 web bench.
# Commits and pushes after each step. Q22/Q23 skip if the model won't load (Q21 FAILED).
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
A=/root/qwen4/atomic/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf
push() { git add -A results logs scripts sites 2>/dev/null; git commit -qm "$1"; git push -q; }
./scripts/qwen4/run-q21-kld.sh; push "Q21: AtomicChat uncensored KLD (raw)"
grep -q '^atomic-wisp-ub512,FAILED' results/q21-kld.csv && { echo "=== Q21 failed to run, stopping ==="; exit 1; }
./scripts/qwen4/run-q22-depth.sh; push "Q22: AtomicChat uncensored depth check (raw)"
grep -q '^96000,' results/q22-depth.csv || { echo "=== 96k did not complete, stopping before web bench ==="; exit 1; }
GGML_CUDA_P2P=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CTX=102400 ./scripts/run-web-bench.sh wisp "$A" tensor p5-qwen4-atomic 4 \
    -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off --fit off -ub 1024 -b 2048 -kvu -ctxcp 4 -sps 0.9 --cache-ram 2048 -np 2
