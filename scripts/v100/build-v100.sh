#!/bin/bash
# V100 prep (2026-12-22): build llama.cpp trees for sm_70 without a GPU present.
# Stock mainline (worktree /root/v100-llama.cpp) + the current Qwen4 serve tree (wisp-v552), each in build-v100.
# -j4 max (build RAM rule). GGML_NATIVE=OFF so no host-CPU probing differs from the P100 builds' CPU flags.
set -u
for SRC in /root/v100-llama.cpp /root/wisp-v552; do
  echo "=== $SRC $(git -C $SRC log -1 --format=%h) $(date +%T)"
  cmake -S $SRC -B $SRC/build-v100 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
        -DGGML_NATIVE=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DLLAMA_CURL=OFF > $SRC/build-v100.cmake.log 2>&1 \
    || { echo "cmake failed: $SRC"; tail -5 $SRC/build-v100.cmake.log; continue; }
  nice cmake --build $SRC/build-v100 -j4 --target llama-server llama-bench llama-cli llama-perplexity > $SRC/build-v100.log 2>&1 \
    && echo "ok $SRC $(date +%T)" || { echo "BUILD FAILED $SRC"; grep -m5 -E "error" $SRC/build-v100.log; }
done
