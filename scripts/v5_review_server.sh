#!/bin/bash
set -euo pipefail
d="$PWD/artifacts/v5-language-sft-5k-v1/local-inference"
lib="$d/noble/usr/lib/x86_64-linux-gnu"
bin="$d/runtime/llama-b12810"
cd "$bin"
exec "$lib/ld-linux-x86-64.so.2" --library-path "$lib:$bin:$d/runtime/cudart-llama-b12810-bin-ubuntu-cuda-12.8-x64" "$bin/llama-server" -m "$d/Qwen3-4B-Q4_K_M.gguf" -ngl 99 -c 4096 -np 1 -t 4 -b 512 -ub 256 --host 127.0.0.1 --port 18923 --cache-ram 0 --no-ui --no-warmup
