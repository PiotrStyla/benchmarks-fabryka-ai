#!/usr/bin/env bash
set -euo pipefail

# Serve Bielik 11B v3.1 Instruct on own vLLM for MCP-Atlas.
# Usage: HF_TOKEN=hf_... bash vllm.sh
# Needs one GPU with at least 48 GB (tested on NVIDIA RTX 6000 Ada Generation).
# Serves on 127.0.0.1:8000 as model `bielik-11b-v3.1-vllm`.

MODEL="${MODEL:-speakleash/Bielik-11B-v3.1-Instruct}"
REVISION="${REVISION:-d6e755d356ad418d0f0e30b8c428db267415ddb9}"
PORT="${PORT:-8000}"

echo "Starting vLLM for $MODEL @ $REVISION on port $PORT (bfloat16, >=48 GB GPU)"

python -m vllm.entrypoints.api_server \
  --model "$MODEL" \
  --revision "$REVISION" \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --port "$PORT" \
  --host 127.0.0.1 \
  --tool-call-parser bielik \
  --reasoning-parser bielik \
  --seed 20261119 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90