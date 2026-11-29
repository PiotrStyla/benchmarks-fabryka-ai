#!/usr/bin/env bash
set -euo pipefail

# MCP-Atlas runner.
# Usage:
#   bash run.sh up                          # start the MCP-Atlas Docker harness
#   bash run.sh down                        # stop the harness
#   bash run.sh bielik-11b-v3.1-vllm        # run Bielik 11B v3.1 on own vLLM
#   bash run.sh slayer1b-1.08               # write null result (base model)
#   bash run.sh --limit 5 bielik-11b-v3.1-vllm   # smoke test, 5 tasks, writes to out/limit/
#   BASE_URL=http://localhost:8000 bash run.sh bielik-11b-v3.1-vllm   # point at another endpoint

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="$DIR/results"
OUT_DIR="$DIR/out"
LIMIT=0
MODEL=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --limit) LIMIT="$2"; shift 2 ;;
    up|down|bielik-11b-v3.1-vllm|slayer1b-1.08) MODEL="$1"; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$MODEL" ]]; then
  echo "Usage: $0 {up|down|bielik-11b-v3.1-vllm|slayer1b-1.08} [--limit N]" >&2
  exit 2
fi

mkdir -p "$RESULTS_DIR" "$OUT_DIR"

if [[ "$MODEL" == "up" ]]; then
  echo "Starting MCP-Atlas harness (Docker)..."
  # harness pulls the official scaleapi/mcp-atlas image and starts 20 public MCP servers
  docker compose up -d
  echo "Harness ready. Servers: 20/36 (no API keys)."
  exit 0
fi

if [[ "$MODEL" == "down" ]]; then
  echo "Stopping MCP-Atlas harness..."
  docker compose down
  exit 0
fi

BASE_URL="${BASE_URL:-http://localhost:8000}"

if [[ "$MODEL" == "slayer1b-1.08" ]]; then
  echo "Slayer 1B 1.08 is a base model without chat template or tool-calling format."
  echo "Serving endpoint rejects requests with tools (HTTP 400) — score: null."
  cat > "$RESULTS_DIR/slayer1b-1.08.json" <<EOF
{
  "model": "slayer1b-1.08",
  "benchmark": "mcp-atlas",
  "metric": "pass@0.75",
  "score": null,
  "stderr": null,
  "n": 0,
  "judge": null,
  "date": "$(date -u +%Y-%m-%d)",
  "reason": "base model without chat template or tool-calling format; serving endpoint rejects requests with tools (HTTP
400)",
  "servers": "20/36 (no API keys)",
  "turn_limit": 64,
  "thinking": false,
  "sampling": "temperature ~0.2",
  "serving": "T4 + transformers fp16",
  "note": "null, not zero — the model cannot syntactically make a tool call"
}
EOF
  echo "Wrote $RESULTS_DIR/slayer1b-1.08.json"
  exit 0
fi

# Bielik 11B v3.1 run against the harness at BASE_URL
echo "Running MCP-Atlas for $MODEL at $BASE_URL"
python "$DIR/summarize.py" \
  --base-url "$BASE_URL" \
  --model "$MODEL" \
  --servers 20/36 \
  --turn-limit 64 \
  --thinking off \
  --judge "MiMo 2.6 Pro" \
  ${LIMIT:+--limit $LIMIT} \
  --out "$RESULTS_DIR/bielik-11b-v3.1-vllm.jsonl.gz"

echo "Done. Results in $RESULTS_DIR/bielik-11b-v3.1-vllm.jsonl.gz"