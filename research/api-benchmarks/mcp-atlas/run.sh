#!/usr/bin/env bash
# MCP-Atlas for one model: bash run.sh <model-id> [--limit N]
#   bielik-11b-v3.1  through the Fabryka AI API (needs FABRYKA_API_KEY)
#   slayer1b-1.08    through an OpenAI-compatible endpoint with tool calling (SLAYER_BASE_URL, e.g. vLLM);
#                    without SLAYER_BASE_URL the script records the model as unsupported (score: null)
# Install/setup happens on first run. The run needs Docker (the 36 MCP servers run in the sandbox image) and
# at least 10 GB of RAM for Docker; see README "Reproduce".
set -euo pipefail
export PYTHONUTF8=1

MODEL="${1:?usage: bash run.sh <model-id> [--limit N]}"
shift
LIMIT=""
if [[ "${1:-}" == "--limit" ]]; then LIMIT="${2:?--limit needs N}"; fi

HERE="$(cd "$(dirname "$0")" && pwd)"
RESULT_ID="${RESULT_ID:-$MODEL}"
OUT="${OUT_DIR:-$HERE/out}/$RESULT_ID"
RESULTS="${RESULTS_DIR:-$HERE/results}"

# Pinned versions of the official harness (see README "Sources").
MCP_ATLAS_REPO="https://github.com/scaleapi/mcp-atlas"
MCP_ATLAS_COMMIT="f8c0e6e8adf0b76a70cc706ad0bb9f96252728eb"
MCP_ATLAS_IMAGE="ghcr.io/scaleapi/mcp-atlas:1.2.8"
MCP_ATLAS_DATA_REVISION="8c563b55d7c967755f474299848049834d624617"
MCP_ATLAS_DATA_SHA256="2d7bc052f14cbcb3b8294293481053f7111d256f9c9deaa96f3ff632d19958d0"
MCP_ATLAS_DATA_URL="https://huggingface.co/datasets/ScaleAI/MCP-Atlas/resolve/${MCP_ATLAS_DATA_REVISION}/MCP-Atlas.parquet"

HARNESS_DIR="${HARNESS_DIR:-$HERE/.harness}"
VENV="${VENV:-$HERE/.venv}"
SANDBOX_PORT="${SANDBOX_PORT:-1984}"
HARNESS_PORT="${HARNESS_PORT:-3001}"
CONCURRENCY="${CONCURRENCY:-5}"

NUM_TASKS=()
JUDGE_ARGS=()
if [[ -n "$LIMIT" ]]; then
  NUM_TASKS=(--num-tasks "$LIMIT")
  JUDGE_ARGS=(--num-tasks "$LIMIT")
fi

die() { echo "ERROR: $*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# --- model dispatch ---------------------------------------------------------------------------------
case "$MODEL" in
  bielik-11b-v3.1)
    if [[ -n "${BIELIK_BASE_URL:-}" ]]; then
      # Self-hosted OpenAI-compatible endpoint (vLLM serving the pinned checkpoint); no Fabryka key needed.
      API_MODEL="${API_MODEL:-bielik}"
      LLM_API_KEY="${BIELIK_API_KEY:-EMPTY}"
      LLM_BASE_URL="$BIELIK_BASE_URL"
    else
      : "${FABRYKA_API_KEY:?set FABRYKA_API_KEY (https://fabryka.ai/platform) or BIELIK_BASE_URL for a self-hosted endpoint}"
      API_MODEL="${API_MODEL:-bielik-11b-v3.1}"
      LLM_API_KEY="$FABRYKA_API_KEY"
      # LiteLLM in the harness appends /v1/chat/completions, so the base URL has no /v1 suffix.
      LLM_BASE_URL="${LLM_BASE_URL:-https://fabryka.ai}"
    fi
    ;;
  slayer1b-1.08)
    if [[ -n "${SLAYER_BASE_URL:-}" ]]; then
      API_MODEL="${API_MODEL:-slayer1b-1.08}"
      LLM_API_KEY="${SLAYER_API_KEY:-EMPTY}"
      LLM_BASE_URL="$SLAYER_BASE_URL"
    else
      # A base model without a chat template, no tool calling and a 4,096-token context cannot run this
      # benchmark; METHODOLOGY records such a model as score: null instead of cutting the benchmark to fit.
      RESULT="$RESULTS/$RESULT_ID"
      mkdir -p "$(dirname "$RESULT")"
      if [[ -n "$LIMIT" ]]; then
        RESULT="$OUT/$RESULT_ID-limit$LIMIT"
        mkdir -p "$OUT"
      fi
      cat > "$RESULT.json" <<EOF
{
  "benchmark": "MCP-Atlas",
  "model": "$MODEL",
  "metric": "pass_rate_0.75",
  "score": null,
  "stderr": null,
  "n": 0,
  "date": "$(date +%F)",
  "harness": "https://github.com/scaleapi/mcp-atlas @ $MCP_ATLAS_COMMIT (sandbox ghcr.io/scaleapi/mcp-atlas:1.2.8)",
  "data": "https://huggingface.co/datasets/ScaleAI/MCP-Atlas @ $MCP_ATLAS_DATA_REVISION",
  "settings": {"coverage_threshold": 0.75},
  "other_metrics": {},
  "deviations": "Slayer 1B 1.08 is a base model without a chat template or tool calling and a 4096-token context; its tokenizer has no chat template and config.json has no model_type, so standard serving stacks (and the MCP-Atlas harness) cannot load it, and the instruct repository has no weights. It cannot run MCP-Atlas. See README.md, Deviations."
}
EOF
      echo "Wrote $RESULT.json (score: null, unsupported model). See README.md, Deviations."
      exit 0
    fi
    ;;
  *)
    echo "unknown model-id: $MODEL (bielik-11b-v3.1 | slayer1b-1.08)" >&2
    exit 2
    ;;
esac

# --- prerequisites ----------------------------------------------------------------------------------
for command in docker git npm python3 curl; do have "$command" || die "'$command' not found on PATH"; done
docker info >/dev/null 2>&1 || die "Docker daemon not reachable (needs Docker with >= 10 GB RAM)"

# --- pinned harness checkout -------------------------------------------------------------------------
if [[ ! -d "$HARNESS_DIR/.git" ]]; then
  echo "==> Cloning $MCP_ATLAS_REPO @ $MCP_ATLAS_COMMIT"
  git clone "$MCP_ATLAS_REPO" "$HARNESS_DIR"
fi
git -C "$HARNESS_DIR" fetch origin "$MCP_ATLAS_COMMIT" >/dev/null 2>&1 || true
if [[ "$(git -C "$HARNESS_DIR" rev-parse HEAD)" != "$MCP_ATLAS_COMMIT" ]]; then
  if ! git -C "$HARNESS_DIR" checkout -q "$MCP_ATLAS_COMMIT" 2>/dev/null; then
    die "cannot check out MCP-Atlas commit $MCP_ATLAS_COMMIT in $HARNESS_DIR"
  fi
fi

# --- python env -------------------------------------------------------------------------------------
if [[ ! -x "$VENV/bin/python" ]]; then
  echo "==> Creating $VENV"
  python3 -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install -q -r "$HARNESS_DIR/requirements.txt" pyarrow
"$VENV/bin/python" -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 13), f"need Python 3.10-3.13, got {sys.version}"'
"$VENV/bin/python" -c 'import aiohttp, pandas, pyarrow' || die "python deps incomplete in $VENV"

# --- node deps + sandbox image ------------------------------------------------------------------------
if [[ ! -d "$HARNESS_DIR/services/agent-harness/node_modules" ]]; then
  echo "==> Installing agent-harness (npm)"
  npm --prefix "$HARNESS_DIR/services/agent-harness" install --no-audit --no-fund
fi
if ! docker image inspect "$MCP_ATLAS_IMAGE" >/dev/null 2>&1; then
  echo "==> Pulling sandbox image $MCP_ATLAS_IMAGE (several GB, one-time)"
  docker pull "$MCP_ATLAS_IMAGE"
fi
docker tag "$MCP_ATLAS_IMAGE" agent-environment:latest

# --- per-run .env (never committed; secrets stay in the environment) -----------------------------------
ENV_FILE="$HARNESS_DIR/.env"
{
  echo "LLM_API_KEY=$LLM_API_KEY"
  echo "LLM_BASE_URL=$LLM_BASE_URL"
  echo "MCP_SANDBOX_URL=http://localhost:$SANDBOX_PORT"
  echo "PORT=$HARNESS_PORT"
  if grep -q '^SANDBOX_AUTH_TOKEN=.' "$ENV_FILE" 2>/dev/null; then
    grep '^SANDBOX_AUTH_TOKEN=' "$ENV_FILE"
  else
    echo "SANDBOX_AUTH_TOKEN=$("$VENV/bin/python" -c 'import secrets; print(secrets.token_hex(32))')"
  fi
  # API keys for the key-gated MCP servers; empty values leave those servers disabled (a documented deviation).
  for name in ENABLED_SERVERS AIRTABLE_API_KEY ALCHEMY_API_KEY BRAVE_API_KEY E2B_API_KEY EXA_API_KEY \
              GITHUB_TOKEN GOOGLE_MAPS_API_KEY GOOGLE_CLIENT_ID GOOGLE_CLIENT_SECRET GOOGLE_REFRESH_TOKEN \
              LARA_ACCESS_KEY_ID LARA_ACCESS_KEY_SECRET NPS_API_KEY MONGODB_CONNECTION_STRING NOTION_TOKEN \
              OXYLABS_USERNAME OXYLABS_PASSWORD SLACK_MCP_XOXC_TOKEN SLACK_MCP_XOXD_TOKEN \
              TWELVE_DATA_API_KEY WEATHER_API_KEY; do
    if [[ -n "${!name:-}" ]]; then echo "$name=${!name}"; fi
  done
  # Judge: EVAL_LLM_* overrides the scorer default (gemini/gemini-3.1-pro-preview).
  for name in EVAL_LLM_MODEL EVAL_LLM_API_KEY EVAL_LLM_BASE_URL; do
    if [[ -n "${!name:-}" ]]; then echo "$name=${!name}"; fi
  done
} > "$ENV_FILE"

# --- pinned task set (CSV from the parquet at the pinned revision) --------------------------------------
mkdir -p "$OUT"
date +%F > "$OUT/run_started"
TASKS_CSV="$OUT/tasks.csv"
echo "==> Preparing task set @ $MCP_ATLAS_DATA_REVISION"
"$VENV/bin/python" - "$MCP_ATLAS_DATA_URL" "$TASKS_CSV" "$MCP_ATLAS_DATA_SHA256" <<'PY'
import hashlib, sys, urllib.request, pathlib
import pandas as pd
url, target, expected_sha256 = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
parquet = target.with_suffix(".parquet")
if not parquet.exists():
    urllib.request.urlretrieve(url, parquet)
digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
if digest != expected_sha256:
    sys.exit(f"parquet sha256 mismatch: got {digest}, expected {expected_sha256}")
df = pd.read_parquet(parquet)[["TASK", "PROMPT", "ENABLED_TOOLS", "GTFA_CLAIMS"]]
df.to_csv(target, index=False)
print(f"wrote {target} ({len(df)} tasks, parquet sha256 ok)")
PY

# --- agent run + claim scoring (official harness, official settings) -----------------------------------
echo "==> Running MCP-Atlas: model=$API_MODEL concurrency=$CONCURRENCY"
EXTRA=(--input "$TASKS_CSV" --concurrency "$CONCURRENCY")
if [[ "${SKIP_HEALTH_CHECK:-0}" == "1" ]]; then
  EXTRA+=(--skip-health-check)
fi
if [[ -n "${EXTRA_LLM_PARAMS:-}" ]]; then
  EXTRA+=(--extra-llm-params "$EXTRA_LLM_PARAMS")
fi
if [[ -n "${SYSTEM_PROMPT_FILE:-}" ]]; then
  EXTRA+=(--system-prompt "$(cat "$SYSTEM_PROMPT_FILE")")
fi
(cd "$HARNESS_DIR" && PYTHON="$VENV/bin/python" bash run_all.sh \
  --model "$API_MODEL" --output "$OUT/outputs.csv" "${EXTRA[@]}" "${NUM_TASKS[@]}")

echo "==> Scoring claims with the official judge"
# score_claims.py reads the judge from the process environment (not from the harness .env); export it here.
while IFS='=' read -r name value; do export "$name=$value"; done < <(grep -E '^EVAL_LLM_' "$ENV_FILE" || true)
"$VENV/bin/python" "$HARNESS_DIR/services/scoring/score_claims.py" \
  --groundtruth-file "$TASKS_CSV" \
  --model-file "$OUT/outputs.csv" \
  --model-name "$RESULT_ID" \
  --output-dir "$OUT/score" \
  "${JUDGE_ARGS[@]}"

# --- result files in the repository format -------------------------------------------------------------
if [[ -n "$LIMIT" ]]; then
  "$VENV/bin/python" "$HERE/summarize.py" "$OUT/score" "$RESULTS/$RESULT_ID" --limit "$LIMIT"
else
  "$VENV/bin/python" "$HERE/summarize.py" "$OUT/score" "$RESULTS/$RESULT_ID"
fi
