#!/usr/bin/env bash
# IFEval for SlayerLab/Wrobel-1.7B-SFT on a rented GPU (10 GB of VRAM suffices; ran on an RTX 3060 12 GB),
# served by vLLM. `bash wrobel.sh [--limit N]`; `bash wrobel.sh --setup-only` only installs the two venvs.
#
# Settings from the model card, "Benchmarks": google/IFEval, all 541 prompts / 834 instructions,
# enable_thinking=False, greedy + repetition_penalty=1.05. The card sets no output limit other than the context;
# here the limit is 4096 output tokens (the SFT was trained at 4096). The checkpoint's chat template defaults
# enable_thinking to true; vLLM 0.34.0 has no --chat-template-kwargs, so the script serves a copy of the template
# with the default flipped to false, passed as --chat-template. task/utils.py scores the text after the last
# </think>; the non-thinking template puts none in the output.
set -euo pipefail
export PYTHONUTF8=1

LIMIT=()
SETUP_ONLY=0
case "${1:-}" in
  --limit) LIMIT=(--limit "${2:?--limit needs N}") ;;
  --setup-only) SETUP_ONLY=1 ;;
esac

HERE="$(cd "$(dirname "$0")" && pwd)"
# vLLM 0.34.0 is the first release with Lfm3ForCausalLM, as in lfm3.sh; it needs transformers 5.x, so its own venv.
VENV_VLLM="${VENV_VLLM_LFM3:-$HERE/.venv-vllm-lfm3}"
VENV="${VENV:-$HERE/.venv}"  # lm-eval, as in vllm.sh
OUT_DIR="${OUT_DIR:-$HERE/out}"

MODEL_REPO="SlayerLab/Wrobel-1.7B-SFT"
MODEL_REVISION="8ad9e71dfc1ee58a111acb1ec3c444c11af39a3c"
SERVED_NAME="wrobel-1.7b-sft"
VLLM_VERSION="0.34.0"
LM_EVAL_VERSION="0.4.9.1"
PORT=8002
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_GEN_TOKS="${MAX_GEN_TOKS:-4096}"

command -v uv >/dev/null || python3 -m pip install -q uv
[[ -d "$VENV_VLLM" ]] || uv venv --python 3.12 "$VENV_VLLM"
[[ -d "$VENV" ]] || uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV_VLLM/bin/python" "vllm==$VLLM_VERSION"
uv pip install --python "$VENV/bin/python" "lm-eval[ifeval,api]==$LM_EVAL_VERSION" "transformers==4.57.6"
"$VENV/bin/python" -c "import nltk; nltk.download('punkt_tab', quiet=True)"
[[ "$SETUP_ONLY" == 1 ]] && exit 0

mkdir -p "$OUT_DIR"
TEMPLATE="$OUT_DIR/chat_template_nothink.jinja"
curl -sfL "https://huggingface.co/$MODEL_REPO/raw/$MODEL_REVISION/chat_template.jinja" -o "$TEMPLATE.src"
sed 's/enable_thinking | default(true)/enable_thinking | default(false)/' "$TEMPLATE.src" > "$TEMPLATE"
grep -q 'enable_thinking | default(false)' "$TEMPLATE" || { echo "chat template: enable_thinking default not found" >&2; exit 1; }

"$VENV_VLLM/bin/vllm" serve "$MODEL_REPO" --revision "$MODEL_REVISION" \
  --served-model-name "$SERVED_NAME" --dtype bfloat16 --max-model-len "$MAX_MODEL_LEN" \
  --trust-remote-code --gpu-memory-utilization 0.85 --chat-template "$TEMPLATE" \
  --port "$PORT" > "$OUT_DIR/vllm-wrobel.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "waiting for vLLM (log: $OUT_DIR/vllm-wrobel.log)"
for _ in $(seq 1 180); do
  curl -sf "http://localhost:$PORT/health" >/dev/null && break
  kill -0 $VLLM_PID 2>/dev/null || { tail -30 "$OUT_DIR/vllm-wrobel.log"; exit 1; }
  sleep 10
done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "vLLM did not start in 30 min" >&2; exit 1; }

ID=wrobel-1.7b-sft
OPENAI_API_KEY=none "$VENV/bin/python" "$HERE/lm_eval_fabryka.py" \
  --model local-chat-completions \
  --model_args "model=$SERVED_NAME,base_url=http://localhost:$PORT/v1/chat/completions,num_concurrent=${CONCURRENCY:-16},tokenized_requests=False" \
  --apply_chat_template \
  --gen_kwargs "repetition_penalty=1.05,max_gen_toks=$MAX_GEN_TOKS" \
  --include_path "$HERE/task" --tasks ifeval_pinned \
  --log_samples --output_path "$OUT_DIR/$ID" --seed 1234 "${LIMIT[@]}"
"$VENV/bin/python" "$HERE/summarize.py" "$OUT_DIR/$ID" "${RESULTS_DIR:-$HERE/results}/$ID"
