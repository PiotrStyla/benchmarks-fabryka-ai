#!/usr/bin/env bash
# GPQA Diamond for SlayerLab/Wrobel-1.7B-SFT: bash wrobel.sh [--limit N]
# Serves the model with vLLM 0.34.0, scores it with lm-eval 0.4.13 (local-chat-completions) and, for a full run,
# writes results/wrobel-1.7b-sft.jsonl.gz from the samples. Needs HF_TOKEN with consent to the gated
# Idavidrein/gpqa dataset, one CUDA GPU (12 GB of VRAM is enough) and uv.
#
# Settings: the model card gives no GPQA settings, so its recommended inference parameters apply (as in the IFEval
# benchmark): enable_thinking=False, greedy, repetition_penalty=1.05, and 8192 output tokens, the budget of the
# 8192 rows here. Task: gpqa_diamond_cot_zeroshot (task version 2.2), dataset revision pinned as in run.sh; 0-shot
# CoT with the chat template. The non-thinking template is a copy of the checkpoint's chat_template.jinja with the
# enable_thinking default flipped to false (the checkpoint defaults it to true; vLLM 0.34.0 has no
# --chat-template-kwargs). DTYPE defaults to float16: the row in results/ ran on an RTX 2080 Ti (Turing), which has
# no bf16 matmul path; on Ampere or newer DTYPE=bfloat16 is the setting of the other rows.
set -euo pipefail
: "${HF_TOKEN:?set HF_TOKEN (GPQA is gated)}"

LIMIT=()
if [[ "${1:-}" == "--limit" ]]; then LIMIT=(--limit "${2:?--limit needs N}"); fi

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-$HERE/.venv}"
VLLM_VENV="${VENV_VLLM:-$HERE/.venv-vllm}"
OUT="${OUT_DIR:-$HERE/out}/wrobel-1.7b-sft-8192"
TASK_DIR="$OUT/tasks"

MODEL_REPO="SlayerLab/Wrobel-1.7B-SFT"
MODEL_REVISION="8ad9e71dfc1ee58a111acb1ec3c444c11af39a3c"  # as in run.sh
DATASET_REV="83022cefff930aea54f654c0b282e74b9eeda5c6"
VLLM_VERSION="0.34.0"       # first release with Lfm3ForCausalLM, as in the other Wrobel scripts
LM_EVAL_VERSION="0.4.13"    # the version of the published GPQA rows; the repo pin elsewhere is 0.4.9.1
MAX_GEN_TOKS="${MAX_GEN_TOKS:-8192}"
DTYPE="${DTYPE:-float16}"

command -v uv >/dev/null || python3 -m pip install -q uv
[[ -d "$VENV" ]] || uv venv --python 3.12 "$VENV"
[[ -d "$VLLM_VENV" ]] || uv venv --python 3.12 "$VLLM_VENV"
if [[ ! -f "$VENV/bin/lm_eval" ]]; then
  uv pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.0"
  # accelerate: the hf backend imports it (not a core lm-eval dependency); aiohttp, tqdm, tenacity, requests:
  # the api backend (local-chat-completions) needs them (lm-eval[api]).
  uv pip install --python "$VENV/bin/python" "lm-eval==$LM_EVAL_VERSION" "transformers==5.22.1" huggingface_hub \
    accelerate aiohttp tqdm tenacity requests
fi
if [[ ! -x "$VLLM_VENV/bin/vllm" ]]; then
  uv pip install --python "$VLLM_VENV/bin/python" "vllm==$VLLM_VERSION"
fi
mkdir -p "$TASK_DIR"

WEIGHTS="$("$VENV/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL_REPO', revision='$MODEL_REVISION'))")"
TEMPLATE="$OUT/chat_template_nothink.jinja"
sed 's/enable_thinking | default(true)/enable_thinking | default(false)/' "$WEIGHTS/chat_template.jinja" > "$TEMPLATE"
grep -q 'enable_thinking | default(false)' "$TEMPLATE" || { echo "chat template: enable_thinking default not found" >&2; exit 1; }

# Pin the dataset revision at run time, as in run.sh: the stock task has no `revision`.
STOCK="$("$VENV/bin/python" -c 'import os, lm_eval; print(os.path.join(os.path.dirname(lm_eval.__file__), "tasks/gpqa/cot_zeroshot/gpqa_diamond_cot_zeroshot.yaml"))')"
cat > "$TASK_DIR/gpqa_diamond_cot_zeroshot_pinned.yaml" <<YAML
include: $STOCK
task: gpqa_diamond_cot_zeroshot_pinned
dataset_kwargs:
  revision: $DATASET_REV
YAML

"$VLLM_VENV/bin/vllm" serve "$MODEL_REPO" --revision "$MODEL_REVISION" --served-model-name wrobel \
  --dtype "$DTYPE" --max-model-len 16384 --trust-remote-code --chat-template "$TEMPLATE" \
  --generation-config vllm --override-generation-config '{"repetition_penalty": 1.05}' \
  --gpu-memory-utilization 0.85 --port 8000 > "$OUT/vllm-wrobel.log" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null || true' EXIT

echo "waiting for vLLM (log: $OUT/vllm-wrobel.log)"
for _ in $(seq 1 60); do
  curl -sf http://127.0.0.1:8000/health >/dev/null && break
  kill -0 $VPID 2>/dev/null || { tail -40 "$OUT/vllm-wrobel.log"; exit 1; }
  sleep 5
done
curl -sf http://127.0.0.1:8000/health >/dev/null || { echo "vLLM did not start" >&2; tail -30 "$OUT/vllm-wrobel.log"; exit 1; }

# repetition_penalty is forwarded in the chat-completions payload (local-chat-completions passes unknown
# gen_kwargs through), and the server's generation defaults carry it as well.
"$VENV/bin/lm_eval" \
  --model local-chat-completions \
  --model_args "model=wrobel,base_url=http://127.0.0.1:8000/v1/chat/completions,num_concurrent=${CONCURRENCY:-16},tokenized_requests=False" \
  --apply_chat_template \
  --include_path "$TASK_DIR" --tasks gpqa_diamond_cot_zeroshot_pinned \
  --gen_kwargs "max_gen_toks=$MAX_GEN_TOKS,do_sample=false,temperature=0.0,repetition_penalty=1.05" \
  --log_samples --output_path "$OUT" "${LIMIT[@]}"

if [[ ${#LIMIT[@]} -eq 0 ]]; then
  "$VENV/bin/python" "$HERE/scripts/samples_to_flags.py" "$OUT"/wrobel/samples_*.jsonl "$HERE/results/wrobel-1.7b-sft.jsonl.gz"
fi
