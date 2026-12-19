#!/usr/bin/env bash
# Serves SlayerLab/Wrobel-1.7B-SFT with vLLM for the run.sh of ifbench, ifstruct and multi-if (model-id
# wrobel-1.7b-sft): bash vllm_wrobel.sh. One GPU is enough (bf16 weights are 3.5 GB; IFEval and IFStruct ran on
# an RTX 3060 12 GB); DATA_PARALLEL=N serves one copy on each of N GPUs behind the same address. Listens on
# 127.0.0.1:8000 only, served model name "wrobel". No token needed.
#
# The model card gives no IFBench/IFStruct evaluation settings; we use its recommended inference parameters, as in
# the IFEval run (research/benchmarks/ifeval/wrobel.sh): enable_thinking=False (non-thinking SFT checkpoint) and
# repetition_penalty 1.05 to stop greedy newline loops. The checkpoint's chat_template.jinja defaults
# enable_thinking to true, and vLLM 0.34.0 has no --chat-template-kwargs, so the script serves a copy with the
# default flipped to false (--chat-template). --generation-config vllm: no sampling defaults from a model
# generation config; the harnesses send only temperature and max_tokens, so repetition_penalty is set here and
# top_p stays vLLM's 1.0 (unused: greedy).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${VLLM_WROBEL_VENV:-$HERE/.venv-vllm-wrobel}"
WORK="${WORK_DIR:-$HERE/out}"

MODEL_REPO="SlayerLab/Wrobel-1.7B-SFT"
MODEL_REVISION="8ad9e71dfc1ee58a111acb1ec3c444c11af39a3c"  # as in research/benchmarks/ifeval/wrobel.sh
VLLM_VERSION="0.34.0"  # the first release with Lfm3ForCausalLM, as in vllm_lfm3.sh

command -v uv >/dev/null || python3 -m pip install -q uv
[[ -d "$VENV" ]] || uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" "vllm==$VLLM_VERSION"

mkdir -p "$WORK"
TEMPLATE="$WORK/chat_template_nothink.jinja"
curl -sfL "https://huggingface.co/$MODEL_REPO/raw/$MODEL_REVISION/chat_template.jinja" -o "$TEMPLATE.src"
sed 's/enable_thinking | default(true)/enable_thinking | default(false)/' "$TEMPLATE.src" > "$TEMPLATE"
grep -q 'enable_thinking | default(false)' "$TEMPLATE" || { echo "chat template: enable_thinking default not found" >&2; exit 1; }

# 8192 tokens: the longest IFStruct prompt with the template is 3165 tokens, plus 4096 output tokens. Multi-IF
# needs more for its three turns (MAX_MODEL_LEN=65536 on a larger GPU).
exec "$VENV/bin/vllm" serve "$MODEL_REPO" --revision "$MODEL_REVISION" --served-model-name wrobel \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len "${MAX_MODEL_LEN:-8192}" \
  --trust-remote-code --chat-template "$TEMPLATE" \
  --generation-config vllm --override-generation-config '{"repetition_penalty": 1.05}' \
  --data-parallel-size "${DATA_PARALLEL:-1}" --gpu-memory-utilization "${GPU_UTIL:-0.85}" --seed 0
