# MCP-Atlas

Tool-use competency on realistic multi-step workflows: an agent must complete 500 tasks against 36 real MCP
servers running in a Docker sandbox, and an LLM-as-judge scores how much of each task's ground-truth claims the
final answer covers.

- Paper: [Bandi et al. 2026, MCP-Atlas: A Large-Scale Benchmark for Tool-Use Competency with Real MCP Servers](https://arxiv.org/abs/2602.00933)
- Harness: [scaleapi/mcp-atlas](https://github.com/scaleapi/mcp-atlas) @
  `f8c0e6e8adf0b76a70cc706ad0bb9f96252728eb` (TypeScript agent harness on port 3001, `services/scoring/score_claims.py`
  claim-coverage judge; sandbox image `ghcr.io/scaleapi/mcp-atlas:1.2.8`, index digest
  `sha256:c80b62e579d81561d8aa0894cca761037ec016c37f8545107a7ea56f55150aea`)
- Data: [ScaleAI/MCP-Atlas](https://huggingface.co/datasets/ScaleAI/MCP-Atlas) @
  `8c563b55d7c967755f474299848049834d624617`, 500 tasks (full public set); parquet SHA-256
  `2d7bc052f14cbcb3b8294293481053f7111d256f9c9deaa96f3ff632d19958d0`
- Metric: `pass_rate_0.75` - share of tasks whose claim coverage is at least 0.75, percent; `stderr` is
  `100 * sqrt(p * (1 - p) / n)` with `p` as a fraction
- Settings: up to 256 agent turns and 100 tool calls per task, 5 tasks in parallel, 1800 s per-task timeout; judge
  `gemini/gemini-3.1-pro-preview` through LiteLLM; sampling from the provider unless `EXTRA_LLM_PARAMS` is set
  (the LFM3-1.7B card used temperature 0.6, top_p 0.95)
- Extra services: Docker sandbox (36 MCP servers, 8-10 GB RAM), judge API, and API keys/seed data for the
  key-gated MCP servers (see Deviations)

## Results

| model | how it runs | score | stderr | n | date |
|---|---|---|---|---|---|
| Bielik 11B v3.1 (`bielik-11b-v3.1`) | self-hosted RTX 5090, vLLM 0.32, bf16, bielik-tools parser; 20/36 MCP servers; MiMo v2.6 Pro judge | 0.60 | 0.35 | 500 | 2026-11-23 |
| Slayer 1B 1.08 (`slayer1b-1.08`) | unsupported: base model, no chat template or tool calling, 4096-token context | null | - | 0 | 2026-11-23 |
| LFM3-1.7B (reported, not measured here) | LFM3-1.7B model card, "Benchmarks" table | 32.57 | - | - | - |

The LFM3-1.7B row is the reference reported by the model card; it is not a measurement from this directory. The
Bielik 11B v3.1 row was measured on a rented RTX 5090 with the model self-hosted in vLLM (see Deviations); its
claims were scored by an independent judge (MiMo v2.6 Pro). It is **not comparable** with the LFM3-1.7B card's
32.57 because only the 20 keyless MCP servers were available and the judge is not the default one. No public
Slayer 1B checkpoint supports tool calling (1.08b-Instruct weights are unpublished), so Slayer is recorded as
unsupported rather than scored on a cut-down set.

## Deviations

- **Key-gated MCP servers are off without their API keys and seed data.** The public task set references 16
  servers that need credentials (11 only a key, 5 also seeded data: Airtable, Google Calendar, Notion, MongoDB,
  Slack). With the default 20 keyless servers only 30 of 500 tasks have all their tools available, and the
  stock pre-flight health check fails; a reduced run needs `SKIP_HEALTH_CHECK=1` and is not comparable with the
  leaderboard or the LFM3-1.7B card. The .env variables are listed in `env.template` in the pinned checkout and
  the seed data is described in its `data_exports/README.md`.
- **Dataset/harness drift.** 85 of 500 tasks (17%) reference tools from four servers that are absent from the
  public server template in the pinned checkout: `rijksmuseum-server` (49 tasks), `balldontlie` (19),
  `f1-mcp-server` (11), `anili` (10). Even a full-credentials run is therefore not strictly leaderboard-comparable;
  the drift is upstream of this directory.
- **The LFM3-1.7B card's 32.57 cannot be reproduced exactly.** The card publishes only the turn limit (256),
  sampling (temperature 0.6, top_p 0.95), BF16 vLLM and the full 262144-token context. It does not publish the
  harness commit, sandbox image, judge model, subset or number of attempts, and it reports no stderr.
- **A partial LFM3-1.7B diagnostic is not published.** One 100-task batch was completed on a free Colab T4
  (2026-11-24) with `transformers==5.23.0` (vLLM 0.34 needs CUDA 13), `max_turns=64`, the 20 keyless servers and
  the custom prompt: 67/100 tasks were valid (33 task timeouts), 3/100 passed at `pass_rate_0.75` (4.5% of valid),
  mean coverage 3.17%. A full 500-task run would take roughly 17-18 h on T4; the LFM3 row in the table therefore
  stays the card-reported value.
- **The measured Bielik row is a reduced, self-hosted run.** It used the default 20 keyless MCP servers (16
  key-gated servers disabled, so only 30 of 500 tasks have all their tools available), a self-hosted BF16 model on
  one RTX 5090, and a custom exploration system prompt (the harness default is no system prompt). It is a first
  measurement of the integration, not a leaderboard result.
- **Judge substitution.** `score_claims.py` calls an OpenAI-compatible judge with `response_format: json_schema`;
  a judge that does not support structured output silently scores claims as not fulfilled. The published result
  was scored by **MiMo v2.6 Pro** through the Xiaomi MiMo API (`EVAL_LLM_MODEL=mimo-v2.6-pro`,
  `EVAL_LLM_BASE_URL=https://api.xiaomimimo.com`, `json_schema` supported), with judge outputs capped at 1024
  tokens and model responses truncated to 8000 characters. An earlier scoring pass used the same Bielik instance
  as the judge (`EVAL_LLM_MODEL=bielik`, local vLLM) and gave 1.00 (stderr 0.44) on the identical responses; the
  published 0.60 (stderr 0.35) comes from the independent judge. Neither is the default
  `gemini/gemini-3.1-pro-preview`, so the number is not leaderboard-comparable.
- **Self-hosted backend and native sandbox.** The model was served with vLLM 0.32 on RTX 5090 (32 GB), BF16,
  `--max-model-len 32768`, `--gpu-memory-utilization 0.92`, and the official
  [bielik-tools](https://github.com/speakleash/bielik-tools) parser at commit
  `2bcd696d5f1d8bee0c4821e3b8c9c666c075ae09` (`--enable-auto-tool-choice --tool-call-parser bielik`); the agent
  harness used the local OpenAI-compatible endpoint (`LLM_BASE_URL=http://127.0.0.1:8000`). The MCP sandbox ran
  natively on the same host instead of the Docker image: `/data` and the pinned repositories were replicated, and
  uvx servers were pinned to `mcp<2` because today's PyPI resolves mcp 2.x against servers written for 1.x.
- **Fabryka AI adds a provider system prompt.** As documented for IFEval, the platform's Bielik template adds a
  provider system prompt (about 1000 tokens, in Polish, with the current date) that cannot be switched off through
  the API; that applies to API runs, not to the self-hosted vLLM run above.
- **Sampling defaults.** The agent harness forwards only model, messages and tool definitions by default. To use
  the card's sampling, pass `EXTRA_LLM_PARAMS='{"temperature": 0.6, "top_p": 0.95}'`; otherwise the provider
  defaults apply.
- **LFM3-1.7B was not re-run here.** Its row is the number published in the LFM3-1.7B model card, as the issue
  specifies; it was not measured with this directory's harness, server set, judge or system prompt.
- **Slayer 1B 1.08 is a base model and cannot be served for this benchmark.** Verified 2026-11-23: the tokenizer
  has no chat template and no BOS/EOS tokens; `config.json` has no `model_type`, so `AutoConfig` (and therefore
  vLLM/transformers serving) rejects it - it loads only through the repo's custom `common/slayer_model.py`; the
  context is 4096 tokens, and the tool definitions alone are already 2823 tokens for a typical task. The
  `Slayer1B-1.08b-Instruct` repository contains only a README, no weights. A raw-prompt probe asking for one
  `<tool_call>` JSON produced no valid tool call. `run.sh slayer1b-1.08` therefore writes a `score: null` result
  with that reason, unless `SLAYER_BASE_URL` points at an endpoint that can serve a tool-calling Slayer
  checkpoint; the benchmark is not cut down to fit the model.

## Reproduce

The agent run needs Docker (the sandbox image is Linux-only, 8-10 GB RAM, ~10 GB disk) and a model endpoint.
Two ways to provide the model:

**Through the Fabryka AI API** (the default `run.sh bielik-11b-v3.1` path):

```bash
export FABRYKA_API_KEY=...          # https://fabryka.ai/platform
export EVAL_LLM_MODEL=...           # judge; must support response_format json_schema
export EVAL_LLM_API_KEY=...
export EVAL_LLM_BASE_URL=https://... # origin only, no /v1
bash run.sh bielik-11b-v3.1         # full 500-task set
bash run.sh bielik-11b-v3.1 --limit 5   # smoke test; writes out/, never results/
```

**Self-hosted with vLLM** (the setup behind the measured row): serve the pinned checkpoint with the official
[bielik-tools](https://github.com/speakleash/bielik-tools) parser at commit
`2bcd696d5f1d8bee0c4821e3b8c9c666c075ae09`, then point `run.sh` at it. The system prompt that was used is
`prompt.txt`; it is a deviation from the harness default (no system prompt).

```bash
vllm serve speakleash/Bielik-11B-v3.1-Instruct \
  --revision d6e755d356ad418d0f0e30b8c428db267415ddb9 \
  --served-model-name bielik \
  --enable-auto-tool-choice \
  --tool-parser-plugin ./tools/bielik_vllm_tool_parser.py \
  --tool-call-parser bielik \
  --max-model-len 32768 --gpu-memory-utilization 0.92 --port 8000

BIELIK_BASE_URL=http://127.0.0.1:8000 SYSTEM_PROMPT_FILE=prompt.txt \
EVAL_LLM_MODEL=mimo-v2.6-pro EVAL_LLM_API_KEY=... EVAL_LLM_BASE_URL=https://api.xiaomimimo.com \
bash run.sh bielik-11b-v3.1
```

The published result used MiMo v2.6 Pro as the judge; the self-judge variant
(`EVAL_LLM_MODEL=bielik EVAL_LLM_API_KEY=EMPTY EVAL_LLM_BASE_URL=http://127.0.0.1:8000`) gave 1.00 (stderr 0.44)
on the identical responses.

`run.sh` clones the pinned MCP-Atlas checkout into `.harness/`, starts the sandbox and the agent harness, builds the
pinned task CSV from the parquet revision, runs the agent, scores the claims and writes
`results/<model-id>.json` plus `results/<model-id>.jsonl.gz`. Raw output stays in `out/` (ignored). Export the
key-gated server variables from `env.template` first for a full-fidelity run; without them set
`SKIP_HEALTH_CHECK=1`.

The numbers in this directory must come from a run of this script; the `--limit` summary goes to
`out/<model-id>/<model-id>-limit<N>.*` so a smoke test never replaces a published result.
