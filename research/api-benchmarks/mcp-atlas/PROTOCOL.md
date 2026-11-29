\# MCP-Atlas — measurement plan



Benchmark: MCP-Atlas (Scale AI), tool-use competency across 36 real MCP servers in a Docker sandbox.

Priorities source: `benchmarks/docs/research-priorities.md`, item 9 ("MCP-Atlas").

Refs: issue #290.



\## Goal



Measure Bielik 11B v3.1 and Slayer 1B on MCP-Atlas with the harness pinned at a fixed commit, record every deviation

from the model card setup, and publish results with standard errors. Slayer 1B is expected to be `score: null` (base

model, no chat template, no tool-calling format).



\## Environment



\- Harness: `scaleapi/mcp-atlas` @ pinned commit (see `run.sh`).

\- Servers: 36 MCP servers in Docker; only the 20 that need no API keys are available in this run. 75 tasks require keys;

15 reference servers absent from the public template. Tasks touching unavailable servers are skipped, not scored as

failures.

\- Turn limit: 64 (card: 256).

\- Thinking: disabled (T4 speed).

\- Sampling: temperature \~0.2 (server default); card uses 0.6 / top\_p 0.95.

\- Serving: Bielik on own vLLM (RTX 6000 Ada, bfloat16) via `vllm.sh`; tool-call and reasoning parsers from

speakleash/bielik-tools.

\- Judge: MiMo 2.6 Pro (card: Gemini-3.1-pro-preview).

\- Prompt: custom system prompt (not the card's default).

\- Seed: 20261119 on every request.

\- Scope: Bielik — full 500 tasks. LFM3 diagnostic — 100 tasks (batch 0), not published.



\## Metric



pass@0.75: share of tasks where the agent reaches the goal state within the step limit, judged by the LLM judge against

acceptance criteria. Result in percent.



Standard error: `stderr = sqrt(p (1 - p) / n)` for pass/fail tasks.



\## Expected outcomes per model



| model | expected result | reason |

|---|---|---|

| Bielik 11B v3.1 | 0.60% ± 0.35, n=500 | full run, 20/36 servers |

| Bielik 11B v3.1 (same 100 as LFM3 diag) | 0/100 pass | n too small for a verdict |

| Slayer 1B 1.08 | null | base model, no chat template / tool format |

| LFM3-1.7B | card only (32.57) | not measured by Bench Team |



\## Deviations from the card (recorded, not corrected)



1\. 20/36 servers instead of 36/36 (\~90% of tasks impossible).

2\. 64 turns instead of 256 (33 timeouts, including 4 solvable tasks).

3\. Thinking off instead of on.

4\. MiMo 2.6 Pro judge instead of Gemini-3.1-pro-preview.

5\. Temperature \~0.2 instead of 0.6 / top\_p 0.95.

6\. T4 + transformers fp16 instead of BF16 vLLM.

7\. 100-task diagnostic for LFM3 instead of full 500.



Because of these, Bielik's 0.60% and the LFM3 diagnostic 3.0% are lower-bound / diagnostic numbers, not

leaderboard-comparable with the card's 32.57%.



\## Files



\- `run.sh` — harness lifecycle, runner, null-result writer.

\- `vllm.sh` — Bielik serving on own vLLM.

\- `summarize.py` — score aggregation from `results/<model-id>.jsonl.gz`.

\- `results/` — per-model `.jsonl.gz` outputs (git-ignored except `.gitignore`).

