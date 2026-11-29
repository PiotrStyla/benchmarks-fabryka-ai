\# MCP-Atlas



MCP-Atlas evaluates how well AI agents use tools to complete real-world tasks, across 36 Model Context Protocol (MCP)

servers in a reproducible Docker sandbox. Benchmark by Scale AI.



\- Harness: \[scaleapi/mcp-atlas](https://github.com/scaleapi/mcp-atlas) — 36 MCP servers, \~307 tools, 500 tasks in the

full public set.

\- Data: full public set of 500 tasks; tasks requiring API keys or servers absent from the public template are skipped

for that run (not scored).

\- Metric: pass@0.75 — share of tasks where the agent reaches the goal state within the step limit, judged by an LLM

judge against the task's acceptance criteria. Result in percent.

\- Reference: LFM3-1.7B model card reports 32.57% (full 36/36 servers, Gemini judge, 256 turns, thinking on, BF16 vLLM).



\## Results



| model | score | stderr | n | judge | date |

|---|---|---|---|---|---|

| Bielik 11B v3.1, own vLLM (`bielik-11b-v3.1-vllm`) | 0.60 | 0.35 | 500 | MiMo 2.6 Pro | 2026-11-24 |

| Slayer 1B 1.08 (`slayer1b-1.08`) | null: base model without chat template or tool-calling format; serving endpoint

rejects requests with tools (HTTP 400) | - | 0 | - | 2026-11-24 |

| LFM3-1.7B, model card | 32.57 | - | - | Gemini-3.1-pro-preview (card) | card |



Bielik's 0.60% is a lower bound, not a skill measurement: only 20 of 36 MCP servers were available (no API keys), so

\~90% of tasks were impossible before the model acted. 30 of 500 tasks were complete at all in this environment. Slayer

1B cannot run the benchmark for the same architectural reason it cannot run any agentic benchmark: no chat template, no

tool-call format.



LFM3-1.7B was not measured by the Bench Team. A Colab diagnostic run on 100 tasks (batch 0) gave 3.0% pass@0.75 (2/10

solvable tasks), but this is not publishable: 20/36 servers, MiMo 2.6 Pro judge instead of Gemini, 64 turns instead of

256, thinking off, T4 + transformers fp16 instead of BF16 vLLM.



\## Deviations



\- \*\*MCP servers:\*\* 20/36 available (only those without API keys). 75 tasks require keys; 15 reference servers absent

from the public template.

\- \*\*Turn limit:\*\* 64 vs. 256 on the card. 33 timeouts observed, including 4 solvable tasks.

\- \*\*Thinking:\*\* disabled (speed on T4); card presumably uses thinking on.

\- \*\*Judge:\*\* MiMo 2.6 Pro vs. Gemini-3.1-pro-preview on the card. Self-judge comparison on Bielik: MiMo 0.60% vs. 1.00%

— the judge can change the result \~1.7×.

\- \*\*Sampling:\*\* temperature \~0.2 (server default) vs. 0.6 / top\_p 0.95 on the card.

\- \*\*Serving:\*\* T4 + transformers fp16 vs. BF16 vLLM on the card.

\- \*\*Scope:\*\* 100 tasks (batch 0) for the LFM3 diagnostic; Bielik ran the full 500.



Because of these deviations, the Bielik and LFM3-diagnostic numbers are \*\*not directly comparable\*\* with the card's

32.57%. Bielik's 0.60% on 500 tasks is a floor measurement.



\## Reproduce



```bash

\# 1. Start the MCP-Atlas harness (Docker sandbox with 20 public MCP servers)

bash run.sh up



\# 2. Run Bielik 11B v3.1 on own vLLM (48 GB GPU)

HF\_TOKEN=hf\_... bash vllm.sh

bash run.sh bielik-11b-v3.1-vllm



\# 3. Write the null result for Slayer 1B (base model, cannot be served with tools)

bash run.sh slayer1b-1.08



\# 4. Summarize results

python summarize.py

```



&#x20;--limit 5 runs only the first 5 tasks and writes to out/limit/. No API key is needed for the null result or for

&#x20;summarize.py on existing outputs.



&#x20;Files: run.sh (harness lifecycle + runner), summarize.py (score aggregation), vllm.sh (Bielik serving). The repo holds

&#x20;no dataset text or task images; they are pulled by the harness at run time.



&#x20;Provenance



&#x20;Run date: 2026-11-24. Bielik server: vLLM 0.34.0 on NVIDIA RTX 6000 Ada Generation, bfloat16, tool-call and reasoning

&#x20;parsers from speakleash/bielik-tools. Every request carried seed 20261119.

