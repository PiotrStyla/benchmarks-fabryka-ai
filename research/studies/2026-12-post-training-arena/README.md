# Study 2026-12: Post-training arena

**State: in progress.** Started December 2026. Companion to the [Fabryka Post-Training Arena](https://huggingface.co/spaces/SlayerLab/post-training-arena),
which collects SFT and RL runs from the whole team with their recipes, samplers and self-reported numbers. The Arena
is the public board; this study is the Benchmark Team's measurement of the same models with one protocol, our
result files and, where a result is merged, the [results page](../../../benchmarks/results/README.md). Arena numbers
are not copied into the results page.

## Question

Which post-training recipe (CPT, SFT, RL) on the ~1–1.7B models we train (Wrobel-1.7B, Slayer1B-1.10, SlayerQ-1B,
SlayLiq-1.7B) gets closest to Bielik 11B v3.1 on instruction following, tool use and the CodeSOTA 15 panel, and does
it beat its own base model?

What changes a decision: a recipe that beats its base beyond noise on the main metric (IFEval for instruction
following, the agent panel for tool use) without a CodeSOTA regression goes into the next training mix; a recipe within
noise of its base, or below it, does not.

## Models

Each model runs in its own configuration from the [evaluation methodology](../../../benchmarks/docs/methodology.md):
16-bit precision, its own chat template, its own sampling. A benchmark's README records the deviations. The base
models were measured in [2026-10-lm-eval-benchmarks](../2026-10-lm-eval-benchmarks/README.md) and
[2026-11-small-vs-large](../2026-11-small-vs-large/README.md); the Wrobel CPT model is measured against
LFM3-1.7B-Base with one BOS in [2026-12-wrobel-base (PR #385)](https://github.com/slayerlabs/benchmarks-fabryka-ai/pull/385).

| model | family / stage | on the Hub | configuration |
|---|---|---|---|
| Wrobel-1.7B-Preview | Wrobel-1.7B / CPT | `SlayerLab/Wrobel-1.7B-Preview` | base, no chat template; LFM3 architecture, 262 144 max positions (SFT trained at 4096); the base comparison is in 2026-12-wrobel-base (PR #385) |
| Wrobel-1.7B-SFT | Wrobel-1.7B / SFT | `SlayerLab/Wrobel-1.7B-SFT` | instruct; official LFM3 ChatML template, `enable_thinking=False`; bf16; Arena sampler temperature 0.30, top_p 0.90, repetition_penalty 1.08 |
| Wrobel-1.7B-RL-02 | Wrobel-1.7B / RL (RLOO + process rewards) | checkpoint `~/wrobel_rl/general02/run01/ckpt_final`; the Arena row points at `SlayerLab/Wrobel-1.7B-SFT` | same template; Arena sampler temperature 0.30, top_p 0.90, repetition_penalty 1.05; weights are not published on the Hub yet, so it cannot be re-measured until they are |
| Wroblex-1.7B-v0.1 | Wrobel-1.7B / SFT (legal) | `SlayerLab/Wroblex-1.7B-v0.1` | instruct SFT of Wrobel-1.7B-Preview, published 19.12.2026, not in the Arena yet |
| Slayer1B-1.10-Instruct-30.11 | Slayer1B-1.10 / SFT | `SlayerLab/Slayer1B-1.10-Instruct-30.11` | 1.07B, 4096-token context, ChatML with Hermes tools; Arena sampler temperature 0.20, top_p 0.90, repetition_penalty 1.12 |
| Slayer1B-1.10-Instruct-08.12 | Slayer1B-1.10 / SFT | `SlayerLab/Slayer1B-1.10-Instruct-08.12` | 1.07B, MHA, 16 384-token context (`RoPE theta = 2 000 000`), 120 368 SFT examples; same sampler |
| Slayer1B-1.10-Instruct-SFT-mix-v3 | Slayer1B-1.10 / SFT data mix | `SlayerLab/Slayer1B-1.10-Instruct-SFT-mix-v3` | SFT on `SlayerLab/slayer1b-sft-mix-v3` (Jakub Lewandowski); same sampler |
| SlayerQ-1B-SR1 | SlayerQ-1B / RL + logit KD | `SlayerLab/SlayerQ-1B-SR1` | 1.01B body + 248 320-token Qwen 3.5 embeddings; kept as a negative row (Arena: IFEval 15.34) |
| SlayLiq-1.7B | SlayLiq-1.7B / pretraining | `SlayerLab/SlayLiq-1.7B` | training in progress; a checkpoint is measured only when a task names its step |

Reference models, already measured: LFM3-1.7B Instruct (our reference instruct model), Bielik 11B v3.1 Instruct (the
large reference), Bielik 1.5B v3.0 Instruct (small reference), Slayer 1B 1.09 (base), LFM3-1.7B-Base and
Qwen3.5-0.8B-Base.

## Benchmarks

State on 19.12.2026. The list follows the three Arena panels (Instruct & Agents, Function Calling, CodeSOTA 15) so
both tables show the same columns. "Directory ready" means the benchmark has a directory under
[`research/benchmarks/`](../../benchmarks/README.md) with merged reference rows; the post-training models are not
measured in this repo yet. Some models have self-reported Arena numbers (guides 01–07 in the Space); they are listed
here only as context and are not published until they pass a task's review path. `LiveCodeBench Pro 25Q2`,
`AA-LCR` and `AA-Omniscience` are not in the Arena panels and stay in
[2026-11-small-vs-large](../2026-11-small-vs-large/README.md).

### Instruct and agents

| # | benchmark | directory | task | state |
|---|---|---|---|---|
| 1 | IFEval | [`ifeval`](../../benchmarks/ifeval/README.md) | — | planned, directory ready; the Arena has Wrobel-1.7B-SFT 66.54 (self-reported, guide 07) |
| 2 | IFBench | [`ifbench`](../../benchmarks/ifbench/README.md) | — | planned, directory ready |
| 3 | IFStruct | [`ifstruct`](../../benchmarks/ifstruct/README.md) | — | planned, directory ready |
| 4 | Multi-IF | [`multi-if`](../../benchmarks/multi-if/README.md) | — | planned, directory ready |
| 5 | GPQA Diamond | [`gpqa-diamond`](../../benchmarks/gpqa-diamond/README.md) | — | planned, directory ready |
| 6 | Humanity's Last Exam | [`hle`](../../benchmarks/hle/README.md) | — | planned, directory ready |
| 7 | LiveCodeBench v6 | [`livecodebench-v6`](../../benchmarks/livecodebench-v6/README.md) | — | planned, directory ready |
| 8 | SciCode | [`scicode`](../../benchmarks/scicode/README.md) | — | planned, directory ready |
| 9 | RULER 128K | [`ruler-128k`](../../benchmarks/ruler-128k/README.md) | — | planned, directory ready; the Slayer 1.12 rows are exploratory |
| 10 | BFCL V4 | [`bfcl-v4`](../../benchmarks/bfcl-v4/README.md) | — | planned, directory ready |
| 11 | ToolSandbox | [`toolsandbox`](../../benchmarks/toolsandbox/README.md) | — | planned, directory ready |
| 12 | Terminal-Bench 2.1 | [`terminal-bench-2-1`](../../benchmarks/terminal-bench-2-1/README.md) | — | planned, directory ready |
| 13 | AutomationBench | [`automationbench`](../../benchmarks/automationbench/README.md) | — | planned, directory ready |

### Function calling

BFCL V4 and ToolSandbox are above; the panel adds one benchmark that does not exist in this repo yet.

| # | benchmark | directory | task | state |
|---|---|---|---|---|
| 14 | Agent Panel (Fabryka, 48 tasks, PL/EN) | — | #388 | planned, needs `research/benchmarks/agent-panel/`; the harness and task set are not in this repo yet (asked for in #388) |

### CodeSOTA 15 (log-likelihood)

Measured through the CodeSOTA runner ([`benchmarks/BENCHMARKS.md`](../../../benchmarks/BENCHMARKS.md)) or the frozen
protocol of 2026-10-lm-eval-benchmarks; WikiText-2 is bits per byte and stays out of the percentage average. The
Wrobel-1.7B-SFT row of the Arena (15/15, lm-eval 0.4.13, 0-shot) is self-reported.

| # | benchmark | benchmark ID | task | state |
|---|---|---|---|---|
| 15 | MultiBLiMP (Polish) | `multiblimp-pl` | — | planned; runner implemented |
| 16 | ARC-Easy | `arc-easy` | — | planned; runner implemented |
| 17 | ARC-Challenge | `arc-challenge` | — | planned; runner implemented |
| 18 | MathQA | `mathqa` | — | planned; runner implemented |
| 19 | HellaSwag | `hellaswag` | — | planned; runner implemented |
| 20 | PIQA | `piqa` | — | planned; runner implemented |
| 21 | WinoGrande | `winogrande` | — | planned; runner implemented |
| 22 | Social IQa | `social-iqa` | — | planned; runner implemented |
| 23 | WSC273 | `wsc273` | — | planned; runner implemented |
| 24 | EWoK | `ewok` | — | planned; runner not implemented (own code in the 2026-10 study) |
| 25 | MedMCQA | `medmcqa` | — | planned; runner implemented |
| 26 | PubMedQA | `pubmedqa` | — | planned; runner implemented |
| 27 | LAMBADA (OpenAI) | `lambada` | — | planned; runner implemented |
| 28 | WikiText-2 (bpb ↓) | `wikitext-2` | — | planned; runner implemented |
| 29 | BLiMP | `blimp` | — | planned; runner not implemented (own code in the 2026-10 study) |

## Hypotheses and thresholds

No study-level hypothesis was written before the first Arena numbers existed, so comparisons across the whole study
are exploratory and say so. A benchmark that writes its own threshold before running keeps it in its `PROTOCOL.md`,
as in the 2026-11 study. The Arena's `verified` level (same harness, public weights and a `results_*.json`) is the
minimum for a row to enter the results page; `community-repro` and `self-reported` rows stay in the Arena.
The Fabryka AI API is the compute for API models (`bielik-11b-v3.1`, `bielik-11b-v3.2` with tool calling, verified
on 19.12.2026); Agent Panel runs on it for the Bielik rows and on our vLLM for the small models.

## Board

Tasks of this study carry the label `study:post-training-arena`. Agent Panel is #388; the remaining rows still need
issue numbers on the board and the `task` column above stays `—` until they exist.

## Conclusion

Not written yet: the study is in progress.
