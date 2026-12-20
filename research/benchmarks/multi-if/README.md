# Multi-IF

Whether a model keeps following instructions over a three-turn conversation in eight languages: each turn adds
IFEval-style instructions (length, format, keywords, language, ...) on top of the earlier ones, and every turn's
answer is checked by the harness's rule-based verifiers, without a judge model.

- Paper: [Multi-IF: Benchmarking LLMs on Multi-Turn and Multilingual Instructions Following](https://arxiv.org/abs/2410.15553)
- Harness: [facebookresearch/Multi-IF](https://github.com/facebookresearch/Multi-IF) @
  `1cdb53ed18499ad729e0766e5d3099dd5344406f` (`multi_turn_instruct_following_eval_api.py`, `metrics.py`), with
  `patch_api_client.py` (see Deviations)
- Data: [facebook/Multi-IF](https://huggingface.co/datasets/facebook/Multi-IF) @
  `0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa`, `multiIF_20241018.csv` (sha256
  `6c588af031fe67b17c535b9ba0ccc14a1b9d77b4faf88c294f83aaa5a3000018`): 4501 conversations; 4501 have a second
  turn and 4445 a third, so 13447 scored turns
- Metric: per turn, the harness's `all_languages_overall` (mean of prompt-level strict, instruction-level strict,
  prompt-level loose and instruction-level loose over all languages); the score is the mean over the three turns,
  as in the paper's Fig. 1 ("average ... across all languages and across all turns"). Per-turn values, the four
  components and per-language results are in `other_metrics`
- Settings: three turns, 1 trial, seed 20261119. Bielik: its own sampling (temperature 0.3, top_p 1.0) in the main
  row, the LFM3-1.7B card's (temperature 0.6, top_p 0.95) in the second; up to 8192 new tokens per turn. LFM3-1.7B:
  the card's settings, reasoning on, up to 32768 new tokens per turn. Wrobel-1.7B-SFT: its recommended inference
  parameters, as in the IFEval run — greedy, repetition_penalty 1.05 (set on the server), non-thinking template,
  up to 4096 new tokens per turn. Slayer: greedy, up to 1280 new tokens per turn, raw text
- Extra services: none

## Results

| model | score | stderr | n | date |
|---|---|---|---|---|
| Bielik 11B v3.1, own vLLM, own sampling (`bielik-11b-v3.1-vllm-t0.3`) | 48.58 | 0.43 | 13447 | 2026-11-28 |
| Bielik 11B v3.1, own vLLM, LFM3-1.7B card sampling (`bielik-11b-v3.1-vllm`) | 48.66 | 0.44 | 13447 | 2026-11-19 |
| Wrobel 1.7B SFT, own vLLM, greedy + repetition_penalty 1.05, 4096 tokens (`wrobel-1.7b-sft`) | 53.49 | 0.44 | 13447 | 2026-12-20 |
| LFM3-1.7B, own vLLM, card settings (`lfm3-1.7b`) | 89.10 | 0.31 | 13447 | 2026-11-28 |
| Slayer 1B, step 60000 (`slayer1b-60000`) | null | null | 0 | 2026-11-19 |
| LFM3-1.7B, model card | 89.10 | | | |

`n` counts scored turns; `n_conversations` in the results files is 4501.

The two Bielik rows differ only in sampling. Temperature 0.3 against 0.6 changes the score by −0.08 points (turns 1
to 3: 62.32, 45.95, 37.48); paired over the 13447 scored turns the difference is −0.05 ± 0.37 (cluster bootstrap
over conversations), within noise.

Our LFM3-1.7B run matches the card's 89.10 with the turn aggregation below (turns 1 to 3: 94.51, 88.85, 83.93).
22 of its 13447 turns are scored as failed (2, 6 and 14 in turns 1 to 3): in each, the reasoning did not reach
`</think>` within 32768 tokens, the server returned no answer, and the harness marked the turn `exception`; the
later turns of those conversations count as failed too (Deviations, "Failed requests are scored as failed").

Bielik's overall with the card's sampling falls with each turn: 62.21, 46.32 and 37.44 for turns 1 to 3;
prompt-level strict falls from 56.39 to 29.95 and 15.28, while instruction-level strict stays between 64.33 and
56.54. All 13447 requests of both Bielik runs got an answer (no turn scored as failed).
By language, turn 1 ranges from 68.78 (English) to 54.03 (Russian).

Wrobel-1.7B-SFT scores 53.49, above both Bielik rows and below LFM3-1.7B. Its overall falls faster than Bielik's
across the three turns: 68.03, 52.00 and 40.44; prompt-level strict falls from 62.70 to 35.88 and 18.13, while
instruction-level strict stays between 69.88 and 59.26. By language, turn 1 ranges from 73.06 (English) to 60.62
(Russian); turn 3 from 48.21 (English) to 26.74 (Russian). 1671 of the 13447 answers (499, 549 and 623 in turns 1
to 3) run into the 4096-token limit; all 13447 scored turns have an answer (no turn scored as failed, no empty
answer).

Trivial answers do not score 0 here: repeating the turn's instruction scores 28.73 prompt-level strict in turn 1,
the model's own answers shuffled across conversations of the same language 10.89, and an empty answer 0.00.
Bielik's 56.39 is above all three (McNemar against the shuffled answers: p below 1e-160 in each of the three turns).

Slayer has no score: the run was stopped after 2 of 3 turns for compute budget (turn 3 ran at about 10 conversations
per minute), so `results/slayer1b-60000.json` has `score: null` and no `.jsonl.gz`. Its `other_metrics` hold the
all-languages and per-language overall of turns 1 and 2, re-scored by `summarize.py --stopped` with the harness's
`metrics.py` from the answers the harness wrote during the run (turn 1: 23.67 over 4501 conversations, turn 2: 15.82
over 4500). One turn-2 request (a Hindi conversation) did not fit in Slayer's context window and was rejected; it is
counted in `turn_2_context_exceeded` (1) and is not in turn 2's N or accuracy (see Deviations). There is no
trivial-answer comparison for the stopped run.

Each line of `results/<model-id>.jsonl.gz` holds one scored turn: the conversation key, turn, language, the strict
and loose verdicts per instruction, whether the turn was scored as failed because a request failed, and the raw
`output`.

## Deviations

- **Turn aggregation.** The LFM3-1.7B card reports one Multi-IF number and does not state how turns are
  aggregated. We use the mean over the three turns of the harness's `all_languages_overall`, the aggregate of the
  paper's Fig. 1; the per-turn values are in `other_metrics`.
- **Failed requests are scored as failed.** A turn whose request failed (harness status other than `success`) has
  no model answer, and the harness would score its error text. `summarize.py` scores that turn and the later turns
  of the same conversation with an empty answer, i.e. as failed, in the full N, and counts them per turn. The 56
  conversations without a third turn have no turn-3 request (the harness marks the row `exception`) and are outside
  turn 3's N, as in `metrics.py`.
- **Standard error.** Turns of one conversation are not independent, so the stderr comes from a cluster bootstrap
  over conversations (all three turns together), 1000 resamples, seed 20261119.
- **Scoring is not fully deterministic.** The harness's language checks call `langdetect.detect`, and nothing in
  the harness at the pinned commit sets `DetectorFactory.seed`, which langdetect needs for repeatable results.
  Re-scoring the same answers with the harness's `metrics.py` moved turn scores by up to 0.013 points against the
  metric files the harness wrote during the run (Bielik: 62.212 / 46.307 / 37.432). For Slayer's turn 1, where no
  turn is excluded, re-scoring gives 23.67 against the harness's 23.65 (by language up to 0.09 points: Chinese
  26.29 against 26.20).
- **Self-hosted vLLM, not the fabryka.ai API.** Bielik 11B v3.1 Instruct
  ([speakleash/Bielik-11B-v3.1-Instruct](https://huggingface.co/speakleash/Bielik-11B-v3.1-Instruct) @
  `d6e755d356ad418d0f0e30b8c428db267415ddb9`, bfloat16) is served by vLLM 0.34.0 on a rented NVIDIA RTX PRO 5000
  Blackwell (`vllm.sh`), with the chat template's defaults, including the provider system prompt, and the date pinned to
  2026-11-18. This is the setup of the `-vllm` rows of the IFEval benchmark (#313), not the API row. The
  own-sampling row ran on two such GPUs, one vLLM copy on each (`DATA_PARALLEL=2`), with the same weights, template
  and vLLM version.
- **Two sampling settings for Bielik.** The main row uses Bielik's own recommendation, as
  [`benchmarks/docs/methodology.md`](../../../benchmarks/docs/methodology.md), section 3, asks: the Bielik card gives
  no evaluation settings, and its `generation_config.json` at the pinned revision sets only temperature 0.3, so
  top_p is 1.0 (the harness sends both). The second row is the earlier run with the LFM3-1.7B card's sampling
  (temperature 0.6, top_p 0.95), kept as a different configuration.
- **LFM3-1.7B on our vLLM.** [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) @
  `1da06bec6a819da10b54c67e5c90972b46d81871`, bfloat16, vLLM 0.34.0
  ([`research/common/vllm_lfm3.sh`](../../common/vllm_lfm3.sh)) on four rented NVIDIA GeForce RTX 5090, one copy per
  GPU, with a 65536-token context. The card's settings: temperature 0.6, top_p 0.95, reasoning on (the template's
  default), everything else at vLLM's neutral values. vLLM's `deepseek_r1` reasoning parser moves the thinking, up
  to `</think>`, out of the answer, so the harness scores and carries into the next turn only the answer.
- **Output limit per turn instead of "no limit".** The harness sends one fixed `max_new_tokens` for every turn; the
  card gives no limit. Bielik: 8192, so three answers take at most 24576 of the 32768-token context. LFM3-1.7B:
  32768, as in the IFEval benchmark, because its reasoning comes before the answer. Wrobel-1.7B-SFT: 4096, the
  length the SFT was trained at; three answers take at most 12288 of the served 24576-token context (the three
  questions of a conversation add at most 629 tokens, so a turn-3 prompt is at most about 8800 tokens).
- **Wrobel-1.7B-SFT on our vLLM.** [SlayerLab/Wrobel-1.7B-SFT](https://huggingface.co/SlayerLab/Wrobel-1.7B-SFT) @
  `8ad9e71dfc1ee58a111acb1ec3c444c11af39a3c`, bfloat16, vLLM 0.34.0
  ([`research/common/vllm_wrobel.sh`](../../common/vllm_wrobel.sh)) on a rented NVIDIA GeForce RTX 3060 12 GB. The
  card gives no evaluation settings for this benchmark; its recommended inference parameters apply, as in the
  IFEval benchmark: greedy, `repetition_penalty` 1.05 to stop greedy newline loops, and the non-thinking template
  (the checkpoint's `chat_template.jinja` defaults `enable_thinking` to true; `vllm_wrobel.sh` serves a copy with
  the default flipped to false, since vLLM 0.34.0 has no `--chat-template-kwargs`). `--generation-config vllm`:
  no sampling defaults from a model generation config; `top_p` stays 1.0, unused with greedy decoding.
- **Patched API client.** `patch_api_client.py` makes two edits to the harness's `api_client.py`: the Anthropic,
  Gemini and Mistral libraries are imported inside their own backends (the Gemini and Mistral packages conflict with
  the vLLM environment), and our served model names (`bielik`, `bielik-t0.3`, `lfm3`, `wrobel`, `slayer`) are added
  to the model names of the OpenAI-compatible backend. No backend's behaviour changes. `run.sh` points that backend at the
  local server (`OPENAI_BASE_URL`,
  `OPENAI_API_KEY=EMPTY`). The `harness` field of the results files names the patched upstream file
  (`api_client.py` @ `1cdb53ed18499ad729e0766e5d3099dd5344406f`).
- **Slayer is a base model** without a chat template and a 4096-token window: `slayer_server.py` joins the
  conversation as "User: ... Assistant: ..." text and decodes greedily up to 1280 tokens per turn. A turn whose
  input plus 1280 tokens does not fit in 4096 is rejected (HTTP 400). A context limit is not a wrong answer
  (research/benchmarks/README.md): `summarize.py --stopped` counts such a turn, with the later turns of the same
  conversation, as `turn_<t>_context_exceeded` and leaves it out of the turn's N (`turn_<t>_prompts_number`) and
  accuracy, instead of scoring it as failed. In the Slayer run the only failed request (turn 2) was this rejection
  (input 2875 + 1280 > 4096 tokens in the harness log). Weights: [SlayerLab/Slayer1B-1.09-checkpoints](https://huggingface.co/SlayerLab/Slayer1B-1.09-checkpoints)
  @ `dc3b6a9b0f87305da7ceca39ca27a79fa60b34cd`, `wagi_60000.pt`, loaded by `slayer_package.py` into the GPT class of
  the public trainer `train_gpt_ref_r24_2.py`; rebuilding the package with `slayer_package.py` gives
  bitwise-identical weights (202/202 tensors) and identical logits (max |Δ| = 0.0 on 3 prompts) to the package
  used for these results. It ran on a rented NVIDIA GeForce RTX 4090 in fp32 (TF32 off) with a KV cache, 32
  requests per batch (`slayer_batch.py`).
- **Slayer serving code** (`slayer_server.py`, `slayer_batch.py`, `slayer_kv_lm.py`, `slayer_package.py`) lives in
  [`research/common/slayer_serving/`](../../common/slayer_serving/). The results were produced with byte-identical
  copies kept in this directory before the move; the shared README lists their hashes.
- **Requests are batched.** 32 conversations at a time (`--max_workers 32`) for the card-sampling row; 64 for the
  own-sampling row, 128 for LFM3-1.7B (32 per GPU) and 32 for Wrobel-1.7B-SFT, batched by the server.

## Reproduce

```bash
HF_TOKEN=hf_... bash vllm.sh                # one GPU with at least 48 GB; serves on 127.0.0.1:8000
bash run.sh bielik-11b-v3.1-vllm            # in another shell
HF_TOKEN=hf_... bash vllm.sh bielik-11b-v3.1-vllm-t0.3   # Bielik's own sampling, served as bielik-t0.3
bash run.sh bielik-11b-v3.1-vllm-t0.3
bash ../../common/vllm_lfm3.sh              # LFM3-1.7B, no token; DATA_PARALLEL=N for N GPUs
bash run.sh lfm3-1.7b
bash ../../common/vllm_wrobel.sh            # Wrobel-1.7B-SFT, one 12 GB GPU or more, no token
bash run.sh wrobel-1.7b-sft
bash run.sh slayer1b-60000                  # one CUDA GPU with at least 24 GB; starts slayer_server.py itself
```

`--limit 5` keeps only the first 5 conversations (all their turns) and writes to `out/limit/`. `BASE_URL` points
`run.sh` at another endpoint that serves the model under the name `run.sh` checks (`bielik`, `bielik-t0.3`, `lfm3`,
`wrobel`).
`WORKERS` sets the number of parallel conversations (default 32). `requirements.txt` pins the harness environment.
