"""Generate HLE predictions locally with the Slayer 1.09 Instruct checkpoint.

The instruct checkpoint (SlayerLab/Slayer1B-1.09-Instruct-26.11) follows the official ChatML
template from the model repository's `training/code/chatfmt.py`:

    <|im_start|>system\n{system}<|im_end|>\n
    <|im_start|>user\n{question}<|im_end|>\n
    <|im_start|>assistant\n

The newline after every `<|im_end|>` is mandatory: without it the model emits `<|endoftext|>`
forever. Greedy batched decoding goes through `research/common/slayer_batch.py`; context is
4096 tokens, so a question that leaves fewer than MIN_ANSWER tokens is recorded as unsupported
(empty response) and counted in the benchmark, not cut from it.

Two shards can run in parallel (`--num-shards 2 --shard-index 0/1`), each writing its own
output; merge the JSON files afterwards. `--id-file` restricts the run to a JSON list of task
ids and is only needed to finish an interrupted run.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
COMMON = HERE.parents[1] / "common"
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

SYSTEM_PROMPT = (
    "Your response should be in the following format:\n"
    "Explanation: {your explanation for your answer choice}\n"
    "Answer: {your chosen answer}\n"
    "Confidence: {your confidence score between 0% and 100% for your answer}"
)
FORMAT_RE = re.compile(r"Answer:\s*\S")
IM_START, IM_END = 1, 2
SLAYER_CONTEXT = 4096
SLAYER_MIN_ANSWER_TOKENS = 256


def load_slayer(pretrained: str, device: str, dtype: str):
    import torch
    import slayer_model

    dt = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(dtype, torch.bfloat16)
    return slayer_model.Slayer(pretrained, device=device, dtype=dt)


def prompt_ids(tokenizer, question: str) -> list[int]:
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids  # noqa: E731
    newline = encode("\n")
    return (
        [IM_START]
        + encode("system\n")
        + encode(SYSTEM_PROMPT)
        + [IM_END]
        + newline
        + [IM_START]
        + encode("user\n")
        + encode(question)
        + [IM_END]
        + newline
        + [IM_START]
        + encode("assistant\n")
    )


def is_text_only(question) -> bool:
    return not question.get("image")


def _save(path, predictions):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(predictions, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--slayer-pretrained", required=True)
    parser.add_argument("--slayer-device", default="cuda")
    parser.add_argument("--slayer-dtype", default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=0,
                        help="answer cap per question; 0 = only the 4096 context limit")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--subset", type=str, default="text-only", choices=["text-only", "full"])
    parser.add_argument("--id_file", type=str, default=None,
                        help="optional JSON list of task ids (finish an interrupted run)")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    import slayer_batch

    model = load_slayer(args.slayer_pretrained, args.slayer_device, args.slayer_dtype)
    tokenizer = model.tok

    dataset = load_dataset(args.dataset, split="test").to_dict()
    questions = [dict(zip(dataset.keys(), values)) for values in zip(*dataset.values())]
    total_full = len(questions)
    text_only = [question for question in questions if is_text_only(question)]
    if args.subset == "text-only":
        questions = text_only
    print(f"subset={args.subset} selected={len(questions)} text_only={len(text_only)} full={total_full}")

    if args.id_file:
        wanted = set(json.loads(Path(args.id_file).read_text(encoding="utf-8")))
        questions = [question for question in questions if question["id"] in wanted]
        print(f"id-file filter: {len(questions)} questions")
    if args.num_shards > 1:
        questions = [
            question for index, question in enumerate(questions)
            if index % args.num_shards == args.shard_index
        ]
        print(f"shard {args.shard_index}/{args.num_shards}: {len(questions)} questions")
    if args.max_samples:
        # Keep the smoke test deterministic and cheap: shortest prompts first.
        questions = questions[: args.max_samples]

    # Mixed prompt lengths waste KV memory (generate_batch allocates width + max_new), so sort.
    questions.sort(key=lambda question: len(prompt_ids(tokenizer, question["question"])))

    predictions = {}
    if os.path.exists(args.output):
        with open(args.output, encoding="utf-8") as handle:
            predictions = json.load(handle)
    todo = [question for question in questions if question["id"] not in predictions]
    print(f"predictions: {len(predictions)} | todo: {len(todo)}")

    overflow = 0
    started = time.time()
    progress = tqdm(total=len(todo))
    for offset in range(0, len(todo), args.batch_size):
        chunk = todo[offset : offset + args.batch_size]
        prompts, rows = [], []
        for question in chunk:
            ids = prompt_ids(tokenizer, question["question"])
            if len(ids) + 1 + SLAYER_MIN_ANSWER_TOKENS > SLAYER_CONTEXT:
                predictions[question["id"]] = {
                    "model": args.model,
                    "response": "",
                    "usage": {"prompt_tokens": len(ids) + 1, "completion_tokens": 0},
                    "unsupported": "context_overflow",
                }
                overflow += 1
                continue
            prompts.append(ids)
            rows.append(question)
        if prompts:
            if args.max_new_tokens > 0:
                cap_total = min(SLAYER_CONTEXT, max(len(ids) for ids in prompts) + 1 + args.max_new_tokens)
            else:
                cap_total = SLAYER_CONTEXT
            generated = slayer_batch.generate_batch(
                model=model, prompt_ids_list=prompts, max_total=cap_total, stop_id=IM_END
            )
            for question, ids, out_ids in zip(rows, prompts, generated):
                text = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
                predictions[question["id"]] = {
                    "model": args.model,
                    "response": text,
                    "usage": {"prompt_tokens": len(ids) + 1, "completion_tokens": len(out_ids)},
                    "has_format": bool(FORMAT_RE.search(text)),
                    "truncated": len(out_ids) >= (cap_total - (len(ids) + 1)) - 1,
                }
        progress.update(len(chunk))
        _save(args.output, predictions)
    progress.close()

    _save(args.output, predictions)
    no_format = sum(1 for value in predictions.values() if not value.get("has_format", False))
    rate = len(predictions) / max(time.time() - started, 1)
    print(f"finished: {len(predictions)} predictions ({rate:.2f}/s) | overflow={overflow} | without format={no_format}")


if __name__ == "__main__":
    main()
