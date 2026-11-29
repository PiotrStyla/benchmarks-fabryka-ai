"""Judge HLE predictions with an OpenAI-compatible judge (e.g. MiMo v2.6 Pro).

Same JUDGE_PROMPT and ExtractedAnswer schema as `judge.py` (copied verbatim from the pinned
centerforaisafety/hle commit), but the API is OpenAI-compatible, so any provider that exposes
`/chat/completions` can judge. Used when `JUDGE_BASE_URL` is set in run.sh; the official
o3-mini judge remains the default path. The judge is documented as a deviation in README.md.

Output: `{task_id: {extracted_final_answer, reasoning, correct, confidence}}`, or
`{task_id: {"error": "..."}}` for a call that failed after retries. Rows already judged are
skipped, so a rerun only fills gaps.
"""

import argparse
import asyncio
import json
import os
import random
import re
from pathlib import Path

from datasets import load_dataset
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

JUDGE_PROMPT = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\\%| and 100|\\%| from [response]. Put 100 if there is no confidence score available."""

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 10
BACKOFF_START_S = 5.0
BACKOFF_MAX_S = 300.0


def _is_retryable(exc: Exception) -> bool:
    import openai

    if isinstance(exc, (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError,
                        openai.InternalServerError)):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in RETRYABLE_STATUS
    return False


def parse_judgement(text: str) -> dict:
    """Accept a JSON object (preferred) or the label: value layout of the judge prompt."""
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "correct" in data:
            return {
                "extracted_final_answer": str(data.get("extracted_final_answer", "None")),
                "reasoning": str(data.get("reasoning", "")),
                "correct": str(data["correct"]).strip().lower(),
                "confidence": int(float(str(data.get("confidence", 100)).strip().rstrip("%"))),
            }
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    fields = {}
    for name in ("extracted_final_answer", "reasoning", "correct", "confidence"):
        match = re.search(rf"^{name}\s*:\s*(.+)$", text, flags=re.MULTILINE)
        if match:
            fields[name] = match.group(1).strip()
    if "correct" not in fields:
        raise ValueError("no 'correct' field in judge output")
    confidence_text = fields.get("confidence", "100").rstrip("%")
    try:
        confidence = int(float(confidence_text))
    except ValueError:
        confidence = 100
    return {
        "extracted_final_answer": fields.get("extracted_final_answer", "None"),
        "reasoning": fields.get("reasoning", ""),
        "correct": fields["correct"].lower(),
        "confidence": confidence,
    }


async def judge_one(client, args, question, response, correct_answer):
    prompt = JUDGE_PROMPT.format(question=question, response=response, correct_answer=correct_answer)
    delay = BACKOFF_START_S
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            completion = await client.chat.completions.create(
                model=args.judge,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_completion_tokens=args.judge_max_tokens,
            )
            return parse_judgement(completion.choices[0].message.content or "")
        except Exception as exc:  # noqa: BLE001 - provider errors are stringly typed
            if attempt < MAX_ATTEMPTS and _is_retryable(exc):
                await asyncio.sleep(min(delay + random.uniform(0, delay * 0.25), BACKOFF_MAX_S))
                delay = min(delay * 2, BACKOFF_MAX_S)
                continue
            return {"error": f"{type(exc).__name__}: {exc}"}
    return {"error": "retries exhausted"}


async def judge_all(client, args, questions):
    semaphore = asyncio.Semaphore(args.num_workers)

    async def bound(question):
        async with semaphore:
            result = await judge_one(
                client, args, question["question"], question["response"], question["answer"]
            )
            return question["id"], result

    return await tqdm_asyncio.gather(*[bound(question) for question in questions])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--judge", required=True)
    parser.add_argument("--judge_max_tokens", type=int, default=4096)
    parser.add_argument("--num_workers", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    base_url = os.environ.get("JUDGE_BASE_URL")
    if not base_url:
        raise SystemExit("set JUDGE_BASE_URL to an OpenAI-compatible endpoint")
    api_key = os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=300.0, max_retries=1)

    predictions = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    dataset = load_dataset(args.dataset, split="test").to_dict()
    rows = [dict(zip(dataset.keys(), values)) for values in zip(*dataset.values())]
    by_id = {row["id"]: row for row in rows}

    judged = {}
    if Path(args.output).exists():
        judged = json.loads(Path(args.output).read_text(encoding="utf-8"))
    todo = []
    for task_id in predictions:
        if task_id in judged and "error" not in judged[task_id]:
            continue
        row = by_id.get(task_id)
        if row is None:
            continue
        todo.append({
            "id": task_id,
            "question": row["question"],
            "answer": row["answer"],
            "response": predictions[task_id].get("response") or "",
        })
    if args.limit:
        todo = todo[: args.limit]
    print(f"predictions: {len(predictions)} | todo: {len(todo)}")

    results = asyncio.run(judge_all(client, args, todo))
    for task_id, result in results:
        judged[task_id] = result

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(judged, indent=2, ensure_ascii=False), encoding="utf-8")
    errors = sum(1 for value in judged.values() if "error" in value)
    print(f"finished: {len(judged)} judged, errors={errors}")


if __name__ == "__main__":
    main()
