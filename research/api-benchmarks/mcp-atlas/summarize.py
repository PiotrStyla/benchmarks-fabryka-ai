"""MCP-Atlas scoring output -> results/<model-id>.json and results/<model-id>.jsonl.gz.

The format of both files is described in research/METHODOLOGY.md. The scoring output comes from
services/scoring/score_claims.py in the pinned MCP-Atlas checkout; run.sh calls that script first and then
this one.

Usage:
    python summarize.py <run-dir> <results/model-id> [--limit N]

<run-dir> holds scored_<model>.csv and coverage_stats_<model>_combined.json. With --limit the summary is
written to <run-dir>/<model>-limit<N>.* instead of results/, so a smoke test never replaces a published
result (same rule as research/api-benchmarks/ifeval/).
"""

import argparse
import csv
import datetime
import gzip
import json
import math
import pathlib
import sys

BENCHMARK = "MCP-Atlas"
MAIN_METRIC = "pass_rate_0.75"  # pass = claim coverage >= 0.75, see README "Metric"
COVERAGE_PASS = 0.75
HARNESS = (
    "https://github.com/scaleapi/mcp-atlas @ f8c0e6e8adf0b76a70cc706ad0bb9f96252728eb "
    "(agent harness + services/scoring; sandbox image ghcr.io/scaleapi/mcp-atlas:1.2.8)"
)
DATA = "https://huggingface.co/datasets/ScaleAI/MCP-Atlas @ 8c563b55d7c967755f474299848049834d624617"
MAX_OUTPUT_CHARS = 20000  # keeps results/<model>.jsonl.gz below the 10 MB repository limit
MAX_PROMPT_CHARS = 4000


def find_one(directory: pathlib.Path, pattern: str) -> pathlib.Path:
    matches = sorted(directory.glob(pattern), key=lambda path: path.stat().st_mtime)
    if not matches:
        sys.exit(f"summarize.py: no {pattern} in {directory}")
    return matches[-1]


def read_run_config(run_dir: pathlib.Path) -> dict:
    for candidate in (run_dir / "run_config.json", run_dir.parent / "run_config.json"):
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="directory with scored_*.csv and coverage_stats_*_combined.json")
    parser.add_argument("target", help="path prefix of the result, e.g. results/slayer1b-1.08")
    parser.add_argument("--limit", type=int, default=None, help="smoke run of N tasks; writes next to the run")
    args = parser.parse_args()

    run_dir = pathlib.Path(args.run_dir)
    stats_path = find_one(run_dir, "coverage_stats_*_combined.json")
    scored_path = find_one(run_dir, "scored_*.csv")

    combined = json.loads(stats_path.read_text(encoding="utf-8"))
    if "all" not in combined:
        sys.exit(f"summarize.py: no 'all' split in {stats_path}")
    stats = combined["all"]
    model = stats.get("model_name") or scored_path.stem.removeprefix("scored_")

    target = pathlib.Path(args.target)
    if args.limit:
        target = run_dir / f"{model}-limit{args.limit}"
        print(f"summarize.py: --limit {args.limit}, writing to {target}.* (not results/)")

    total = int(stats["total_tasks"])
    valid = int(stats["valid_responses"])
    pass_rate = stats[MAIN_METRIC]
    if pass_rate is None or valid == 0:
        sys.exit(f"summarize.py: no valid scored responses in {scored_path}")
    p = pass_rate / 100.0
    stderr = round(100 * math.sqrt(p * (1 - p) / valid), 2)

    run_config = read_run_config(run_dir)
    date = datetime.date.fromtimestamp(scored_path.stat().st_mtime).isoformat()
    for marker in (run_dir / "run_started", run_dir.parent / "run_started"):
        if marker.is_file():
            date = marker.read_text(encoding="utf-8").strip()
            break
    result = {
        "benchmark": BENCHMARK,
        "model": model,
        "metric": MAIN_METRIC,
        "score": round(pass_rate, 2),
        "stderr": stderr,
        "n": valid,
        "date": date,
        "harness": HARNESS,
        "data": DATA,
        "settings": {
            "coverage_threshold": COVERAGE_PASS,
            "max_turns": run_config.get("max_turns"),
            "max_tool_calls": run_config.get("max_tool_calls"),
            "tool_output_cap": run_config.get("tool_output_cap"),
            "context_window_management": run_config.get("context_window_management"),
            "concurrency": run_config.get("concurrency"),
            "judge": stats.get("evaluator_model"),
        },
        "other_metrics": {
            "pass_rate_0.50": stats.get("pass_rate_0.50"),
            "mean_coverage": stats.get("mean_coverage"),
            "total_tasks": total,
            "valid_responses": valid,
            "empty_or_error": stats.get("empty_or_error"),
            "tasks_with_scraping_errors": stats.get("tasks_with_scraping_errors"),
        },
        "deviations": "see README.md, Deviations",
    }
    if valid != total:
        result["other_metrics"]["valid_fraction"] = round(valid / total, 4)

    target.parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(f"{target}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    try:  # csv.field_size_limit takes a C long; sys.maxsize overflows it on Windows
        csv.field_size_limit(sys.maxsize)
    except OverflowError:
        csv.field_size_limit(2**31 - 1)
    with scored_path.open(newline="", encoding="utf-8") as f, gzip.open(f"{target}.jsonl.gz", "wt", encoding="utf-8") as out:
        rows = 0
        for row in csv.DictReader(f):
            task_id = (row.get("TASK") or row.get("task_id") or "").strip()
            raw_score = row.get("coverage_score", "")
            coverage = float(raw_score) if raw_score not in ("", "nan", "NaN") else None
            output = row.get("response") or ""
            if len(output) > MAX_OUTPUT_CHARS:
                output = output[:MAX_OUTPUT_CHARS] + "\n[TRUNCATED]"
            out.write(
                json.dumps(
                    {
                        "task_id": task_id,
                        "score": None if coverage is None else int(coverage >= COVERAGE_PASS),
                        "coverage_score": coverage,
                        "prompt": (row.get("PROMPT") or "")[:MAX_PROMPT_CHARS],
                        "output": output,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            rows += 1
    print(f"summarize.py: wrote {target}.json and {target}.jsonl.gz ({rows} rows)")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
