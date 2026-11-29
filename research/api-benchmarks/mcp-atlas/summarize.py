#!/usr/bin/env python3
"""Aggregate MCP-Atlas results from per-task JSONL outputs."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path


def load_results(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(tasks: list[dict]) -> dict:
    n = len(tasks)
    if n == 0:
        return {"n": 0, "pass_at_075": None, "stderr": None}

    passed = sum(1 for t in tasks if t.get("score", 0) >= 0.75)
    p = passed / n
    stderr = math.sqrt(p * (1 - p) / n) if n > 1 else 0.0

    coverages = [t.get("coverage", 0.0) for t in tasks if "coverage" in t]
    mean_coverage = sum(coverages) / len(coverages) if coverages else None

    passed_050 = sum(1 for t in tasks if t.get("score", 0) >= 0.50)
    pass_at_050 = passed_050 / n if n else None

    return {
        "n": n,
        "pass_at_075": round(p * 100, 2),
        "stderr": round(stderr * 100, 2),
        "pass_at_050": round(pass_at_050 * 100, 2) if pass_at_050 is not None else None,
        "mean_coverage": round(mean_coverage * 100, 2) if mean_coverage is not None else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="MCP-Atlas result summarizer")
    ap.add_argument("--base-url", help="MCP-Atlas harness endpoint (not yet wired to official client)")
    ap.add_argument("--model", help="model id label")
    ap.add_argument("--servers", default="20/36", help="available MCP servers")
    ap.add_argument("--turn-limit", type=int, default=64)
    ap.add_argument("--thinking", default="off")
    ap.add_argument("--judge", default="MiMo 2.6 Pro")
    ap.add_argument("--limit", type=int, default=0, help="run only first N tasks (smoke test)")
    ap.add_argument("--out", help="output jsonl.gz path")
    ap.add_argument("results_file", nargs="?", help="existing results/<model>.jsonl.gz to summarize")
    args = ap.parse_args()

    if args.results_file:
        path = Path(args.results_file)
        if not path.exists():
            print(f"results file not found: {path}", file=sys.stderr)
            return 1
        tasks = load_results(path)
        s = summarize(tasks)
        print(json.dumps({
            "model": args.model,
            "benchmark": "mcp-atlas",
            "servers": args.servers,
            "turn_limit": args.turn_limit,
            "thinking": args.thinking,
            "judge": args.judge,
            **s,
        }, indent=2, ensure_ascii=False))
        return 0

    if not args.out or not args.base_url:
        print("Either provide RESULTS_FILE to summarize, or --base-url + --out to run.", file=sys.stderr)
        return 2

    print("No official harness client pinned yet — replace this block with the scaleapi/mcp-atlas client.",
file=sys.stderr)
    print(f"Would run {args.model} against {args.base_url}, limit={args.limit}, write to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())