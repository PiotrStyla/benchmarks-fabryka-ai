"""Independent HLE judge runs (MiMo v2.6 Pro): result files vs their counts and README rows.

The Claude-judged main row keeps its own test in `test_hle_results.py`; this file covers the four
additional results added with the independent-judge PR. It recounts each score and stderr from the
stored counts, checks the judged/unjudged split, and checks that the README table carries the same
numbers. The committed verdict CSVs contain ids and verdicts only (no HLE question content).

Run: python3 -m pytest research/tests/test_hle_extra_results.py
"""

import csv
import json
import math
import os
from pathlib import Path

import pytest

BENCH = Path(os.environ.get("HLE_BENCH", Path(__file__).resolve().parents[1] / "benchmarks" / "hle"))
RESULTS = BENCH / "results"
N = 2158

RUNS = {
    "bielik-11b-v3.1-mimo": (109, 3, "| Bielik 11B v3.1 | no tools, MiMo judge |"),
    "bielik-11b-v3.1-mimo-temp0.3": (112, 9, "| Bielik 11B v3.1 | no tools, MiMo judge, temp 0.3 |"),
    "slayer1b-1.09-instruct-26.11": (98, 20, "| Slayer 1B 1.09 Instruct 26.11 | no tools, MiMo judge, no answer cap |"),
    "slayer1b-1.09-instruct-26.11-cap512": (102, 1, "| Slayer 1B 1.09 Instruct 26.11 | no tools, MiMo judge, 512-token cap |"),
}


def result(run):
    return json.loads((RESULTS / f"{run}.json").read_text(encoding="utf-8"))


def readme():
    return (BENCH / "README.md").read_text(encoding="utf-8")


def cells(text, starts):
    line = next(line for line in text.splitlines() if line.startswith(starts))
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def score(correct, n):
    p = correct / n
    return 100 * p, 100 * math.sqrt(p * (1 - p) / n)


@pytest.mark.parametrize("run", RUNS)
def test_score_and_counts(run):
    correct, unjudged, _ = RUNS[run]
    res = result(run)
    full, judged = res["score_with_unresolved_as_incorrect"], res["score_judged_subset_only"]
    assert (full["correct"], full["n"]) == (correct, N)
    assert (res["score"], res["stderr"], res["n"]) == (full["accuracy"], full["stderr"], N)
    assert (judged["correct"], judged["n"]) == (correct, N - unjudged)
    assert res["n_judged"] == N - unjudged
    assert res["n_unresolved_counted_incorrect"] == unjudged
    assert len(set(res["unresolved_ids"])) == unjudged
    for block in (full, judged):
        s, se = score(block["correct"], block["n"])
        assert block["accuracy"] == round(s, 4)
        assert block["stderr"] == round(se, 4)


@pytest.mark.parametrize("run", RUNS)
def test_readme_row(run):
    correct, _, row_prefix = RUNS[run]
    res = result(run)
    row = cells(readme(), row_prefix)
    full = res["score_with_unresolved_as_incorrect"]
    assert row[2] == f"{full['accuracy']:.2f}"
    assert row[3] == f"{full['stderr']:.2f}"
    assert row[4] == str(N)


@pytest.mark.parametrize("run", RUNS)
def test_verdicts_csv(run):
    correct, unjudged, _ = RUNS[run]
    with open(RESULTS / f"{run}.verdicts.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == N
    assert {row["verdict"] for row in rows} <= {"yes", "no", "none"}
    assert sum(1 for row in rows if row["verdict"] == "yes") == correct
    assert sum(1 for row in rows if row["verdict"] == "none") == unjudged


def test_bielik_mimo_judge_agreement():
    agreement = result("bielik-11b-v3.1-mimo")["agreement"]
    confusion = agreement["confusion"]
    assert sum(confusion.values()) == agreement["n"]
    agree = confusion["tp_yes_yes"] + confusion["tn_no_no"]
    assert agreement["agreement_pct"] == round(100 * agree / agreement["n"], 2)
