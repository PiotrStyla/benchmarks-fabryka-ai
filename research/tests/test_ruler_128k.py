"""RULER 128K (benchmarks/ruler-128k): golden checks of summarize.py and compare.py on fixed fake data.

No network, RULER checkout, torch or lm-eval: the RULER metric is replaced by a stand-in with the same call shape
(`metric([pred], [refs])` -> percent), so these tests pin the aggregation, not RULER's scorer. Checked: the text
after the last `</think>` is what gets scored; an error is left out of the score, never counted as 0; the
13-task mean, the category means and the nulls for lengths that did not run or have a task without any score.
compare.py (hypotheses R1-R3 and the control) on fake per-sample results: a clear and a noise case, Holm with m = 3,
errors left out, null lengths listed, `not run` for a missing model, the control's 2-SE bound and, when it fails,
the status `FAIL, gap unexplained` with the hypotheses read under Amendment 4; strict scoring (Amendment 4: no
`</think>` -> 0) next to the unchanged pre-registered scores. Generation path: the request body (protocol sampling,
seed, output limit), run.sh's protocol constants, the last attempt of a sample wins. Provenance: effective sampling
(vLLM fills from generation_config.json, PROTOCOL.md Amendment 3), commit/runner/hardware in the result, and the
sha256 manifests that
summarize.py and compare.py check (an out dir from before them is summarized with warnings, never a crash). Strict
scoring only where the rendered generation prompt opens a reasoning block (Amendment 5). API robustness and the
event log (api-events.jsonl) against a local fake endpoint, as ../livecodebench-v6's tests do.
Run: python3 tests/test_ruler_128k.py (or pytest).
"""
import contextlib
import gzip
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "ruler-128k"
# Other benchmarks have modules of the same names (summarize, provenance, ...); in one pytest run the one imported
# first would be reused here, so drop them from the module cache before importing this benchmark's.
for _module in BENCH_DIR.glob("*.py"):
    sys.modules.pop(_module.stem, None)
sys.path.insert(0, str(BENCH_DIR))
import compare as C  # noqa: E402
import diagnostics as G  # noqa: E402
import haystack as H  # noqa: E402
import summarize as S  # noqa: E402
import predict as P  # noqa: E402
import provenance as V  # noqa: E402
import ruler as R  # noqa: E402
from ruler import answer_text, latest_records  # noqa: E402


# Each test runs with this benchmark's modules under their plain names: other benchmarks' tests in the same pytest
# run import modules of the same names, and modules here import some of theirs (provenance, compare) only when a test
# calls them. monkeypatch puts back the previous entries after each test.
_OWN = {p.stem: sys.modules[p.stem] for p in BENCH_DIR.glob("*.py") if p.stem in sys.modules}


@pytest.fixture(autouse=True)
def _this_benchmarks_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    for p in BENCH_DIR.glob("*.py"):
        if p.stem in _OWN:
            monkeypatch.setitem(sys.modules, p.stem, _OWN[p.stem])
        else:
            monkeypatch.delitem(sys.modules, p.stem, raising=False)

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "ruler-128k"


def diagnostics_out_dir(root):
    """niah_single_1 and vt at 4096 and 131072, 2 samples each. 4096: niah #0 has two records (first wrong, 5
    tokens; last right, 9 tokens); vt #1 stops without `</think>` and has the needle. 131072: niah #0 is right with
    9000 output tokens, niah #1 wrong; vt #0 has the needle after 25 words, vt #1 right away."""
    out = root / "lfm3-1.7b"
    think = "<think>x</think>"
    raw = {4096: {"niah_single_1": [(0, think + "wrong", 5), (1, think + "1234567", 4), (0, think + "1234567", 9)],
                  "vt": [(0, think + "1234567", 4), (1, "no reasoning end 1234567", 6)]},
           131072: {"niah_single_1": [(0, think + "1234567 and more", 9000), (1, think + "nothing", 4)],
                    "vt": [(0, think + "w " * 25 + "1234567", 40), (1, think + "1234567", 4)]}}
    for length, tasks in raw.items():
        for task, recs in tasks.items():
            (out / str(length) / "data" / task).mkdir(parents=True)
            (out / str(length) / "data" / task / "validation.jsonl").write_text("".join(
                json.dumps({"index": i, "input": "y" * (100 + i), "outputs": ["1234567"]}) + "\n" for i in range(2)))
            (out / str(length) / "raw").mkdir(exist_ok=True)
            (out / str(length) / "raw" / f"{task}.jsonl").write_text("".join(json.dumps(
                {"index": i, "output": o, "finish_reason": "stop", "output_tokens": n}) + "\n" for i, o, n in recs))
    return out


def test_diagnostics_variants_duplicates_and_think_end():
    metrics, budgets = dict.fromkeys(S.TASKS, match_all), {"niah_single_1": 128, "vt": 30}
    with tempfile.TemporaryDirectory() as d:
        out = diagnostics_out_dir(Path(d))
        variants = G.control_variants(out, keep, metrics, budgets)
        dups = G.duplicates(out, keep, metrics)
        ends = G.think_end(out, keep, metrics)
        text = G.input_text({"lfm3-1.7b": out, "bielik-11b-v3.1": out})
        # echo baseline: put the reference into one vt input at 4096; the echoed input then scores 100 there
        vt = out / "4096" / "data" / "vt" / "validation.jsonl"
        vt.write_text(vt.read_text().replace('"input": "yyyy', '"input": "1234567 yyyy', 1))
        echo = G.echo_baseline(out, keep, metrics)
    assert echo["per_length"] == {"4096": {"mean": 25.0, "tasks": 2}, "131072": {"mean": 0.0, "tasks": 2}}
    v = variants["variants"]
    assert variants["variants_tried"] == 7 and len(v) == 8
    assert v["pre-registered"]["mean"] == 75 and v["strict"]["mean"] == 75
    # vt #0's needle is word 26, past int(30 * 0.75) = 22 words: 0; niah keeps its first word
    assert v["answer cut to RULER's answer budget (about 0.75 words per token)"]["mean"] == 50
    assert v["output limit 8192 tokens (a longer output scores 0)"]["mean"] == 50  # niah #0 had 9000 tokens
    assert v["output limit 16384 tokens (a longer output scores 0)"]["mean"] == 75
    assert v["strict"]["z_vs_card"] == (75 - 65.56) / v["strict"]["se"]
    at = dups["per_length"]["4096"]
    assert at["samples_with_more_than_one_record"] == {"niah_single_1": 1} and "131072" not in dups["per_length"]
    assert at["finish_reason_of_replaced"] == {"stop": 1} and at["last_longer_than_first"] == 1
    assert at["mean"] == {"last (scored)": 100, "first": 75} and at["strict_mean"] == {"last (scored)": 75, "first": 50}
    # retrieval drops 50 with the last record (100 -> 50), 0 with the first (50 -> 50); tracing 0 either way
    assert dups["r3_comparisons_at_4096"] == {"last (scored)": {"drop tracing - drop retrieval": -50},
                                              "first": {"drop tracing - drop retrieval": 0}}
    assert ends["without_think_end_by_finish_reason"] == {"4096": {"stop": 1}, "131072": {}}
    assert ends["stopped_without_think_end"] == [{"length": 4096, "task": "vt", "index": 1, "output_tokens": 6,
                                                  "pre_registered_score": 100.0, "strict_score": 0.0}]
    assert text["median_chars"]["lfm3-1.7b"] == {"4096": 100.5, "131072": 100.5}
    assert text["bielik_over_lfm3"] == {"4096": 1.0, "131072": 1.0}


def match_all(preds, refs):
    """Stand-in for RULER's string_match_all on one sample: share of references found, in percent."""
    return round(100 * sum(r.lower() in preds[0].lower() for r in refs[0]) / len(refs[0]), 2)


def keep(text, task_config):
    return text.strip()


def none_length_dir(root, none_records):
    """One length of the none pass after `none_variant.py prepare`: 3 samples, the base task right on all of them,
    and the none task's records as given."""
    import none_variant as N
    base = root / "base" / "4096"
    (base / "data" / N.BASE_TASK).mkdir(parents=True)
    (base / "data" / N.BASE_TASK / "validation.jsonl").write_text("".join(
        json.dumps({"index": i, "input": f"question {i}?", "outputs": [f"{i}{i}{i}"]}) + "\n" for i in range(3)))
    (base / "raw").mkdir()
    (base / "raw" / f"{N.BASE_TASK}.jsonl").write_text("".join(
        json.dumps({"index": i, "output": f"<think>x</think>{i}{i}{i}"}) + "\n" for i in range(3)))
    none = root / "none" / "4096"
    N.prepare(base, none)
    (none / "raw" / f"{N.NONE_TASK}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in none_records))
    return none


def test_none_variant_prepares_pairs_and_scores_the_drop():
    """none_variant.py: `prepare` appends the "none" sentence to the base questions and carries the base data and raw
    outputs over; `score` pairs the two tasks by index over the samples both answered (an error record and a missing
    sample are not pairs), and gives the drop, its paired SE, z and a verdict; with fewer than 2 pairs it reports
    `undetermined` with the reason instead of numbers."""
    import none_variant as N
    scorer, R.scorer = R.scorer, lambda ruler_dir: (keep, {N.BASE_TASK: match_all})  # no RULER checkout here
    try:
        with tempfile.TemporaryDirectory() as d:
            none = none_length_dir(Path(d), [{"index": 0, "output": "none"}, {"index": 1, "output": "111"},
                                             {"index": 2, "error": "timeout"}])
            questions = [json.loads(line)["input"] for line in
                         (none / "data" / N.NONE_TASK / "validation.jsonl").read_text().splitlines()]
            assert questions == [f"question {i}?{N.NONE_SENTENCE}" for i in range(3)]
            r = N.score(none, "unused")
            assert r["n"] == 2 and r["answered"] == {"base": 3, "none": 3, "paired": 2}
            assert (r["base_score"], r["none_score"], r["drop"]) == (100.0, 50.0, 50.0)
            assert r["se"] > 0 and abs(r["z"] - r["drop"] / r["se"]) < 0.05
            assert r["verdict"] in {"clear", "likely", "noise"}
            assert json.loads((none / "none_comparison.json").read_text()) == r
        with tempfile.TemporaryDirectory() as d:
            r = N.score(none_length_dir(Path(d), [{"index": 0, "output": "none"}]), "unused")
            assert r["n"] == 1 and r["verdict"] == "undetermined" and r["drop"] is None
            assert "fewer than 2" in r["reason"]
    finally:
        R.scorer = scorer


def test_answer_is_text_after_last_think():
    assert answer_text("<think>a</think>b</think> 42") == " 42"
    assert answer_text("no reasoning 42") == "no reasoning 42"
    assert answer_text("<think>the answer is 42</think>") == ""


def test_needle_only_in_thinking_scores_zero_and_error_is_not_scored():
    samples = [{"index": i, "outputs": ["1234567"], "length": 4090} for i in range(3)]
    records = {
        0: {"index": 0, "output": "<think>maybe 1234567</think>I do not know.", "finish_reason": "stop",
            "output_tokens": 9},
        1: {"index": 1, "output": "<think>x</think>It is 1234567.", "finish_reason": "length", "output_tokens": 7},
        2: {"index": 2, "error": "HTTP 500: overloaded"},
    }
    rows = S.sample_rows("niah_single_1", 4096, samples, records, keep, match_all)
    assert [r["score"] for r in rows] == [0.0, 100.0, None]
    assert rows[2]["error"] == "HTTP 500: overloaded"
    assert [r.get("finished") for r in rows] == [True, False, None]
    preds = S.pred_records(samples, records)
    assert [p["index"] for p in preds] == [0, 1] and preds[1]["pred"] == "It is 1234567."
    # A sample that never got a record is an error too, not a zero.
    assert S.sample_rows("vt", 4096, samples[:1], {}, keep, match_all)[0] == {
        "task": "vt", "length": 4096, "index": 0, "score": None, "error": "not run"}


def test_metric_scores_rulers_postprocessed_answer():
    """summarize.py scores RULER's postprocess_pred(answer) (evaluate.py: control characters to newlines, strip),
    not the raw answer: the metric sees what the postprocess returns."""
    seen = []

    def postprocess(pred, task_config):
        return "post:" + pred.strip()

    def metric(preds, refs):
        seen.append(preds[0])
        return 100.0 if preds[0] == "post:" + refs[0][0] else 0.0

    samples = [{"index": 0, "outputs": ["7"], "length": 10}]
    records = {0: {"index": 0, "output": "<think>x</think>  7 ", "finish_reason": "stop", "output_tokens": 3}}
    rows = S.sample_rows("vt", 4096, samples, records, postprocess, metric)
    assert seen == ["post:7"] and rows[0]["score"] == 100.0 and rows[0]["answer"] == "  7 "


def rows_for(length, scores_by_task, errors_by_task=None):
    errors_by_task = errors_by_task or {}
    rows = []
    for task in dict.fromkeys([*scores_by_task, *errors_by_task]):
        rows += [{"task": task, "length": length, "index": i, "score": s, "finished": True}
                 for i, s in enumerate(scores_by_task.get(task, []))]
        rows += [{"task": task, "length": length, "index": 100 + j, "score": None, "error": "timeout"}
                 for j in range(errors_by_task.get(task, 0))]
    return rows


def test_aggregate_means_categories_and_nulls():
    tasks = S.TASKS
    # 4096: every task 100 except vt (50) and qa_2 (0); niah_single_1 has an error on top of its two 100s.
    at_4096 = {t: [100.0, 100.0] for t in tasks}
    at_4096["vt"] = [100.0, 0.0]
    at_4096["qa_2"] = [0.0, 0.0]
    rows = rows_for(4096, at_4096, {"niah_single_1": 1})
    # 8192: cwe has only errors, so the 13-task mean is not defined.
    at_8192 = {t: [100.0] for t in tasks if t != "cwe"}
    rows += rows_for(8192, at_8192, {"cwe": 2})
    skipped = {16384: "the 4096-token context window does not hold a 16384-token RULER sample"}
    m = S.aggregate(rows, skipped, [4096, 8192, 16384], tasks, resamples=200)

    l4 = m["per_length"]["4096"]
    assert l4["score"] == round((11 * 100 + 50 + 0) / 13, 2) == 88.46
    assert l4["n"] == 26  # the error is not a sample
    assert 0 < l4["stderr"] < 10
    assert m["errors"]["4096"] == {"niah_single_1": 1}
    assert m["per_task"]["4096"]["niah_single_1"] == 100.0  # not 66.67: the error is not a zero
    assert m["per_task"]["4096"]["vt"] == 50.0
    assert m["per_category"]["4096"] == {"retrieval": 100.0, "tracing": 50.0, "aggregation": 100.0, "qa": 50.0}

    assert m["per_length"]["8192"] == {"score": None, "reason": "no scored sample in cwe"}
    assert m["per_task"]["8192"]["cwe"] is None and m["errors"]["8192"] == {"cwe": 2}
    assert "8192" not in m["per_category"]
    assert m["per_length"]["16384"] == {"score": None, "reason": skipped[16384]}


def test_bootstrap_se_is_zero_for_constant_scores_and_reproducible():
    assert S.bootstrap_se([[100.0] * 5, [0.0] * 5], resamples=50) == 0
    data = [[100.0, 0.0, 100.0, 0.0], [50.0, 100.0]]
    assert S.bootstrap_se(data, resamples=300) == S.bootstrap_se(data, resamples=300)


def test_result_headline_is_131072_or_null_with_reason():
    run = {"model": "slayer1b-1.09-k70000", "date": "2026-11-22", "ruler_commit": "db43f92", "seed": 20261122,
           "num_samples": 50, "data_sources": {"squad.json": "abc"}, "settings": {}}
    metrics = {"per_length": {"4096": {"score": 10.0, "stderr": 1.0, "n": 650},
                              "131072": {"score": None, "reason": "too long"}}}
    result = S.result_json(run, metrics)
    assert result["score"] is None and result["stderr"] is None and result["reason"] == "too long"
    metrics["per_length"]["131072"] = {"score": 65.0, "stderr": 1.2, "n": 650}
    result = S.result_json(run, metrics)
    assert (result["score"], result["stderr"], result["n"]) == (65.0, 1.2, 650) and "reason" not in result
    for field in ("benchmark", "model", "metric", "score", "stderr", "n", "date", "harness", "data", "settings",
                  "deviations", "other_metrics"):
        assert field in result


def test_jsonl_rows_keep_errors_and_cap_answers():
    rows = [{"task": "qa_1", "length": 4096, "index": 0, "score": 100.0, "answer": "x" * (S.ANSWER_CHARS + 5),
             "output_tokens": 3, "finished": True, "closed_think": True},
            {"task": "qa_1", "length": 4096, "index": 1, "score": None, "error": "timeout"}]
    first, second = S.jsonl_rows(rows)
    assert len(first["answer"]) == S.ANSWER_CHARS and first["answer_truncated"] is True
    assert second == {"task": "qa_1", "length": 4096, "index": 1, "score": None, "error": "timeout"}


def by_category(retrieval, tracing, aggregation, qa):
    """task -> percent, one value per R3 category."""
    pct = {"retrieval": retrieval, "tracing": tracing, "aggregation": aggregation, "qa": qa}
    return {t: pct[c] for c, ts in S.CATEGORIES.items() for t in ts}


SOURCES = {"PaulGrahamEssays.json": "8d31e1b6" + "0" * 56, "squad.json": "80a5225e" + "0" * 56}


def write_model(results_dir, model, means, skipped=None, errors=None, task_skips=None, unclosed=None,
                sources=SOURCES):
    """Fake results/<model>.json and .jsonl.gz: means is length -> percent or length -> task -> percent; each task
    gets 50 samples of 100 or 0 with that mean; errors is (length, task) -> error rows on top; task_skips is
    length -> task -> reason for tasks RULER could not generate (no rows). With `unclosed` ((length, task) -> k: the
    first k passing samples have no `</think>`) the result also has summarize.py's strict variant (Amendment 4)."""
    task_skips = task_skips or {}
    rows = []
    for length, pct in means.items():
        pct = pct if isinstance(pct, dict) else dict.fromkeys(S.TASKS, pct)
        for t in S.TASKS:
            if t in task_skips.get(length, {}):
                continue
            k, open_ = round(pct[t] / 2), (unclosed or {}).get((length, t), 0)
            rows += [{"task": t, "length": length, "index": i, "score": 100.0 if i < k else 0.0, "finished": True,
                      "closed_think": i >= open_} for i in range(50)]
    for (length, task), n in (errors or {}).items():
        rows += [{"task": task, "length": length, "index": 100 + j, "score": None, "error": "timeout"}
                 for j in range(n)]
    metrics = S.aggregate(rows, skipped or {}, S.LENGTHS, resamples=2, task_skips=task_skips)
    if unclosed is not None:
        run = {"lengths": S.LENGTHS, "tasks": S.TASKS}
        metrics["strict"] = S.strict_metrics(run, rows, skipped or {}, task_skips, {"opens": True}, resamples=2)
    data = "RULER synthetic tasks; source files sha256: " + ", ".join(f"{k} {v}" for k, v in sorted(sources.items()))
    (results_dir / f"{model}.json").write_text(json.dumps({"model": model, "data": data, "other_metrics": metrics}))
    with gzip.open(results_dir / f"{model}.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "finished"}) + "\n")
    V.write_manifest(results_dir, [f"{model}.json", f"{model}.jsonl.gz"], V.RESULTS)  # as summarize.py does


WINDOW = "the context window does not hold this length"
FIT = "templated prompts do not fit"
# At 131072 the mean is 882 / 13 = 67.85, within 2 SE of the card's 65.56: the control passes.
LFM3_STEEP = {4096: by_category(98, 100, 90, 70), 8192: by_category(98, 90, 85, 68),
              16384: by_category(96, 80, 75, 66), 32768: by_category(94, 60, 65, 60),
              65536: by_category(92, 45, 50, 55), 131072: by_category(84, 30, 40, 50)}


def clear_case(results_dir, lfm3_errors=None):
    write_model(results_dir, C.LFM3, LFM3_STEEP, errors=lfm3_errors)
    # Bielik through the API: 32768 does not fit with its system prompt, 65536 and 131072 exceed the window.
    write_model(results_dir, C.BIELIK, {4096: 70, 8192: 80, 16384: 90},
                skipped={32768: FIT, 65536: WINDOW, 131072: WINDOW})
    write_model(results_dir, C.SLAYER, {4096: 20}, skipped=dict.fromkeys(S.LENGTHS[1:], WINDOW))


def run_compare(results_dir):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = C.main(results_dir, resamples=200)
    return result, out.getvalue()


def test_compare_clear_case():
    with tempfile.TemporaryDirectory() as d:
        clear_case(Path(d))
        result, text = run_compare(Path(d))
        assert json.loads((Path(d) / "hypotheses.json").read_text()) == json.loads(json.dumps(result))
    assert result["control"]["measured"] == "PASS" and result["control"]["mean"] == 882 / 13
    assert result["control"]["status"] == "PASS" and "reading" not in result["control"]
    assert result["control"]["card"] == 65.56
    h = result["hypotheses"]
    assert h["R1"]["value"] == 882 / 13 and h["R1"]["n"] == 650
    # 92.6, 90.8, 86.9, then 81.7 at 32768; 16384 is above 85.6 by about 1 SE only, 8192 by more than 2
    e = h["R1"]["effective_length"]
    assert (e["point"], e["above_2_se"]) == (16384, 8192) and 0 < e["z"] < 2 and e["z"] == e["per_length"]["16384"]["z"]
    # 75 per aggregation task is 38 of 50 samples (round half to even): 76, so 16384 is (768 + 80 + 152 + 132) / 13
    assert abs(e["per_length"]["16384"]["mean"] - 1132 / 13) < 1e-9 and e["per_length"]["8192"]["z"] >= 2
    # across tasks (Amendment 8): t of the 13 task means against 85.6, df 12; qa (70) is below 85.6 already at 4096
    at4096 = by_category(98, 100, 90, 70).values()
    k = C.statystyka.klastrowe_wazone([(1, v - 85.6) for v in at4096])
    assert e["per_length"]["4096"]["across_tasks"] == {"se": k["se"], "t": k["t"], "df": 12, "p": k["p_t"]}
    assert e["tasks_below_at_shortest"] == ["qa_1", "qa_2"]
    assert e["above_across_tasks"] == max((int(x) for x, v in e["per_length"].items()
                                           if v["across_tasks"]["t"] > 0 and v["across_tasks"]["p"] <= 0.0455), default=None)
    # next to the rule: SE clustered by task, sign test, without the 2 lowest tasks (vt 30, cwe 40 before fwe 40)
    import math
    import statistics
    s = h["R1"]["sensitivity"]
    diffs = [v - 85.6 for v in by_category(84, 30, 40, 50).values()]
    t = statistics.fmean(diffs) / (statistics.stdev(diffs) / math.sqrt(13))
    assert abs(s["clustered"]["t"] - t) < 1e-9 and s["clustered"]["df"] == 12
    assert s["sign_test"] == {"below": 13, "tasks": 13, "p": 2 / 2 ** 13, "verdict": "clear"}
    assert s["without_lowest"]["tasks_dropped"] == ["vt", "cwe"]
    assert abs(s["without_lowest"]["mean"] - (84 * 8 + 40 + 50 + 50) / 11) < 1e-9
    assert C.sign_test(5, 13) == 2 * sum(math.comb(13, i) for i in range(6)) / 2 ** 13
    for name in ("R1", "R2"):
        assert (h[name]["verdict"], h[name]["outcome"]) == ("clear", "confirmed"), (name, h[name])
    # R3: both drops exceed retrieval's, so the point rule does not refute it; its strength has no clustered verdict
    # (tracing 1 task, aggregation 2), so it stays open, undetermined, without a p
    assert (h["R3"]["verdict"], h["R3"]["outcome"], h["R3"]["p"]) == ("undetermined", "open", None)
    # R2 over the lengths both models hold: Bielik's 32768 is null, so 4096-16384.
    assert h["R2"]["lengths"] == [4096, 8192, 16384] and h["R2"]["lengths_excluded"] == [32768, 65536, 131072]
    assert len(h["R2"]["comparisons"]) == 1 and h["R2"]["value"] < 0
    assert abs(h["R2"]["slopes"][C.BIELIK]["slope"] - 10) < 1e-9  # 70, 80, 90 per doubling
    drops = h["R3"]["drops"]
    assert {c: d["drop"] for c, d in drops.items()} == {"retrieval": 14, "tracing": 70, "aggregation": 50, "qa": 20}
    assert drops["retrieval"]["se_clustered"] == 0  # every niah task drops by 14
    assert [drops[c]["verdict_clustered"] for c in ("tracing", "aggregation", "qa")] == ["undetermined"] * 3
    assert [c["verdict_clustered"] for c in h["R3"]["comparisons"]] == ["undetermined", "undetermined"]
    # each category against retrieval (drop 14), not against qa (drop 20)
    assert [c["value"] for c in h["R3"]["comparisons"]] == [70 - 14, 50 - 14]
    assert result["models"][C.BIELIK]["excluded_lengths"] == {"32768": FIT, "65536": WINDOW, "131072": WINDOW}
    assert result["models"][C.BIELIK]["per_length"]["131072"] is None
    assert result["models"][C.SLAYER]["per_length"]["4096"] == 20
    assert f"excluded: {C.BIELIK} @ 32768: {FIT}" in text
    assert sum(line.startswith("deviation: ") for line in text.splitlines()) == len(C.DEVIATIONS) == 4


# The shape of the real LFM3-1.7B run: retrieval drops a lot on two niah tasks only, tracing barely moves.
R3_SHAPE_4096 = {**dict.fromkeys(S.TASKS, 100), "cwe": 84, "fwe": 84, "qa_1": 76, "qa_2": 78}
R3_SHAPE_131072 = {**dict(zip(S.CATEGORIES["retrieval"], [100, 100, 96, 98, 20, 2, 100, 100])),
                   "vt": 98, "cwe": 0, "fwe": 88, "qa_1": 72, "qa_2": 64}


def test_r3_verdict_uses_the_se_clustered_by_task():
    """PROTOCOL.md R3: 'drop per category; SE clustered by task'. The sample-level SE (tasks fixed) makes tracing -
    retrieval look clear; clustered by task it is t = -21 / (sd of the 8 retrieval drops / sqrt 8) with df 7, and with
    1 tracing task there is no clustered verdict: undetermined, no p in Holm."""
    import math
    import statistics
    with tempfile.TemporaryDirectory() as d:
        write_model(Path(d), C.LFM3, {4096: R3_SHAPE_4096, 131072: R3_SHAPE_131072})
        result, text = run_compare(Path(d))
    h = result["hypotheses"]
    r3 = h["R3"]
    retrieval = [0, 0, 4, 2, 80, 98, 0, 0]
    assert {c: d["drop"] for c, d in r3["drops"].items()} == {"retrieval": 23, "tracing": 2, "aggregation": 40, "qa": 9}
    tracing, aggregation = r3["comparisons"]
    # against retrieval (23), not qa (9): -21 and 17, not -7 and 31
    assert (tracing["value"], aggregation["value"]) == (2 - 23, 40 - 23)
    se = statistics.stdev(retrieval) / math.sqrt(8)
    assert abs(tracing["se_clustered"] - se) < 1e-9 and tracing["df"] == 7
    assert abs(tracing["t"] - (-21 / se)) < 1e-9 and abs(tracing["p_t"] - C.statystyka.p_t(-21 / se, 7)) < 1e-12
    assert tracing["verdict_clustered"] == aggregation["verdict_clustered"] == "undetermined"
    assert aggregation["df"] == 1 and aggregation["tasks"] == [2, 8]
    # the point rule as coded before the results: tracing's drop (2) is not larger than retrieval's (23): refuted;
    # its strength across tasks has no clustered verdict
    assert (r3["verdict"], r3["outcome"], r3["p"], r3["p_holm"]) == ("undetermined", "refuted", None, None)
    assert r3["refuted"] is True and "refuted = not all(value > 0)" in r3["outcome_rule"]
    w = r3["without_largest_retrieval_drops"]
    assert w["tasks_dropped"] == ["niah_multikey_3", "niah_multikey_2"] and w["of"] == 8
    assert w["retrieval_drop"] == 1.0 and w["tracing_minus_retrieval"]["value"] == 1.0  # 6 tasks drop 0,0,4,2,0,0
    assert abs(w["share_of_retrieval_drop"] - 178 / 184) < 1e-12
    assert r3["t"] == tracing["t"] and r3["z"] is None and "tracing, aggregation" in r3["undetermined_reason"]
    # the sample-level reading is kept, as descriptive: there it is far beyond 3 SE
    assert r3["descriptive_sample"]["z"] < -3 and r3["descriptive_sample"]["verdict"] == "clear"
    assert tracing["sample"]["z"] == r3["descriptive_sample"]["z"]
    assert "R3 refuted by the point rule" in text and "strength undetermined: fewer than 3 tasks in tracing" in text
    assert f"t {tracing['t']:.2f} (df 7)" in text


def test_compare_noise_case_holm_and_control_fail():
    with tempfile.TemporaryDirectory() as d:
        write_model(Path(d), C.LFM3, {**dict.fromkeys(S.LENGTHS[:-1], 86), 131072: 84})
        write_model(Path(d), C.BIELIK, dict.fromkeys(S.LENGTHS[:4], 86), skipped={65536: WINDOW, 131072: WINDOW})
        result, text = run_compare(Path(d))
    assert result["control"]["measured"] == "FAIL" and result["control"]["status"] == C.CONTROL_FAIL
    assert result["control"]["reading"] == C.CONTROL_READING and "after the control had failed" in result["control"][
        "amendment_4"]
    assert text.index(": FAIL (as measured)") < text.index("| hypothesis |")
    h = result["hypotheses"]
    assert (h["R1"]["verdict"], h["R1"]["outcome"]) == ("noise", "open") and h["R1"]["value"] == 84
    # LFM3 and Bielik are both flat over 4096-32768: equal slopes, z = 0, under 2 SE, so R2 is refuted.
    assert (h["R2"]["verdict"], h["R2"]["outcome"]) == ("noise", "refuted") and abs(h["R2"]["z"]) < 1e-9
    assert h["R2"]["lengths"] == [4096, 8192, 16384, 32768]
    # every category drops by 2: retrieval's drop is not smaller, refuted by the point rule; no clustered p
    assert (h["R3"]["outcome"], h["R3"]["verdict"]) == ("refuted", "undetermined")
    assert h["R3"]["value"] == 0 and h["R3"]["p"] is None
    assert h["R3"]["descriptive_sample"]["retrieval_drop_not_smaller"] is True
    # Holm, m = 3 with R3 counted but without a p: the smaller p gets 3p, the other max(previous, 2p), capped at 1.
    rows = sorted((h["R1"], h["R2"]), key=lambda x: x["p"])
    expected, previous = [], 0.0
    for rank, row in enumerate(rows):
        previous = max(previous, min(1.0, (3 - rank) * row["p"]))
        expected.append(previous)
    assert [row["p_holm"] for row in rows] == expected and h["R3"]["p_holm"] is None
    assert rows[0]["p_holm"] == min(1.0, 3 * rows[0]["p"]) > rows[0]["p"]


def test_compare_errors_are_left_out_not_zero():
    with tempfile.TemporaryDirectory() as clean, tempfile.TemporaryDirectory() as noisy:
        clear_case(Path(clean))
        clear_case(Path(noisy), lfm3_errors={(131072, "niah_single_1"): 3, (4096, "vt"): 2})
        base, _ = run_compare(Path(clean))
        result, text = run_compare(Path(noisy))
    assert result["models"][C.LFM3]["errors_excluded"] == {"4096": 2, "131072": 3}
    assert "errors left out: lfm3-1.7b: 2 @ 4096, 3 @ 131072" in text
    for name in ("R1", "R3"):
        assert result["hypotheses"][name]["value"] == base["hypotheses"][name]["value"]
        assert result["hypotheses"][name]["n"] == base["hypotheses"][name]["n"]


def test_compare_missing_model_is_not_run_and_holm_keeps_m_3():
    with tempfile.TemporaryDirectory() as d:
        clear_case(Path(d))
        for suffix in (".json", ".jsonl.gz"):
            (Path(d) / f"{C.BIELIK}{suffix}").unlink()
        result, text = run_compare(Path(d))
        for suffix in (".json", ".jsonl.gz"):
            (Path(d) / f"{C.LFM3}{suffix}").unlink()
        no_lfm3, _ = run_compare(Path(d))
    h = result["hypotheses"]
    assert result["control"]["measured"] == "PASS"  # the control needs LFM3 only
    assert (h["R2"]["verdict"], h["R2"]["outcome"], h["R2"]["missing"]) == ("not run", "not run", [C.BIELIK])
    assert f"| R2 | missing: {C.BIELIK} |" in text
    assert result["models"][C.BIELIK] is None and result["holm_m"] == 3
    # m stays 3 with R2 not run and R3 without a p (undetermined): R1's p is multiplied by 3, not 1
    assert h["R1"]["p_holm"] == min(1.0, 3 * h["R1"]["p"]) and h["R3"]["p_holm"] is None
    assert no_lfm3["control"] == {"status": "not run", "missing": [C.LFM3]}
    assert all(x["verdict"] == "not run" for x in no_lfm3["hypotheses"].values())


QA2_SKIP = "RULER's qa_2 generator cannot fit a sample into 4096 tokens with this tokenizer"


def test_task_skip_is_null_not_zero_and_length_is_partial():
    tasks = S.TASKS
    rows = rows_for(4096, {t: [100.0, 100.0] for t in tasks if t != "qa_2"})
    rows += rows_for(8192, {t: [100.0] for t in tasks})
    m = S.aggregate(rows, {}, [4096, 8192], tasks, resamples=50, task_skips={4096: {"qa_2": QA2_SKIP}})
    l4 = m["per_length"]["4096"]
    assert l4["score"] == 100.0 and l4["n"] == 24  # mean over the 12 generated tasks, not 12 x 100 / 13 = 92.31
    assert l4["partial"] is True and l4["skipped_tasks"] == {"qa_2": QA2_SKIP}
    assert m["per_task"]["4096"]["qa_2"] is None and m["errors"]["4096"] == {}
    assert m["per_category"]["4096"]["qa"] == 100.0  # qa_1 only
    assert "partial" not in m["per_length"]["8192"]
    # a partial headline length is not the 13-task headline: null with the reason
    run = {"model": "slayer1b-1.09-k70000", "date": "2026-11-22", "ruler_commit": "db43f92", "seed": 20261122,
           "num_samples": 50, "data_sources": {}, "settings": {}}
    metrics = {"per_length": {"131072": {**l4}}}
    result = S.result_json(run, metrics)
    assert result["score"] is None and result["reason"] == "partial at 131072: RULER could not generate qa_2"
    assert result["other_metrics"]["per_length"]["131072"]["score"] == 100.0  # kept as a descriptive number


def test_compare_partial_length_is_not_comparable():
    with tempfile.TemporaryDirectory() as d:
        write_model(Path(d), C.LFM3, LFM3_STEEP, task_skips={131072: {"qa_2": QA2_SKIP}, 8192: {"qa_2": QA2_SKIP}})
        write_model(Path(d), C.BIELIK, {4096: 70, 8192: 80, 16384: 90, 32768: 95},
                    skipped={65536: WINDOW, 131072: WINDOW})
        result, text = run_compare(Path(d))
    reason = "partial: RULER could not generate qa_2; not comparable (13-task mean undefined)"
    assert result["control"] == {"status": "not run", "missing": [f"{C.LFM3} @ 131072: {reason}"]}
    h = result["hypotheses"]
    assert h["R1"]["verdict"] == "not run" and h["R1"]["missing"] == [f"{C.LFM3} @ 131072: {reason}"]
    assert h["R3"]["verdict"] == "not run"  # needs 4096 and 131072 complete
    assert h["R2"]["lengths"] == [4096, 16384, 32768]  # 8192 is partial for LFM3
    assert result["models"][C.LFM3]["partial_lengths"]["131072"]["skipped_tasks"] == ["qa_2"]
    assert result["models"][C.LFM3]["per_length"]["131072"] is None
    assert f"excluded: {C.LFM3} @ 131072: {reason}" in text and "control: not run" in text
    # Amendment 6, the real case: Bielik 4096 partial (qa_2), 8192 and 16384 complete, 32768 does not fit. Two
    # complete shared lengths: R2 is not decided and not tested; the means are shown, descriptive only.
    with tempfile.TemporaryDirectory() as d:
        write_model(Path(d), C.LFM3, LFM3_STEEP)
        write_model(Path(d), C.BIELIK, {4096: 70, 8192: 80, 16384: 90},
                    skipped={32768: FIT, 65536: WINDOW, 131072: WINDOW}, task_skips={4096: {"qa_2": QA2_SKIP}})
        result, text = run_compare(Path(d))
    r2 = result["hypotheses"]["R2"]
    assert (r2["status"], r2["verdict"], r2["outcome"]) == (C.R2_NOT_DECIDED, "not decided", "not decided")
    assert "p" not in r2
    assert r2["lengths"] == [8192, 16384] and list(r2["descriptive"]) == ["4096", "8192", "16384"]
    assert r2["descriptive"]["4096"][C.BIELIK] == {"mean": 70.0, "tasks": 12, "skipped_tasks": ["qa_2"]}
    d8 = r2["descriptive"]["8192"]
    assert {m: d8[m] for m in (C.LFM3, C.BIELIK)} == {
        C.LFM3: {"mean": result["models"][C.LFM3]["per_length"]["8192"], "tasks": 13},
        C.BIELIK: {"mean": 80.0, "tasks": 13}}
    # Amendment 8: Bielik minus LFM3 on the same tasks, SE from independent bootstraps, t across tasks (paired)
    import statistics
    lfm3_8192 = by_category(98, 90, 84, 68)  # 85 per aggregation task is 42 of 50 samples: 84
    gaps = {t: 80 - v for t, v in lfm3_8192.items()}
    g = d8["bielik_minus_lfm3"]
    assert abs(g["value"] - statistics.fmean(gaps.values())) < 1e-9 and g["tasks"] == 13 and g["se"] > 0
    assert abs(g["z"] - g["value"] / g["se"]) < 1e-9
    k = C.statystyka.klastrowe_wazone([(1, x) for x in gaps.values()])
    assert g["across_tasks"] == {"t": k["t"], "df": 12, "p": k["p_t"]}
    w = g["without_largest_gap"]  # retrieval tasks (98) and qa (68) gaps: -18 and 12; 8 retrieval ties -> by name
    assert (w["task"], w["gap"], w["tasks"]) == ("niah_single_3", -18, 12)
    assert abs(w["value"] - statistics.fmean(v for t, v in gaps.items() if t != "niah_single_3")) < 1e-9
    # 4096: Bielik has 12 tasks (no qa_2), the difference is over those 12, Bielik's partial scores included
    assert r2["descriptive"]["4096"]["bielik_minus_lfm3"]["tasks"] == 12
    lfm3_4096 = result["models"][C.LFM3]["per_length"]["4096"]
    assert f"| R2 | {C.R2_NOT_DECIDED} | - | - | -" in text
    # LFM3 on the 12 tasks Bielik has at 4096: 784 + 100 + 180 + 70 over 12, next to its 13-task mean
    assert r2["descriptive"]["4096"][C.LFM3] == {"mean": lfm3_4096, "tasks": 13, "mean_on_shared_tasks": 94.5,
                                                 "shared_tasks": 12}
    assert f"| 4096 | {lfm3_4096:.2f}; 94.50 on the same 12 tasks | 70.00 (12 tasks, no qa_2) |" in text
    assert r2["data_parity"] == {"same": True, "differs": {}} and r2["caveats"][-1] == "same RULER source files"
    assert any(c.startswith("a comparison of modes, not of models") for c in r2["caveats"])
    r1 = result["hypotheses"]["R1"]
    assert r1["p_holm"] == min(1.0, 3 * r1["p"])  # m stays 3 with R2 not decided and R3 undetermined


def test_compare_flags_ruler_source_files_that_differ():
    """RULER downloads the essays live: two models' data can come from different essay files. compare.py names the
    difference, and refuses the R2 test (different haystack text) when there are lengths to test it on."""
    other = {**SOURCES, "PaulGrahamEssays.json": "58e35253" + "0" * 56}
    with tempfile.TemporaryDirectory() as d:
        write_model(Path(d), C.LFM3, LFM3_STEEP)
        write_model(Path(d), C.BIELIK, {4096: 70, 8192: 80, 16384: 90}, sources=other,
                    skipped={32768: FIT, 65536: WINDOW, 131072: WINDOW})
        tested, text = run_compare(Path(d))
    with tempfile.TemporaryDirectory() as d:
        write_model(Path(d), C.LFM3, LFM3_STEEP)
        write_model(Path(d), C.BIELIK, {8192: 80, 16384: 90}, sources=other,
                    skipped={4096: FIT, 32768: FIT, 65536: WINDOW, 131072: WINDOW})
        descriptive, _ = run_compare(Path(d))
    r2 = tested["hypotheses"]["R2"]
    note = "RULER source files differ: PaulGrahamEssays.json lfm3-1.7b 8d31e1b6, bielik-11b-v3.1 58e35253"
    assert (r2["status"], r2["verdict"], r2["outcome"]) == (C.R2_NOT_COMPARABLE, "not decided", "not decided")
    assert "p" not in r2 and r2["missing"][0].startswith(f"{C.LFM3} vs {C.BIELIK}: {note}")
    assert r2["data_parity"]["differs"] == {"PaulGrahamEssays.json": {C.LFM3: SOURCES["PaulGrahamEssays.json"],
                                                                     C.BIELIK: other["PaulGrahamEssays.json"]}}
    assert any(note in w for w in tested["warnings"]) and f"warning: {C.LFM3} vs {C.BIELIK}: {note}" in text
    assert tested["models"][C.BIELIK]["data_sources"] == other
    d2 = descriptive["hypotheses"]["R2"]
    assert d2["status"] == C.R2_NOT_DECIDED and d2["caveats"][-1].startswith(note)


def control_run(mean, se):
    """A fake LFM3 run for compare.control: the mean at 131072 is `mean`, its bootstrap SE exactly `se`."""
    d = se / 2 ** 0.5  # stdev of [mean - d, mean + d] is d * sqrt(2)
    return {"point": {C.LONG: dict.fromkeys(S.TASKS, mean)}, "resamples": 2,
            "boot": {C.LONG: {t: [mean - d, mean + d] for t in S.TASKS}},
            "scores": {C.LONG: {t: [mean] for t in S.TASKS}}}


def test_control_passes_within_2_se_only():
    for z, status in ((0.0, "PASS"), (1.9, "PASS"), (-1.9, "PASS"), (2.1, "FAIL"), (-2.1, "FAIL"), (2.5, "FAIL"),
                      (-2.9, "FAIL")):
        c = C.control({C.LFM3: control_run(C.CONTROL_CARD + z * 1.5, 1.5)})
        assert abs(c["z"] - z) < 1e-9 and abs(c["se"] - 1.5) < 1e-9, (z, c)
        assert c["measured"] == status and c["status"] == (C.CONTROL_FAIL if status == "FAIL" else "PASS"), (z, c)
        assert ("reading" in c) == (status == "FAIL") and "not comparable" not in c["status"]
    assert C.CONTROL_CARD == 65.56


def test_request_body_sends_protocol_sampling_seed_and_output_limit():
    import argparse
    args = argparse.Namespace(model="lfm3-1.7b", margin=256, temperature=0.6, top_p=0.95, seed=20261122)
    sample = {"index": 3, "input": "Find the number.", "answer_prefix": " Answer:"}
    assert P.request_body(args, sample, 1000, 32768, {}) == {
        "model": "lfm3-1.7b", "messages": [{"role": "user", "content": "Find the number. Answer:"}],
        "max_tokens": 32768 - 1000 - 256, "temperature": 0.6, "top_p": 0.95, "seed": 20261122}
    body = P.request_body(args, sample, 5000, 262144, {"chat_template_kwargs": {"enable_thinking": True}})
    assert body["max_tokens"] == 262144 - 5000 - 256 and body["chat_template_kwargs"] == {"enable_thinking": True}


def test_run_sh_carries_the_protocol_sampling():
    text = (BENCH / "run.sh").read_text(encoding="utf-8")
    values = {k: v for k, v in (line.split("=", 1) for line in text.splitlines()
                                if line.split("=", 1)[0] in ("SEED", "TEMPERATURE", "TOP_P", "NUM_SAMPLES"))}
    assert values == {"SEED": "20261122", "NUM_SAMPLES": "50", "TEMPERATURE": "0.6", "TOP_P": "0.95"}
    assert '--seed "$SEED" --temperature "$TEMPERATURE"' in text and '--top-p "$TOP_P"' in text
    protocol = (BENCH / "PROTOCOL.md").read_text(encoding="utf-8")
    assert "temperature 0.6, top_p 0.95" in protocol and "one sampling seed (20261122) per request" in protocol


def test_last_attempt_of_a_sample_wins():
    with tempfile.TemporaryDirectory() as d:
        raw = Path(d) / "niah_single_1.jsonl"
        raw.write_text("".join(json.dumps(r) + "\n" for r in [
            {"index": 0, "error": "HTTP 500"}, {"index": 0, "output": "a"},
            {"index": 1, "output": "b"}, {"index": 1, "error": "HTTP 503"}]))
        latest = latest_records(raw)
    assert latest == {0: {"index": 0, "output": "a"}, 1: {"index": 1, "error": "HTTP 503"}}


# LiquidAI/LFM3-1.7B @ 1da06bec generation_config.json, the fields vLLM reads
LFM3_CONFIG = {"bos_token_id": 124894, "do_sample": True, "eos_token_id": [124900], "pad_token_id": 124893,
               "repetition_penalty": 1.1, "temperature": 0.1, "top_k": 50, "transformers_version": "5.12.1"}
LFM3_SETTINGS = {"weights": "LiquidAI/LFM3-1.7B @ 1da06bec6a819da10b54c67e5c90972b46d81871",
                 "context_window": 262144, "seed": 20261122, "serving": "vLLM 0.34.0, bfloat16",
                 "max_tokens": "context window minus templated input", "temperature": 0.6, "top_p": 0.95,
                 "scored": "text after the last </think>"}


def lfm3_config(repo, revision):
    assert (repo, revision) == ("LiquidAI/LFM3-1.7B", "1da06bec6a819da10b54c67e5c90972b46d81871")
    return LFM3_CONFIG


def test_effective_sampling_per_serving_path():
    vllm = V.sampling(LFM3_SETTINGS, lfm3_config)
    # vLLM 0.34.0 fills what the request does not set from generation_config.json (PROTOCOL.md, Amendment 3)
    assert vllm["from_generation_config"] == {"repetition_penalty": 1.1, "top_k": 50}
    assert vllm["effective"] == {"repetition_penalty": 1.1, "presence_penalty": 0.0, "frequency_penalty": 0.0,
                                 "temperature": 0.6, "top_p": 0.95, "top_k": 50, "min_p": 0.0, "seed": 20261122,
                                 "max_tokens": "per request: context window minus templated input"}
    api = V.sampling({**LFM3_SETTINGS, "serving": "Fabryka AI API, https://fabryka.ai/v1/chat/completions",
                      "weights": "speakleash/Bielik-11B-v3.1-Instruct @ d6e755d3"}, read_config=None)
    assert api == {"sent": {"temperature": 0.6, "top_p": 0.95, "seed": 20261122,
                            "max_tokens": "per request: context window minus templated input"},
                   "server_defaults": "unknown (Fabryka API)"}
    slayer = V.sampling({"serving": "research/common/slayer_lm.py, bfloat16", "temperature": 0.0, "seed": 20261122,
                         "max_tokens": "RULER per-task answer budget", "weights": "SlayerLab/x @ y"})
    assert slayer["effective"]["decoding"].startswith("greedy") and slayer["sent"] == {
        "max_tokens": "RULER per-task answer budget"}


WINDOW_8192 = "the 4096-token context window does not hold a 8192-token RULER sample"


def fake_out_dir(root):
    """An out dir as run.sh leaves it: 4096 with niah_single_1 (two attempts per sample) and qa_2 skipped by RULER's
    generator, 8192 outside the window. Last attempt wins: sample 0 -> 100, sample 1 -> error (first wins: 0, 100)."""
    out = root / "out" / "lfm3-1.7b"
    (out / "8192").mkdir(parents=True)
    (out / "8192" / "skip.json").write_text(json.dumps({"reason": WINDOW_8192}))
    (out / "run.json").write_text(json.dumps({
        "model": "lfm3-1.7b", "date": "2026-11-22", "ruler_commit": "db43f92", "seed": 20261122, "num_samples": 2,
        "limit": None, "tasks": ["niah_single_1", "qa_2"], "lengths": [4096, 8192],
        "data_sources": {"squad.json": "abc"}, "settings": LFM3_SETTINGS}))
    data = out / "4096" / "data"
    (data / "niah_single_1").mkdir(parents=True)
    (data / "niah_single_1" / "validation.jsonl").write_text("".join(
        json.dumps({"index": i, "input": "...", "answer_prefix": "", "outputs": ["1234567"], "length": 4000}) + "\n"
        for i in range(2)))
    (data / "qa_2").mkdir()
    (data / "qa_2" / "skip.json").write_text(json.dumps({"reason": QA2_SKIP}))
    (out / "4096" / "raw").mkdir()
    (out / "4096" / "raw" / "niah_single_1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [
        {"index": 0, "output": "<think>1234567</think>no idea", "finish_reason": "stop", "output_tokens": 5},
        {"index": 1, "output": "<think>x</think>1234567", "finish_reason": "stop", "output_tokens": 3},
        {"index": 0, "output": "<think>x</think>It is 1234567.", "finish_reason": "stop", "output_tokens": 6},
        {"index": 1, "error": "HTTP 500: overloaded"}]))
    return out


# What the pinned templates render for one user message with the generation prompt (provenance.reasoning)
LFM3_PROMPT_END = "<|im_start|>user\nProbe.<|im_end|>\n<|im_start|>assistant\n<think>"
BIELIK_PROMPT_END = "<|im_start|>user\nProbe.<|im_end|>\n<|im_start|>assistant\n<think></think>"


def lfm3_prompt(repo, revision):
    assert (repo, revision) == ("LiquidAI/LFM3-1.7B", "1da06bec6a819da10b54c67e5c90972b46d81871")
    return LFM3_PROMPT_END


def summarize_fake(out, root, render=lfm3_prompt, **kwargs):
    return S.summarize_run(out, root / "results" / "lfm3-1.7b", keep, dict.fromkeys(S.TASKS, match_all),
                           read_config=lfm3_config, render=render, **kwargs)


def stops(fn, text):
    try:
        fn()
    except SystemExit as e:
        assert text in str(e), str(e)
        return
    raise AssertionError(f"did not stop ({text})")


def test_summarize_scores_last_attempt_and_task_skip_as_null():
    with tempfile.TemporaryDirectory() as d:
        out = fake_out_dir(Path(d))
        result = summarize_fake(out, Path(d))
        with gzip.open(Path(d) / "results" / "lfm3-1.7b.jsonl.gz", "rt") as f:
            lines = [json.loads(x) for x in f]
    m = result["other_metrics"]
    assert [(r["index"], r["score"]) for r in lines] == [(0, 100.0), (1, None)]
    assert m["per_task"]["4096"] == {"niah_single_1": 100.0, "qa_2": None}
    assert m["errors"]["4096"] == {"niah_single_1": 1}
    assert m["per_length"]["4096"]["score"] == 100.0 and m["per_length"]["4096"]["n"] == 1
    assert m["per_length"]["4096"]["partial"] is True and m["per_length"]["4096"]["skipped_tasks"] == {"qa_2": QA2_SKIP}
    assert m["per_length"]["8192"] == {"score": None, "reason": WINDOW_8192}
    assert result["score"] is None and result["reason"] == "length not run"


def test_summarize_old_out_dir_records_gaps_and_writes_manifests():
    """An out dir from a run.sh before generation.jsonl and inputs.sha256.json: summarized, gaps null with reasons."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        out = fake_out_dir(root)
        result = summarize_fake(out, root)
        again = summarize_fake(out, root)
        manifest = json.loads((root / "results" / V.RESULTS).read_text())
        files = {n: V.sha256(root / "results" / n) for n in ("lfm3-1.7b.json", "lfm3-1.7b.jsonl.gz")}
        with open(out / "4096" / "raw" / "niah_single_1.jsonl", "a") as f:
            f.write(json.dumps({"index": 1, "output": "1234567", "finish_reason": "stop", "output_tokens": 1}) + "\n")
        stops(lambda: summarize_fake(out, root), "sha256 differs")
    prov = result["provenance"]
    assert prov["generation"] is None and "no generation.jsonl" in prov["generation_reason"]
    assert prov["summarize"]["code"] == V.code_version()
    assert prov["summarize"]["runner_sha256"]["summarize.py"] == V.sha256(BENCH / "summarize.py")
    assert set(prov["summarize"]["runner_sha256"]) == set(V.RUNNER_FILES)
    assert {"gpu", "platform", "machine", "processor", "cpu_count"} <= set(prov["summarize"]["hardware"])
    sampling = result["settings"]["sampling"]
    assert sampling["from_generation_config"] == {"repetition_penalty": 1.1, "top_k": 50} and "recorded" in sampling
    assert len(result["warnings"]) == 3 and "no generation.jsonl" in result["warnings"][0]
    # lfm3-1.7b is in declared_provenance.json: the latest commit its run can be from, inferred from the record schema
    declared = prov["generation_declared"]
    assert declared["status"] == "inferred, not recorded" and declared["code"]["commit"].startswith("8377fa9a")
    assert declared["code"]["runner_sha256"]["predict.py"].startswith("b9d407cb")
    assert "out/box/ruler-lfm3-1.7b-outputs.tgz" in declared["archives_sha256"]
    assert result["warnings"][1].startswith("generation provenance inferred, not recorded: commit 8377fa9a, "
                                            "ca6e0254…8377fa9a: the five commits carry the same run.sh and predict.py")
    assert V.INPUTS in result["warnings"][2]
    assert again["warnings"] == result["warnings"]  # the manifest written by summarize.py keeps saying so
    assert manifest == files


def test_published_results_need_committed_runner_files():
    """The first summary was written by a summarize.py in no commit (sha256 d80f85f1..., tree dirty). Writing into
    results/ now stops while a runner file differs from HEAD; a temp dir (tests, smoke runs) is not checked."""
    import shutil
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "research" / "benchmarks" / "ruler-128k"
        root.mkdir(parents=True)
        for name in ("run.sh", "summarize.py"):
            shutil.copy(BENCH / name, root / name)
        git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "x"], check=True)
        clean = V.uncommitted_runner_files(root)
        (root / "summarize.py").write_text("# changed\n")
        (root / "report.py").write_text("# new\n")
        dirty = V.uncommitted_runner_files(root)
        stops(lambda: V.require_committed("summarize.py", root), "runner files differ from the commit")
    assert clean == [] and dirty == ["report.py", "summarize.py"]  # relative to the checkout (here: the bench dir)
    assert "declared_provenance.json" in V.RUNNER_FILES and "../../tools/statystyka.py" in V.RUNNER_FILES


def test_summarize_new_out_dir_carries_generation_provenance_and_checks_inputs():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        out = fake_out_dir(root)
        entry = V.record_generation(out, lfm3_config, lfm3_prompt)
        V.record_inputs(out)
        result = summarize_fake(out, root)
        (out / "4096" / "raw" / "qa_2.jsonl").write_text("{}\n")
        stops(lambda: summarize_fake(out, root), "not in")
        (out / "4096" / "raw" / "qa_2.jsonl").unlink()
        (out / "8192" / "skip.json").unlink()
        stops(lambda: summarize_fake(out, root), "missing: 8192/skip.json")
        (out / "8192" / "skip.json").write_text(json.dumps({"reason": WINDOW_8192}))
        with open(out / "generation.jsonl", "a") as f:
            f.write(json.dumps({**entry, "sampling": V.sampling(LFM3_SETTINGS, lambda r, v: {})}) + "\n")
        V.record_inputs(out)
        stops(lambda: summarize_fake(out, root), "different sampling")
    assert result["warnings"] == []
    assert result["provenance"]["generation"] == [{k: entry[k] for k in ("time", "code", "runner_sha256", "hardware",
                                                                         "reasoning")}]
    assert entry["code"] == V.code_version() and entry["runner_sha256"]["predict.py"] == V.sha256(BENCH / "predict.py")
    assert result["settings"]["sampling"] == entry["sampling"]
    assert result["settings"]["sampling"]["effective"]["repetition_penalty"] == 1.1
    assert result["settings"]["temperature"] == 0.6


def test_readme_block_is_generated_from_the_results_files():
    """README.md's Results and Hypotheses block is byte for byte what report.py renders from results/ (whose sha256
    it checks first); a number swapped by hand in it makes the block differ (report.py --check exits 1)."""
    import report as Rp
    text = (BENCH / "README.md").read_text(encoding="utf-8")
    block = Rp.render()
    assert Rp.block_of(text) == block
    swapped = text.replace("| 71.69 ± 0.93 |", "| 71.68 ± 0.93 |", 1)
    assert swapped != text and Rp.block_of(swapped) != block
    # every results file is in the manifest the block lists
    assert all(f"`results/{name}`" in block for name in Rp.files(Rp.models()))


def test_exploratory_model_row_appears_only_with_its_results():
    """Slayer 1.12 is a fourth, exploratory row rendered only when both its result files exist (PROTOCOL.md,
    Amendment 11); without them the published README stays byte for byte the same."""
    import report as Rp
    m = "slayer1b-1.12-k4630"
    assert m not in Rp.models()  # no 1.12 run in the published results dir
    with tempfile.TemporaryDirectory() as d:
        results = Path(d) / "results"
        results.mkdir()
        (results / f"{m}.json").write_text("{}", encoding="utf-8")
        assert m not in Rp.models(results)  # both files are needed
        (results / f"{m}.jsonl.gz").write_bytes(b"")
        assert Rp.models(results)[m].startswith("Slayer 1B 1.12")
        assert {f"{m}.json", f"{m}.jsonl.gz"} <= set(Rp.files(Rp.models(results)))
        assert set(Rp.models(results)) == set(Rp.MODELS) | {m}


def test_chunked_attention_matches_sdpa():
    """`slayer_predict.chunked_attention`, which the whole Slayer 1.12 row runs on (PROTOCOL.md, Amendment 12), against
    torch's scaled_dot_product_attention on fixed random inputs: a causal prefill over several query blocks, the
    cached step's offset mask (`slayer_model.py`: `ones(T, P + T).tril(P)`), a single-token step without a mask, in
    float32 and in bfloat16 with float32 and model-dtype matmuls. Needs torch and lm-eval (slayer_lm), so the light CI
    job skips it."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("lm_eval")
    import slayer_predict as SP
    sdpa = torch.nn.functional.scaled_dot_product_attention
    g = torch.Generator().manual_seed(20261214)

    def qkv(tq, tk, dtype):
        return [torch.randn(2, 4, t, 16, generator=g).to(dtype) for t in (tq, tk, tk)]

    past, step = 50, 7
    mask = torch.ones(step, past + step, dtype=torch.bool).tril(past)
    for dtype, mm, tol in ((torch.float32, None, 1e-5), (torch.bfloat16, torch.float32, 2e-2),
                           (torch.bfloat16, None, 5e-2)):
        for (tq, tk), kwargs, chunk in (((70, 70), {"is_causal": True}, 32),
                                        ((step, past + step), {"attn_mask": mask}, 3),
                                        ((1, past), {}, 256)):
            q, k, v = qkv(tq, tk, dtype)
            expected = sdpa(q.float(), k.float(), v.float(), **kwargs)
            got = SP.chunked_attention(q, k, v, chunk=chunk, mm_dtype=mm, **kwargs)
            assert got.dtype == dtype and got.shape == expected.shape
            diff = (got.float() - expected).abs().max().item()
            assert diff < tol, (dtype, mm, tq, tk, diff)
    with pytest.raises(NotImplementedError):
        SP.chunked_attention(*qkv(4, 4, torch.float32), dropout_p=0.1)


def test_compare_checks_result_sha256():
    with tempfile.TemporaryDirectory() as d:
        clear_case(Path(d))
        result, text = run_compare(Path(d))
        assert result["warnings"] == [] and len(result["inputs_sha256"]) == 6
        assert result["provenance"]["code"] == V.code_version()
        (Path(d) / V.RESULTS).unlink()  # results summarized before results.sha256.json existed
        unrecorded, text = run_compare(Path(d))
        summary = Path(d) / f"{C.LFM3}.json"
        summary.write_text(summary.read_text() + "\n")
        stops(lambda: run_compare(Path(d)), "sha256 differs")
    assert len(unrecorded["warnings"]) == 3 and f"warning: {C.LFM3}: result files not in" in text


def strict_out_dir(root, settings):
    """One task at 131072, five samples: closed + right (stop), UNclosed + needle in the reasoning (stop), closed +
    wrong, an error, closed + right but cut at the limit (length). Pre-registered 100, 100, 0, -, 100 = 75;
    strict (no `</think>` -> 0): 100, 0, 0, -, 100 = 50. The flag is `</think>`, not finish_reason."""
    out = root / "out" / "lfm3-1.7b"
    (out / "131072" / "data" / "niah_single_1").mkdir(parents=True)
    (out / "run.json").write_text(json.dumps({
        "model": "lfm3-1.7b", "date": "2026-11-22", "ruler_commit": "db43f92", "seed": 20261122, "num_samples": 5,
        "limit": None, "tasks": ["niah_single_1"], "lengths": [131072], "data_sources": {}, "settings": settings}))
    (out / "131072" / "data" / "niah_single_1" / "validation.jsonl").write_text("".join(
        json.dumps({"index": i, "input": "...", "answer_prefix": "", "outputs": ["1234567"], "length": 131000}) + "\n"
        for i in range(5)))
    (out / "131072" / "raw").mkdir()
    (out / "131072" / "raw" / "niah_single_1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [
        {"index": 0, "output": "<think>x</think>It is 1234567.", "finish_reason": "stop", "output_tokens": 6},
        {"index": 1, "output": "<think>maybe 1234567 ... 1234567", "finish_reason": "stop", "output_tokens": 9},
        {"index": 2, "output": "<think>x</think>I do not know.", "finish_reason": "stop", "output_tokens": 6},
        {"index": 3, "error": "HTTP 500: overloaded"},
        {"index": 4, "output": "<think>x</think>1234567 1234567", "finish_reason": "length", "output_tokens": 9}]))
    return out


def test_strict_scoring_zeroes_outputs_without_think_end_and_keeps_pre_registered():
    with tempfile.TemporaryDirectory() as d:
        result = summarize_fake(strict_out_dir(Path(d), LFM3_SETTINGS), Path(d))
        with gzip.open(Path(d) / "results" / "lfm3-1.7b.jsonl.gz", "rt") as f:
            lines = [json.loads(x) for x in f]
    with tempfile.TemporaryDirectory() as d:
        slayer = summarize_fake(strict_out_dir(Path(d), {"serving": "research/common/slayer_lm.py, bfloat16",
                                                         "max_tokens": "RULER per-task answer budget"}), Path(d))
    m = result["other_metrics"]
    assert (result["score"], result["n"]) == (75.0, 4) and m["per_task"]["131072"]["niah_single_1"] == 75.0
    assert m["errors"]["131072"] == {"niah_single_1": 1}
    strict = m["strict"]
    assert strict["applies"] is True and strict["per_task"]["131072"]["niah_single_1"] == 50.0
    assert strict["per_length"]["131072"]["score"] == 50.0 and strict["per_length"]["131072"]["n"] == 4
    assert strict["no_think_end"] == {"131072": {"niah_single_1": 1}}
    assert (result["strict"]["score"], result["strict"]["n"], result["strict"]["rule"]) == (50.0, 4, S.STRICT_RULE)
    assert [(r["index"], r["score"], r.get("closed_think")) for r in lines] == [
        (0, 100.0, True), (1, 100.0, False), (2, 0.0, True), (3, None, None), (4, 100.0, True)]
    # Slayer: raw prompt, no reasoning block, so the strict variant does not apply (null with the reason)
    assert slayer["score"] == 75.0 and slayer["other_metrics"]["strict"]["applies"] is False
    assert slayer["strict"]["score"] is None and "raw prompt" in slayer["strict"]["reason"]


def test_compare_control_not_comparable_and_strict_next_to_pre_registered():
    with tempfile.TemporaryDirectory() as d:
        # LFM3 at 131072: 5 passing fwe samples never closed their reasoning -> strict 10 points lower on fwe
        write_model(Path(d), C.LFM3, {**LFM3_STEEP, 131072: {**LFM3_STEEP[131072], "fwe": 90}},
                    unclosed={(131072, "fwe"): 5})
        write_model(Path(d), C.BIELIK, {4096: 70, 8192: 80, 16384: 90},
                    skipped={32768: FIT, 65536: WINDOW, 131072: WINDOW})
        result, text = run_compare(Path(d))
    pre, strict = (882 + 50) / 13, (882 + 50 - 10) / 13
    c = result["control"]
    assert c["status"] == C.CONTROL_FAIL and c["measured"] == "FAIL" and c["mean"] == pre and c["z"] > 2
    assert abs(c["strict"]["mean"] - strict) < 1e-9
    assert f"z = {c['z']:.2f}: FAIL (as measured)" in text and f"control status: {C.CONTROL_FAIL}" in text
    assert f"control: {C.CONTROL_READING}" in text
    h = result["hypotheses"]
    assert h["R1"]["verdict"] != "not run" and h["R3"]["verdict"] != "not run"  # read despite the FAIL
    assert h["R1"]["value"] == pre and abs(h["R1"]["strict"]["value"] - strict) < 1e-9
    assert h["R1"]["strict"]["verdict"] == "clear" and h["R2"]["strict"]["verdict"] == "not run"  # Bielik: no strict
    assert h["R1"]["strict"]["effective_length"]["per_length"]["131072"]["mean"] == h["R1"]["strict"]["value"]
    assert h["R1"]["strict"]["sensitivity"]["sign_test"]["tasks"] == 13
    assert h["R3"]["strict"]["verdict"] == "undetermined" and h["R3"]["strict"]["t"] is not None  # fwe now spreads
    m = result["models"][C.LFM3]
    assert m["per_length"]["131072"] == round(pre, 2) and m["strict_per_length"]["131072"] == round(strict, 2)
    assert m["strict_per_length"]["4096"] == m["per_length"]["4096"]  # every output there closed its reasoning
    assert result["models"][C.BIELIK]["strict_per_length"] is None
    assert f"| {C.LFM3} | strict | " in text and f"| {C.LFM3} | pre-registered | " in text


BIELIK_SETTINGS = {**LFM3_SETTINGS, "serving": "Fabryka AI API, https://fabryka.ai/v1/chat/completions, model bielik",
                   "weights": "speakleash/Bielik-11B-v3.1-Instruct @ d6e755d356ad418d0f0e30b8c428db267415ddb9",
                   "context_window": 32768}


def test_reasoning_opens_only_when_the_prompt_ends_with_an_open_think():
    def prompt(text):
        return lambda repo, revision: text
    assert V.reasoning(LFM3_SETTINGS, prompt(LFM3_PROMPT_END))["opens"] is True
    assert V.reasoning(LFM3_SETTINGS, prompt(LFM3_PROMPT_END + "\n"))["opens"] is True
    closed = V.reasoning(BIELIK_SETTINGS, prompt(BIELIK_PROMPT_END))
    assert closed["opens"] is False and "closes the reasoning block" in closed["reason"]
    assert V.reasoning(BIELIK_SETTINGS, prompt("<|im_start|>assistant\n"))["opens"] is False
    slayer = V.reasoning({"serving": "research/common/slayer_lm.py, bfloat16"}, prompt(LFM3_PROMPT_END))
    assert slayer["opens"] is False and "raw prompt" in slayer["reason"]


def test_strict_does_not_apply_when_the_template_closes_reasoning():
    """Bielik's generation prompt ends `<think></think>`: its outputs never carry `</think>`, so strict scoring would
    zero every sample. Decided from the template (rendered now for an old out dir, or recorded in generation.jsonl)."""
    def bielik_prompt(repo, revision):
        assert repo == "speakleash/Bielik-11B-v3.1-Instruct"
        return BIELIK_PROMPT_END

    def no_render(repo, revision):
        raise AssertionError("generation.jsonl records it; nothing to render")

    with tempfile.TemporaryDirectory() as d:
        old = summarize_fake(strict_out_dir(Path(d), BIELIK_SETTINGS), Path(d), render=bielik_prompt)
    with tempfile.TemporaryDirectory() as d:
        out = strict_out_dir(Path(d), BIELIK_SETTINGS)
        V.record_generation(out, lfm3_config, bielik_prompt)
        recorded = summarize_fake(out, Path(d), render=no_render)
    with tempfile.TemporaryDirectory() as d:
        out = strict_out_dir(Path(d), LFM3_SETTINGS)
        V.record_generation(out, lfm3_config, lfm3_prompt)
        opened = summarize_fake(out, Path(d), render=no_render)
    for result in (old, recorded):
        assert result["score"] == 75.0  # pre-registered unchanged
        strict = result["other_metrics"]["strict"]
        assert strict["applies"] is False and "closes the reasoning block" in strict["reason"]
        assert result["strict"]["score"] is None and "<think></think>" in result["strict"]["reason"]
    assert "recorded" in old["other_metrics"]["strict"]["reasoning"]
    assert opened["strict"]["score"] == 50.0 and opened["other_metrics"]["strict"]["reasoning"]["opens"] is True


# API robustness and the event log (<out>/<model>/<length>/api-events.jsonl), as ../livecodebench-v6 tests it
class FakeAPI:
    """A local chat endpoint: the first `reset` requests drop the connection, the next `truncate` answer with a
    body shorter than its Content-Length, the next `fail` answer `fail_code`; then a normal answer. With `window`,
    /tokenize answers like vLLM's, counting one token per character of the user message, and the requests' bodies
    are kept in `bodies`."""

    def __init__(self, fail=0, fail_code=503, truncate=0, reset=0, body='{"error": "busy"}', window=None):
        import http.server
        import threading
        api, self.requests, self.bodies = self, [], []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                api.bodies.append((self.path, sent))
                if window is not None and self.path == "/tokenize":
                    data = json.dumps({"count": len(sent["messages"][0]["content"]), "max_model_len": window})
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data.encode("utf-8"))
                    return
                api.requests.append(self.path)
                n = len(api.requests)
                if n <= reset:
                    self.close_connection = True
                    return
                if n <= reset + truncate:
                    self.send_response(200)
                    self.send_header("Content-Length", "1000")
                    self.end_headers()
                    self.wfile.write(b'{"choices": ')
                    self.close_connection = True
                    return
                code, text = (fail_code, body) if n <= reset + truncate + fail else (200, json.dumps({
                    "choices": [{"message": {"content": "<think>x</think>1234567"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3}}))
                data = text.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def fake_ruler(root):
    """The two files of a RULER checkout that ruler.answer_budgets reads: niah 128 tokens, vt 30."""
    (root / "scripts" / "data" / "synthetic").mkdir(parents=True)
    (root / "scripts" / "synthetic.yaml").write_text("niah_single_1:\n  task: niah\nvt:\n  task: variable_tracking\n")
    (root / "scripts" / "data" / "synthetic" / "constants.py").write_text(
        'TASKS = {"niah": {"tokens_to_generate": 128}, "variable_tracking": {"tokens_to_generate": 30}}\n')
    return root


def run_predict(root, inputs, window):
    """predict.main on one length against FakeAPI's /tokenize (one token per character): inputs is task -> list of
    input lengths in characters. Returns (api, length dir)."""
    length_dir = root / "out" / "m" / "4096"
    for task, sizes in inputs.items():
        (length_dir / "data" / task).mkdir(parents=True)
        (length_dir / "data" / task / "validation.jsonl").write_text("".join(
            json.dumps({"index": i, "input": "x" * size, "answer_prefix": "", "outputs": ["1234567"]}) + "\n"
            for i, size in enumerate(sizes)))
    api = FakeAPI(window=window)
    argv = sys.argv
    sys.argv = ["predict.py", "--base-url", api.url, "--model", "m", "--length-dir", str(length_dir), "--tasks",
                *inputs, "--seed", "1", "--temperature", "0.6", "--top-p", "0.95", "--margin", "256",
                "--ruler-dir", str(fake_ruler(root / "ruler")), "--concurrency", "2", "--max-retries", "0"]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            P.main()
    finally:
        sys.argv = argv
        api.close()
    return api, length_dir


def test_fit_check_counts_margin_and_answer_budget():
    """A prompt fits when counted prompt + margin (256) + RULER's answer budget <= window. Each prompt below fits
    only without one of the two terms."""
    budgets = {"niah_single_1": 128, "vt": 30}
    jobs = [("niah_single_1", {"index": 0}), ("niah_single_1", {"index": 1}), ("niah_single_1", {"index": 2}),
            ("vt", {"index": 0})]
    counts = [(32768 - 256 - 128, 32768),  # exactly at the window: fits
              (32768 - 256 - 127, 32768),  # one over with both terms
              (32768 - 200, 32768),  # under the window with the margin alone (56 left), over with the budget
              (32768 - 100, 32768)]  # under the window with the budget alone (70 left), over with the margin
    assert P.too_long_prompts(jobs, counts, 256, budgets) == [
        ("niah_single_1", 1, 32385, 32768), ("niah_single_1", 2, 32568, 32768), ("vt", 0, 32668, 32768)]


def test_one_prompt_over_the_window_skips_the_whole_length():
    """PROTOCOL.md: a length that does not fit is `score: null` with the reason, not cut down to the samples that
    fit; nothing is sent. When every prompt fits, max_tokens = window - counted prompt - margin."""
    pytest.importorskip("yaml")  # ruler.answer_budgets reads RULER's synthetic.yaml; CI's light job has no PyYAML
    with tempfile.TemporaryDirectory() as d:
        api, length_dir = run_predict(Path(d), {"niah_single_1": [100, 200], "vt": [800]}, window=1000)
        skip = json.loads((length_dir / "skip.json").read_text())
        sent = [b for path, b in api.bodies if path == "/v1/chat/completions"]
        raw = sorted(p.name for p in (length_dir / "raw").glob("*.jsonl") if p.read_text())
    assert skip["reason"] == ("1 of 3 prompts do not fit: with the chat template the longest (vt #0) has 800 tokens, "
                              "which with a 256-token margin and RULER's answer budget of 30 exceeds the 1000-token "
                              "context window")
    assert sent == [] and raw == []
    with tempfile.TemporaryDirectory() as d:
        api, length_dir = run_predict(Path(d), {"niah_single_1": [100, 200], "vt": [700]}, window=1000)
        sent = sorted((b["messages"][0]["content"].count("x"), b["max_tokens"]) for path, b in api.bodies
                      if path == "/v1/chat/completions")
        records = {t: latest_records(length_dir / "raw" / f"{t}.jsonl") for t in ("niah_single_1", "vt")}
        assert not (length_dir / "skip.json").exists()
    assert sent == [(100, 1000 - 100 - 256), (200, 1000 - 200 - 256), (700, 1000 - 700 - 256)]
    assert records["vt"][0]["counted_prompt_tokens"] == 700 and len(records["niah_single_1"]) == 2


def test_a_second_generator_on_the_same_length_stops_before_reading_raw():
    """The cause of the 173 LFM3-1.7B samples with two records at 4096: a second predict.py on the same length read
    raw/ while the first still had requests in flight, sent those samples again, and both appended a record. With
    the first holding the length's lock, the second exits before it reads raw/ or sends anything (no raw/ appears);
    the lock is free again when the first ends."""
    with tempfile.TemporaryDirectory() as d:
        length_dir = Path(d) / "out" / "m" / "4096"
        with R.generation_lock(length_dir, "first"):
            with pytest.raises(SystemExit) as stopped:
                run_predict(Path(d), {"niah_single_1": [100, 200]}, window=1000)
            assert not (length_dir / "raw").exists()
        with R.generation_lock(length_dir, "after the first"):
            pass
    assert "another process is generating" in str(stopped.value.code)


def test_essay_haystack_pinned_part_and_samples_inside_it():
    """haystack.py: RULER's URL list gets the 49 GitHub essays at the pinned commit; an essay text that does not open
    with the pinned part (sha256) is refused; an essay sample counts as inside when its haystack, needles and
    whitespace left out, is a prefix of the pinned part (RULER's sentence split moves spaces: `good.[2]` ->
    `good. [2]`); a sample from text past the part counts as outside. run.sh runs both checks."""
    urls = "".join(f"{H.ESSAY_REPO}main/needlehaystack/PaulGrahamEssays/e{i}.txt\n" for i in range(49))
    assert H.pinned_urls(urls + "http://www.paulgraham.com/a.html\n").count(f"/raw/{H.COMMIT}/") == 49
    with pytest.raises(ValueError):
        H.pinned_urls(urls.split("\n", 1)[1])
    part = "July 2010 One essay, good.[2] More text here.\nSecond essay. Its end."
    pinned = H.PART_CHARS, H.PART_SHA256
    H.PART_CHARS, H.PART_SHA256 = len(part), hashlib.sha256(part.encode()).hexdigest()
    try:
        assert H.pinned_part(part + " Live essay from paulgraham.com.") == part
        with pytest.raises(ValueError):
            H.pinned_part("x" + part)
    finally:
        H.PART_CHARS, H.PART_SHA256 = pinned
    needle = "One of the special magic numbers for adhoc-result is: 9471756."
    inputs = ["July 2010 One essay, good. [2] " + needle + " More text",  # inside: needle, moved space
              "July 2010 One essay, good.[2] More text here. Second essay.",  # inside, across two essays
              "July 2010 One essay, good.[2] More text here. Second essay. Its end. Live essay"]  # past the part
    with tempfile.TemporaryDirectory() as d:
        data = Path(d) / "4096" / "data" / "niah_single_2"
        data.mkdir(parents=True)
        (data / "validation.jsonl").write_text("".join(json.dumps(
            {"index": i, "input": f"A special magic number is hidden.\n{text}\nWhat is it?"}) + "\n"
            for i, text in enumerate(inputs)))
        assert H.reach(Path(d), part) == {"4096": {"samples": 3, "max_chars": len(H.squeeze(inputs[2])), "outside": 1}}
    text = (BENCH / "run.sh").read_text(encoding="utf-8")
    assert 'haystack.py" urls' in text and 'haystack.py" check-file' in text and 'haystack.py" check-out "$OUT"' in text


class TemplateTokenizer:
    """Whitespace tokens and a chat template shaped like Bielik's: BOS, a provider system prompt, the user message,
    and a generation prompt that closes the reasoning block. transformers 5 returns a BatchEncoding when it
    tokenizes; this returns the same keys."""
    bos_token = "<s>"
    SYSTEM = "<|im_start|>system Jesteś asystentem . Dzisiaj jest 22 listopada . <|im_end|>"

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True):
        text = f"{self.bos_token} {self.SYSTEM} " + " ".join(
            f"<|im_start|>{m['role']} {m['content']} <|im_end|>" for m in messages)
        text += " <|im_start|>assistant <think></think>" if add_generation_prompt else ""
        return {"input_ids": text.split()} if tokenize else text

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [self.bos_token] * add_special_tokens + text.split()}


def test_api_prompt_count_is_the_templated_prompt_with_generation_prompt():
    """predict.py counts Bielik's prompts locally (the API has no /tokenize): the template with its defaults, BOS
    and provider system prompt included, plus the generation prompt; not the bare user text."""
    tok = TemplateTokenizer()
    sample = {"input": "Find the number . " * 10, "answer_prefix": " Answer:"}
    rendered = tok.apply_chat_template(P.messages(sample), add_generation_prompt=True, tokenize=False)
    assert rendered.startswith(tok.bos_token) and rendered.endswith("<think></think>")
    # 10 provider-prompt tokens, <|im_start|>user, <|im_end|>, then <|im_start|>assistant and <think></think>
    count = P.count_prompt(tok, sample)
    assert count == len(rendered.split()) == len(tok(sample["input"] + " Answer:")["input_ids"]) + 14


def bielik_tokenizer_dir():
    """Bielik 11B v3.1's tokenizer files at the pinned revision: $RULER_BIELIK_TOKENIZER, else the local HF cache."""
    import os
    if os.environ.get("RULER_BIELIK_TOKENIZER"):
        return os.environ["RULER_BIELIK_TOKENIZER"]
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download("speakleash/Bielik-11B-v3.1-Instruct",
                                 revision="d6e755d356ad418d0f0e30b8c428db267415ddb9",
                                 allow_patterns=V.TOKENIZER_FILES, local_files_only=True)
    except Exception:  # noqa: BLE001  not cached here (gated repo, no network in tests)
        return None


def test_bielik_prompt_count_with_its_own_bos_and_template():
    """The same with Bielik's own tokenizer, when transformers and the tokenizer are here (the bench .venv and the
    HF cache of a machine that ran Bielik): BOS and template come from the tokenizer, the count is the rendered
    prompt's token count and holds the provider system prompt."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("test_bielik_prompt_count_with_its_own_bos_and_template: no transformers here, not run")
        return
    path = bielik_tokenizer_dir()
    if path is None:
        print("test_bielik_prompt_count_with_its_own_bos_and_template: no Bielik tokenizer here, not run")
        return
    try:
        tok = AutoTokenizer.from_pretrained(path)
    except (ImportError, ValueError) as e:  # e.g. .venv-eval: transformers 4.x without sentencepiece/protobuf
        print(f"test_bielik_prompt_count_with_its_own_bos_and_template: tokenizer does not load here ({e}), not run")
        return
    sample = {"input": "Find the special magic number hidden in the text. " * 20, "answer_prefix": " Answer:"}
    count, window = P.local_counter(path, 32768)(sample)
    rendered = tok.apply_chat_template(P.messages(sample), add_generation_prompt=True, tokenize=False)
    ids = tok(rendered, add_special_tokens=False)["input_ids"]
    assert rendered.startswith(tok.bos_token) and ids[0] == tok.bos_token_id
    assert "<|im_start|>system" in rendered and rendered.rstrip().endswith("<think></think>")
    assert (count, window) == (len(ids), 32768)
    assert count - len(tok(P.messages(sample)[0]["content"])["input_ids"]) > 500  # the provider prompt is counted


def logged_client(url, path, retries=30):
    return P.Client(url, 5, retries, P.Gate(0.01, 1.0), "key", P.EventLog(path, 4096))


def read_events(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


CHAT = "/v1/chat/completions"


def test_api_429_is_retried_and_logged():
    api = FakeAPI(fail=2, fail_code=429)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / P.EVENTS
        try:
            response = logged_client(api.url, path).post(CHAT, {"model": "m"}, "qa_1", 7)
        finally:
            api.close()
        events = read_events(path)
    assert response["choices"][0]["finish_reason"] == "stop" and len(api.requests) == 3
    assert [(e["length"], e["task"], e["index"], e["endpoint"], e["attempt"], e["status"], e["action"], e["pause_s"])
            for e in events] == [(4096, "qa_1", 7, CHAT, 1, 429, "retry", 0.01),
                                 (4096, "qa_1", 7, CHAT, 2, 429, "retry", 0.02),
                                 (4096, "qa_1", 7, CHAT, 3, None, "recovered", None)]
    assert events[0]["error"] == '{"error": "busy"}' and events[0]["time"].endswith("+00:00")


def test_api_incomplete_read_and_reset_are_retried_like_a_5xx():
    api = FakeAPI(reset=1, truncate=2)  # a dropped connection, then two answers cut before their Content-Length
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / P.EVENTS
        try:
            response = logged_client(api.url, path).post(CHAT, {"model": "m"}, "vt", 1)
        finally:
            api.close()
        events = read_events(path)
    assert response["usage"]["completion_tokens"] == 3 and len(api.requests) == 4
    assert [e["action"] for e in events] == ["retry", "retry", "retry", "recovered"]
    assert all(e["status"] is None for e in events)
    assert "IncompleteRead" in events[1]["error"] and "IncompleteRead" in events[2]["error"]


def test_api_failures_logged_with_counts():
    long_error = '{"error": "' + "x" * 400 + '"}'
    api = FakeAPI(fail=100, body=long_error)
    bad = FakeAPI(fail=100, fail_code=400, body='{"error": "not supported"}')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / P.EVENTS
        try:
            client = logged_client(api.url, path, retries=2)
            stops_with = []
            for c, task in ((client, "a"), (logged_client(bad.url, path), "b")):
                try:
                    c.post(CHAT, {"model": "m"}, task, 0)
                    raise AssertionError("expected RuntimeError")
                except RuntimeError as e:
                    stops_with.append(str(e)[:8])
        finally:
            api.close()
            bad.close()
        events = read_events(path)
    assert stops_with == ["HTTP 503", "HTTP 400"] and len(bad.requests) == 1  # a 400 is not retried
    assert [(e["task"], e["status"], e["action"]) for e in events] == [
        ("a", 503, "retry"), ("a", 503, "retry"), ("a", 503, "gave_up"), ("b", 400, "rejected")]
    assert [e["pause_s"] for e in events] == [0.01, 0.02, 0.04, None]
    assert events[0]["error"] == long_error[:300] and "not supported" in events[3]["error"]
    assert P.event_counts(events) == {"events": 4, "by_action": {"gave_up": 1, "rejected": 1, "retry": 2},
                                      "by_status": {"400": 1, "503": 3}, "samples": 2}
    assert client.events.counts()["by_action"] == {"gave_up": 1, "retry": 2}  # this client's own events


def test_generation_end_counts_this_calls_events():
    with tempfile.TemporaryDirectory() as d:
        out = strict_out_dir(Path(d), BIELIK_SETTINGS)
        (out / "131072" / P.EVENTS).write_text(json.dumps(
            {"time": "2020-01-01T00:00:00.000+00:00", "length": 131072, "task": "x", "index": 0, "status": 503,
             "action": "retry"}) + "\n")  # an earlier call's event
        V.record_generation(out, lfm3_config, lambda r, v: BIELIK_PROMPT_END)
        log = P.EventLog(out / "131072" / P.EVENTS, 131072)
        log.write(task="niah_single_1", index=3, status=503, action="retry", pause_s=10.0)
        log.write(task="niah_single_1", index=3, status=None, action="recovered", pause_s=None)
        entry = V.record_generation_end(out)
        slayer = strict_out_dir(Path(d) / "s", {"serving": "research/common/slayer_lm.py, bfloat16",
                                                "max_tokens": "RULER per-task answer budget"})
        V.record_generation(slayer)
        slayer_entry = V.record_generation_end(slayer)
    assert entry["api_events"] == {"events": 2, "by_action": {"recovered": 1, "retry": 1},
                                   "by_status": {"503": 1, "none": 1}, "samples": 1}
    assert slayer_entry["api_events"] is None and slayer_entry["api_events_reason"] == V.NO_HTTP


def test_summary_carries_api_events_or_null_with_reason():
    events = [{"time": "2026-11-22T15:00:00.000+00:00", "length": 131072, "task": "niah_single_1", "index": 1,
               "status": 503, "action": "retry"},
              {"time": "2026-11-22T15:00:10.000+00:00", "length": 131072, "task": "niah_single_1", "index": 1,
               "status": None, "action": "recovered"}]

    def bielik(repo, revision):
        return BIELIK_PROMPT_END

    with tempfile.TemporaryDirectory() as d:
        out = strict_out_dir(Path(d), BIELIK_SETTINGS)
        p = summarize_fake(out, Path(d), render=bielik)["provenance"]
        assert p["api_events"] is None and p["api_events_reason"] == S.NO_EVENT_LOG
        p = summarize_fake(out, Path(d), render=bielik, no_log_reason="7 x HTTP 503 in the log")["provenance"]
        assert p["api_events"] is None and p["api_events_reason"] == "7 x HTTP 503 in the log"
    with tempfile.TemporaryDirectory() as d:
        out = strict_out_dir(Path(d), BIELIK_SETTINGS)
        V.record_generation(out, lfm3_config, bielik)
        (out / "131072" / P.EVENTS).write_text("".join(json.dumps(e) + "\n" for e in events))
        V.record_inputs(out)
        p = summarize_fake(out, Path(d))["provenance"]
        assert p["api_events"] == {"files": {f"131072/{P.EVENTS}": V.sha256(out / "131072" / P.EVENTS)}, "events": 2,
                                   "by_action": {"recovered": 1, "retry": 1}, "by_status": {"503": 1, "none": 1},
                                   "samples": 1}
        with open(out / "131072" / P.EVENTS, "a") as f:
            f.write("{}\n")
        stops(lambda: summarize_fake(out, Path(d)), "sha256 differs")


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    skipped = []
    for test in tests:
        try:
            test()
        except pytest.skip.Exception as e:
            skipped.append(f"{test.__name__} ({e})")
    print(f"{len(tests) - len(skipped)} passed" + "".join(f"\nskipped: {s}" for s in skipped))
