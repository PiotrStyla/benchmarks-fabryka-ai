"""Slayer loader integration: detect Slayer config, load a tiny fake Slayer checkpoint, and score through runner."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from safetensors.torch import save_file  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from tokenizers.models import WordLevel  # noqa: E402
from tokenizers.pre_tokenizers import Whitespace  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from codesota import catalog  # noqa: E402
from codesota.results import validate_run  # noqa: E402
from codesota.runner import execute, models  # noqa: E402


def tiny_slayer_dir(path: Path) -> Path:
    """A tiny random Slayer-format model directory (no model_type in config)."""
    words = [
        "Question",
        "Answer",
        "Which",
        "gas",
        "do",
        "plants",
        "take",
        "in",
        "oxygen",
        "carbon",
        "dioxide",
        "neon",
        "helium",
        "What",
        "melts",
        "ice",
        "heat",
        "a",
        "cold",
        "wind",
        "darkness",
        "is",
        "planet",
        "the",
        "Sun",
        "Mars",
        "Moon",
        "comet",
        ":",
        "?",
    ]
    vocab = {t: i for i, t in enumerate(["<|endoftext|>", "<unk>", *words])}
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        unk_token="<unk>",
        pad_token="<|endoftext|>",
    )
    fast.save_pretrained(path)

    cfg = {
        "n_embd": 16,
        "n_head": 2,
        "n_layer": 2,
        "block": 64,
        "vocab": len(vocab),
        "norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "value_residual": True,
    }
    (path / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    torch.manual_seed(0)
    d = int(cfg["n_embd"])
    hd = d // int(cfg["n_head"])
    n = int(cfg["n_layer"])
    v = int(cfg["vocab"])
    w: dict[str, Any] = {"tok.weight": torch.randn(v, d) * 0.02, "lnf.weight": torch.ones(d)}
    for i in range(n):
        p = f"blocks.{i}."
        w[p + "qkv.weight"] = torch.randn(3 * d, d) * 0.02
        w[p + "q_norm.weight"] = torch.ones(hd)
        w[p + "k_norm.weight"] = torch.ones(hd)
        w[p + "proj.weight"] = torch.randn(d, d) * 0.02
        w[p + "ln1.weight"] = torch.ones(d)
        w[p + "ln2.weight"] = torch.ones(d)
        w[p + "mlp.gate.weight"] = torch.randn(4 * d, d) * 0.02
        w[p + "mlp.up.weight"] = torch.randn(4 * d, d) * 0.02
        w[p + "mlp.down.weight"] = torch.randn(d, 4 * d) * 0.02
        if i > 0:
            w[p + "vr_lambda"] = torch.zeros(1)
    save_file(w, str(path / "model.safetensors"))
    return path


ARC_DOCS = [
    {
        "id": "syn-arc-1",
        "question": "Which gas do plants take in ?",
        "choices": {"text": ["oxygen", "carbon dioxide", "neon", "helium"], "label": ["A", "B", "C", "D"]},
        "answerKey": "B",
    },
    {
        "id": "syn-arc-2",
        "question": "What melts ice ?",
        "choices": {"text": ["heat", "a cold wind", "darkness"], "label": ["1", "2", "3"]},
        "answerKey": "1",
    },
]


def local(path: Path) -> dict[str, Any]:
    return {
        "dataset_path": "json",
        "dataset_name": None,
        "dataset_kwargs": {"data_files": {"test": str(path)}},
        "test_split": "test",
        "validation_split": None,
        "training_split": None,
        "fewshot_split": None,
    }


def test_detects_slayer_config_without_model_type(tmp_path: Path) -> None:
    model_dir = tiny_slayer_dir(tmp_path / "slayer")
    from codesota.runner.slayer import is_slayer_dir

    assert is_slayer_dir(model_dir)
    (model_dir / "config.json").write_text(json.dumps({"model_type": "gpt2"}), encoding="utf-8")
    assert not is_slayer_dir(model_dir)


def test_modelspec_auto_detects_slayer(tmp_path: Path) -> None:
    model_dir = tiny_slayer_dir(tmp_path / "slayer")
    spec = models.ModelSpec.from_args(str(model_dir), None, device="cpu")
    assert models.is_slayer(spec)
    spec_hf = models.ModelSpec.from_args(str(model_dir), None, device="cpu", loader="hf")
    assert not models.is_slayer(spec_hf)


def test_auto_detects_hub_model_from_config_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Hub model under `auto` is classified from its config.json alone, without a full snapshot download."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    slayer_dir = tiny_slayer_dir(tmp_path / "slayer")
    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    repos = {"org/slayer": slayer_dir, "org/llama": hf_dir}
    fetched: list[str] = []

    def hf_hub_download(repo: str, filename: str, revision: str | None = None) -> str:
        fetched.append(filename)
        return str(repos[repo] / filename)

    def snapshot_download(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("auto detection must not download the whole repository")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    revision = "0" * 40
    assert models.is_slayer(models.ModelSpec.from_args("org/slayer", revision, device="cpu"))
    assert not models.is_slayer(models.ModelSpec.from_args("org/llama", revision, device="cpu"))
    assert fetched == ["config.json", "config.json"]


def test_runner_loads_tiny_slayer_and_scores(tmp_path: Path) -> None:
    pytest.importorskip("lm_eval", reason="needs the eval extra: uv sync --extra eval")

    model_dir = tiny_slayer_dir(tmp_path / "slayer")
    spec = models.ModelSpec.from_args(str(model_dir), None, device="cpu", bos="one", loader="auto")
    spec, lm, record = models.prepare(spec)
    assert record["loader"] == "slayer"
    assert record["bos"]["leading_bos_in_probe_request"] == 1

    arc = catalog.CATALOG["arc-easy"]
    assert arc.dataset is not None
    benchmark = dataclasses.replace(arc, dataset=dataclasses.replace(arc.dataset, n_population=len(ARC_DOCS)))
    docs_path = tmp_path / "arc.jsonl"
    docs_path.write_text("".join(json.dumps(d) + "\n" for d in ARC_DOCS), encoding="utf-8")

    outcome = execute.run_benchmark(benchmark, lm, spec, record, tmp_path / "runs", local(docs_path))
    assert outcome.state == "ok", outcome.reason
    assert outcome.run_dir is not None
    report = validate_run(outcome.run_dir)
    assert report.ok, report.issues
    manifest = json.loads((outcome.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"]["loader"] == "slayer"
    assert manifest["execution"]["environment"]["loader"] == "slayer"
    assert manifest["protocol"]["bos"] == "one"
    assert all(o["state"] == "ok" and o["n_scored"] == 2 for o in manifest["observations"])


def test_runner_logits_match_research_slayer(tmp_path: Path) -> None:
    """Runner and research Slayer forward must stay numerically identical on the same checkpoint."""
    pytest.importorskip("lm_eval", reason="needs the eval extra: uv sync --extra eval")

    model_dir = tiny_slayer_dir(tmp_path / "slayer")
    spec = models.ModelSpec.from_args(str(model_dir), None, device="cpu", dtype="float32", bos="one", loader="auto")
    _, lm, _ = models.prepare(spec)

    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research" / "common"))
    import slayer_model  # type: ignore[import-not-found]

    research = slayer_model.Slayer(str(model_dir), device="cpu", dtype=torch.float32)
    ids = torch.tensor([[0, 3, 5, 7, 1, 2]], dtype=torch.long)
    runner_logits = lm.model(input_ids=ids).logits.detach().float()
    research_logits = research.logits(ids).detach().float()
    diff = (runner_logits - research_logits).abs().max().item()
    assert diff <= 1e-5, diff


def test_encode_pair_handles_whitespace_like_hflm(tmp_path: Path) -> None:
    pytest.importorskip("lm_eval", reason="needs the eval extra: uv sync --extra eval")

    model_dir = tiny_slayer_dir(tmp_path / "slayer")
    spec = models.ModelSpec.from_args(str(model_dir), None, device="cpu", bos="one", loader="auto")
    _, lm, _ = models.prepare(spec)

    context, continuation = lm._encode_pair("  Question: What melts ice ?  ", " heat")
    plain_context, plain_continuation = super(type(lm), lm)._encode_pair("  Question: What melts ice ?  ", " heat")
    assert context == [lm.leading_bos, *plain_context]
    assert continuation == plain_continuation


def test_runner_generate_until_greedy(tmp_path: Path) -> None:
    pytest.importorskip("lm_eval", reason="needs the eval extra: uv sync --extra eval")
    from lm_eval.api.instance import Instance

    model_dir = tiny_slayer_dir(tmp_path / "slayer")
    spec = models.ModelSpec.from_args(str(model_dir), None, device="cpu", bos="one", loader="auto")
    _, lm, _ = models.prepare(spec)

    req = Instance(
        "generate_until",
        {"q": "test"},
        ("Question: What melts ice ?\nAnswer:", {"until": ["\n"], "max_gen_toks": 4}),
        0,
    )
    out = lm.generate_until([req], disable_tqdm=True)
    assert isinstance(out, list)
    assert len(out) == 1
    assert isinstance(out[0], str)
