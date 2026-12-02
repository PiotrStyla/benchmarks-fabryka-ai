"""Slayer 1B loader for the CodeSOTA runner.

Slayer checkpoints have no ``model_type`` in ``config.json``, so the standard
Hugging Face / lm-eval ``HFLM`` loader rejects them. This module provides a
small lm-eval wrapper around the Slayer forward pass, adapted from
``research/common/slayer_lm.py`` and ``research/common/slayer_model.py``.

The code lives in the public ``benchmarks`` package on purpose: the runner must
be able to measure Slayer without importing from ``research/``. The research
copies remain for the frozen lm-eval research pipeline; keep the two Slayer
forward implementations in sync and verify with
``benchmarks/tests/test_slayer_runner.py::test_runner_logits_match_research_slayer``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

SLAYER_CONFIG_MARKERS = ("n_embd", "n_layer", "n_head", "block")


def is_slayer_dir(path: Path) -> bool:
    """A local model directory is Slayer when its config has no ``model_type`` and looks like a Slayer config."""
    cfg = path / "config.json"
    if not cfg.is_file():
        return False
    try:
        raw = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(raw, dict) and "model_type" not in raw and all(k in raw for k in SLAYER_CONFIG_MARKERS)


def slayer_config(path: Path) -> dict[str, Any]:
    cfg = path / "config.json"
    raw = json.loads(cfg.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{cfg}: expected a JSON object")
    return raw


def load_slayer(pretrained: str | Path, *, device: str, dtype: str, bos: str, max_length: int | None = None) -> Any:
    """Load a Slayer model as an lm-eval LM."""
    import torch
    import transformers
    from lm_eval.models.huggingface import HFLM
    from lm_eval.models.utils import get_dtype
    from tokenizers import Tokenizer  # noqa: F401

    path = Path(pretrained)
    cfg = slayer_config(path)
    _check_supported_config(cfg)

    if dtype in (None, "auto", "float32"):
        dt = torch.float32
    elif dtype == "bfloat16":
        dt = torch.bfloat16
    elif dtype == "float16":
        dt = torch.float16
    elif isinstance(dtype, torch.dtype):
        dt = dtype
    else:
        dt = get_dtype(dtype)

    slayer = _Slayer(path, cfg, device=device, dtype=dt)
    module = _SlayerModule(slayer)

    tokenizer_file = path / "tokenizer.json"
    if not tokenizer_file.is_file():
        raise FileNotFoundError(f"{path}: missing tokenizer.json")
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file))
    _set_slayer_tokens(tokenizer)

    class SlayerLM(HFLM):  # type: ignore[misc]
        """HFLM subclass that scores with Slayer forward and enforces BOS policy."""

        def __init__(self) -> None:
            self._slayer_bos = bos
            super().__init__(
                pretrained=str(path),
                tokenizer=tokenizer,
                backend="causal",
                device=device,
                dtype=dt,
                batch_size=1,
                max_length=max_length if max_length is not None else int(cfg.get("block", 4096)),
                trust_remote_code=False,
            )
            self._device = torch.device(device)
            self.backend = "causal"
            self.vocab_size = tokenizer.vocab_size
            self._max_length = max_length if max_length is not None else int(cfg.get("block", 4096))
            self.add_bos_token = False

        def _get_config(
            self,
            pretrained: str,
            revision: str = "main",
            trust_remote_code: bool = False,
            gguf_file: str | None = None,
            subfolder: str = "",
        ) -> None:
            """The Slayer config, built from its config.json (no Hugging Face lookup)."""
            config = transformers.PretrainedConfig()
            config.model_type = "slayer"
            config.vocab_size = int(cfg.get("vocab", module.config.vocab_size))
            config.n_positions = int(cfg.get("block", 4096))
            config.max_position_embeddings = config.n_positions
            self._config = config

        def _create_model(self, pretrained: str, **kwargs: Any) -> None:
            """Use the already-loaded Slayer module instead of downloading a Hugging Face model."""
            self._model = module

        @property
        def leading_bos(self) -> int | None:
            return getattr(self.tokenizer, "bos_token_id", None) if self._slayer_bos == "one" else None

        def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
            context_enc, continuation_enc = self._encode_pair_plain(context, continuation)
            if self._slayer_bos == "one":
                bos_tok = self.leading_bos
                if bos_tok is not None and list(context_enc[:1]) != [bos_tok]:
                    context_enc = [bos_tok, *context_enc]
            return context_enc, continuation_enc

        def _encode_pair_plain(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
            n_spaces = len(context) - len(context.lstrip())
            if n_spaces > 0:
                continuation = context[-n_spaces:] + continuation
                context = context[:-n_spaces]
            whole_enc = self.tok_encode(context + continuation, add_special_tokens=False)
            context_enc = self.tok_encode(context, add_special_tokens=False)
            context_enc_len = len(context_enc)
            continuation_enc = whole_enc[context_enc_len:]
            return context_enc, continuation_enc

        def tok_batch_encode(
            self,
            strings: list[str],
            padding_side: str = "left",
            left_truncate_len: int | None = None,
            truncation: bool = False,
        ) -> tuple[Any, Any]:
            if self._slayer_bos != "one":
                return super().tok_batch_encode(  # type: ignore[no-any-return]
                    strings, padding_side=padding_side, left_truncate_len=left_truncate_len, truncation=truncation
                )
            bos_tok = self.leading_bos
            if bos_tok is None:
                return super().tok_batch_encode(  # type: ignore[no-any-return]
                    strings, padding_side=padding_side, left_truncate_len=left_truncate_len, truncation=truncation
                )
            if padding_side != "left":
                raise ValueError(f"one-BOS encoding supports left padding only, got {padding_side!r}")
            ids, mask = super().tok_batch_encode(
                strings,
                padding_side=padding_side,
                left_truncate_len=left_truncate_len - 1 if left_truncate_len else None,
                truncation=truncation,
            )
            first = mask.long().argmax(dim=1)
            if bool((ids.gather(1, first.view(-1, 1)) == bos_tok).all()):
                return ids, mask
            return (
                torch.cat([ids.new_full((ids.shape[0], 1), bos_tok), ids], dim=1),
                torch.cat([mask.new_ones((mask.shape[0], 1)), mask], dim=1),
            )

    lm = SlayerLM()
    lm._model.eval()
    return lm


SUPPORTED_DEFAULTS: dict[str, Callable[[Any, dict[str, Any]], bool]] = {
    "arch": lambda v, c: v == "gpt",
    "logit_cap": lambda v, c: not v,
    "loop": lambda v, c: v == 1,
    "rope_style": lambda v, c: v == "interleaved",
    "rope_dims": lambda v, c: not v,
    "kv_heads": lambda v, c: v in (0, c.get("n_head")),
    "emb_dim": lambda v, c: not v,
    "mixer_layout": lambda v, c: not v or set(v) == {"A"},
    "imha_t": lambda v, c: not v,
    "xsa": lambda v, c: not v,
    "pos": lambda v, c: v == "rope",
    "norm": lambda v, c: v == "rmsnorm",
    "ffn": lambda v, c: v == "swiglu",
    "attn_bias": lambda v, c: not v,
    "qk_norm": lambda v, c: bool(v),
}


def _check_supported_config(cfg: dict[str, Any]) -> None:
    unsupported = sorted(k for k, ok in SUPPORTED_DEFAULTS.items() if k in cfg and not ok(cfg[k], cfg))
    if unsupported:
        raise ValueError(
            f"Slayer config sets {', '.join(unsupported)}, which the runner's Slayer loader does not implement; "
            "the logits would be wrong"
        )


def _set_slayer_tokens(tokenizer: Any) -> Any:
    eot = 0
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        found = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        if isinstance(found, int) and found >= 0:
            eot = found
    if getattr(tokenizer, "eos_token_id", None) is None:
        try:
            tokenizer.eos_token = "<|endoftext|>"
        except Exception:
            tokenizer.eos_token_id = eot
    if getattr(tokenizer, "eos_token_id", None) is None:
        tokenizer.eos_token_id = eot
    if getattr(tokenizer, "bos_token_id", None) is None:
        tokenizer.bos_token_id = tokenizer.eos_token_id
    if getattr(tokenizer, "pad_token_id", None) is None:
        try:
            tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"
        except Exception:
            tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def _rmsnorm(x: Any, w: Any, eps: float) -> Any:
    xf = x.float()
    return (xf * torch_rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def torch_rsqrt(x: Any) -> Any:
    import torch

    return torch.rsqrt(x)


class _SlayerModule:
    """Thin nn.Module wrapper exposing Slayer as a causal LM for HFLM."""

    def __new__(cls, slayer: Any) -> Any:
        import torch
        import transformers

        class Module(torch.nn.Module):  # type: ignore[misc,unused-ignore]  # torch is untyped without the eval extra
            def __init__(self, slayer_model: Any) -> None:
                super().__init__()
                self.slayer = slayer_model
                self.device = torch.device(slayer_model.device)
                self.dtype = slayer_model.dtype
                self.config = transformers.PretrainedConfig()
                self.config.model_type = "slayer"
                self.config.vocab_size = slayer_model.cfg.get("vocab", slayer_model.w["tok.weight"].shape[0])
                self.config.n_positions = slayer_model.blok
                self.config.max_position_embeddings = slayer_model.blok
                self.config.n_embd = slayer_model.d
                self.config.n_layer = slayer_model.n_layer
                self.config.n_head = slayer_model.n_head

            def tie_weights(self) -> None:
                return

            def num_parameters(self, exclude_embeddings: bool = False) -> int:
                return sum(t.numel() for t in self.slayer.w.values())

            def forward(self, input_ids: Any, **kwargs: Any) -> Any:
                logits = self.slayer.logits(input_ids)
                return transformers.modeling_outputs.CausalLMOutput(logits=logits)

            def generate(
                self,
                input_ids: Any,
                attention_mask: Any = None,
                max_length: int | None = None,
                stopping_criteria: Any = None,
                **kwargs: Any,
            ) -> Any:
                with torch.no_grad():
                    if kwargs.get("do_sample"):
                        raise NotImplementedError(
                            "Slayer loader: generate_until supports greedy only (do_sample=False)."
                        )
                    device = self.slayer.device
                    output = input_ids.to(device)
                    limit = 0 if max_length is None else int(max_length) - output.shape[1]
                    finished = output.new_zeros(output.shape[0], dtype=torch.bool)
                    rows = []
                    for b in range(output.shape[0]):
                        mask = None if attention_mask is None else attention_mask[b].to(device, dtype=torch.bool)
                        real_tokens = output[b] if mask is None else output[b][mask]
                        rows.append(
                            real_tokens.view(1, -1) if real_tokens.numel() else output.new_full((1, 1), self.slayer.bos)
                        )
                    step = getattr(self.slayer, "krok", None)
                    caches: list[list[Any]] = [[] for _ in rows]
                    pending = list(rows)
                    last: list[Any] = [None] * len(rows)
                    for _ in range(limit):
                        for b in range(len(rows)):
                            if last[b] is not None and bool(finished[b]):
                                continue
                            last[b] = step(pending[b], caches[b])[0] if step else self.slayer.logits(rows[b])[0, -1]
                        last_logits = torch.stack(last)
                        next_tokens = last_logits.argmax(dim=-1).masked_fill(finished, self.slayer.bos)
                        finished = finished | (next_tokens == self.slayer.bos)
                        pending = [n.view(1, 1) for n in next_tokens]
                        if not step:
                            rows = [torch.cat([seq, n], dim=1) for seq, n in zip(rows, pending, strict=False)]
                        output = torch.cat([output, next_tokens[:, None]], dim=1)
                        if bool(finished.all()):
                            break
                        if stopping_criteria is not None:
                            stop = stopping_criteria(output, last_logits)
                            if bool(stop.all() if hasattr(stop, "all") else all(stop)):
                                break
                    return output.to(input_ids.device)

        return Module(slayer)


class _Slayer:
    """Minimal Slayer forward for runner loglikelihood evaluation."""

    BOS = 0

    def __new__(cls, katalog: Path, cfg: dict[str, Any], *, device: str, dtype: Any) -> Any:
        import torch
        import torch.nn.functional as F
        from safetensors.torch import load_file
        from tokenizers import Tokenizer

        class Model(torch.nn.Module):  # type: ignore[misc,unused-ignore]  # torch is untyped without the eval extra
            def __init__(self) -> None:
                super().__init__()
                self.cfg = cfg
                self.tok = Tokenizer.from_file(str(katalog / "tokenizer.json"))
                self.w = {
                    k: v.to(device=device, dtype=dtype)
                    for k, v in load_file(str(katalog / "model.safetensors")).items()
                }
                self.device, self.dtype = device, dtype
                self.rope, self.vr = "gptj", "add"
                c = self.cfg
                self.n_layer, self.n_head, self.d = c["n_layer"], c["n_head"], c["n_embd"]
                self.hd = self.d // self.n_head
                self.eps = c["norm_eps"]
                self.blok = c["block"]
                self.bos = cls.BOS
                inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, self.hd, 2, dtype=torch.float64) / self.hd))
                t = torch.arange(self.blok, dtype=torch.float64)
                fr = torch.outer(t, inv)
                self.cos = fr.cos().to(device=device, dtype=torch.float32)
                self.sin = fr.sin().to(device=device, dtype=torch.float32)

            def _rope(self, x: Any, start: int = 0) -> Any:
                T = x.shape[-2]
                cos, sin = self.cos[start : start + T], self.sin[start : start + T]
                xf = x.float()
                x1, x2 = xf[..., 0::2], xf[..., 1::2]
                out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
                return out.to(x.dtype)

            def logits(self, ids: Any) -> Any:
                with torch.no_grad():
                    return self.glowa(self.ukryte(ids))

            def glowa(self, h: Any) -> Any:
                with torch.no_grad():
                    return (h @ self.w["tok.weight"].T).float()

            def krok(self, ids: Any, cache: list[Any]) -> Any:
                with torch.no_grad():
                    return self.glowa(self.ukryte(ids, cache)[:, -1])

            def ukryte(self, ids: Any, cache: list[Any] | None = None) -> Any:
                with torch.no_grad():

                    def rmsnorm(x: Any, w: Any, eps: float) -> Any:
                        xf = x.float()
                        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w

                    w = self.w
                    x = w["tok.weight"][ids]
                    B, T, _ = x.shape
                    P = cache[0][0].shape[2] if cache else 0
                    if self.blok < P + T:
                        raise ValueError(f"Slayer: {P + T} positions, block = {self.blok}")
                    v0 = None
                    for i in range(self.n_layer):
                        p = f"blocks.{i}."
                        h = rmsnorm(x, w[p + "ln1.weight"], self.eps)
                        q, k, v = (h @ w[p + "qkv.weight"].T).split(self.d, -1)
                        q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
                        k = k.view(B, T, self.n_head, self.hd).transpose(1, 2)
                        v = v.view(B, T, self.n_head, self.hd).transpose(1, 2)
                        if self.cfg.get("value_residual"):
                            if v0 is None:
                                v0 = v
                            else:
                                lam = w[p + "vr_lambda"]
                                v = v + lam * v0
                        q = rmsnorm(q, w[p + "q_norm.weight"], self.eps)
                        k = rmsnorm(k, w[p + "k_norm.weight"], self.eps)
                        q, k = self._rope(q, P), self._rope(k, P)
                        if cache is not None:
                            if P:
                                k = torch.cat([cache[i][0], k], 2)
                                v = torch.cat([cache[i][1], v], 2)
                            if i < len(cache):
                                cache[i] = (k, v)
                            else:
                                cache.append((k, v))
                        if P == 0:
                            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                        else:
                            mask = None if T == 1 else torch.ones(T, P + T, dtype=torch.bool, device=x.device).tril(P)
                            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                        x = x + a.transpose(1, 2).reshape(B, T, self.d) @ w[p + "proj.weight"].T
                        h = rmsnorm(x, w[p + "ln2.weight"], self.eps)
                        m = F.silu(h @ w[p + "mlp.gate.weight"].T) * (h @ w[p + "mlp.up.weight"].T)
                        x = x + m @ w[p + "mlp.down.weight"].T
                    return rmsnorm(x, w["lnf.weight"], self.eps)

        return Model()
