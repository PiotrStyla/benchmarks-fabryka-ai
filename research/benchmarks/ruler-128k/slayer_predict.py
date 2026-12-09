"""RULER at one length for Slayer, a base model: RULER's raw prompt, greedy, RULER's per-task answer budget.

Usage: python slayer_predict.py --weights DIR --length-dir out/slayer1b-1.09-k70000/4096 --tasks t1 t2 ... --ruler-dir DIR

The model is loaded through research/common/slayer_lm.py (`SlayerLM`, the lm-eval wrapper used by the IFEval
benchmark) and decoded with its greedy `generate`. The prompt is what RULER's call_api.py sends for a base model:
`input + answer_prefix`, no chat template, with the one BOS Slayer gets in lm-eval (`SlayerLM.tok_batch_encode`).
RULER's base template adds no stop words, so a sample ends at end of text or at the answer budget.

Position budget: RULER makes input + answer budget <= max_seq_length tokens (counted without BOS). With BOS the
prompt is input + 1 tokens and the last generated token is never fed back, so the forward needs at most
input + budget <= 4096 positions: every RULER sample at 4096 fits Slayer's block without truncation. The script
checks this per sample and stops instead of truncating.

Raw records: the same format as predict.py ("finish_reason" is "stop" at end of text, else "length"). One process per
length, as in predict.py (ruler.generation_lock).
"""

import argparse
import functools
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
COMMON_DIR = HERE.parents[1] / "common"
sys.path.insert(0, str(COMMON_DIR))

import slayer_lm  # noqa: E402  research/common: loads Slayer weights and tokenizer, greedy generate
from ruler import answer_budgets, generation_lock, latest_records, read_jsonl  # noqa: E402


def chunked_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
                      enable_gqa=False, chunk=256, mm_dtype=None):
    """`scaled_dot_product_attention` without the T x T matrix: scores in float32, one query block at a time.

    bf16 has no attention kernel below sm_80, so PyTorch falls back to its math backend, which materializes
    [B, H, T, T] and cannot hold 16k or 32k on an 8 GB card. Here the keys are upcast once, the scores of a block of
    `chunk` queries are computed in float32, masked (the queries sit at the end of the keys, so the causal mask is
    offset) and softmaxed, and the block is multiplied by the values in the model dtype. Numerically this is at least
    as precise as the bf16 math path it replaces; PROTOCOL.md, Amendment 11, records the equivalence measured at 4k
    and 8k. Dropout is not used by this benchmark.
    """
    if dropout_p:
        raise NotImplementedError("chunked_attention: this benchmark does not use dropout")
    B, H, Tq, D = query.shape
    Tk = key.shape[-2]
    scale = scale if scale is not None else D ** -0.5
    # `mm_dtype` runs the two matmuls in another dtype (float16: tensor cores on pre-Ampere NVIDIA GPUs);
    # the softmax stays in float32 either way.
    mm = mm_dtype or query.dtype
    key_mm = key.to(mm)
    out = torch.empty(B, H, Tq, D, dtype=query.dtype, device=query.device)
    offset = Tk - Tq
    for start in range(0, Tq, chunk):
        end = min(start + chunk, Tq)
        scores = (query[:, :, start:end].to(mm) @ key_mm.transpose(-1, -2)).float() * scale
        if attn_mask is not None:
            mask = attn_mask[start:end] if attn_mask.dim() == 2 else attn_mask
        elif is_causal:
            cols = torch.arange(Tk, device=query.device)
            rows = torch.arange(offset + start, offset + end, device=query.device)
            mask = cols[None, :] <= rows[:, None]
        else:
            mask = None
        if mask is not None:
            scores.masked_fill_(~mask, float("-inf"))
        out[:, :, start:end] = (torch.softmax(scores, dim=-1).to(mm) @ value.to(mm)).to(value.dtype)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="converted Slayer directory (model.safetensors, config.json, "
                    "tokenizer.json), e.g. .cache/slayer1b-1.09-k70000 from run.sh")
    ap.add_argument("--length-dir", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--ruler-dir", type=Path, required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--sdpa", choices=("auto", "chunked"), default="auto",
                    help="auto: torch's scaled_dot_product_attention; chunked: the blockwise path above (float32 "
                         "softmax), for GPUs without a bf16 attention kernel (sm < 80) at 16k tokens and beyond")
    ap.add_argument("--sdpa-matmul", choices=("model", "float32", "float16"), default="model",
                    help="chunked attention only: dtype of its two matmuls; float32 is the path measured for the "
                         "Slayer 1.12 row (PROTOCOL.md, Amendment 11), float16 uses tensor cores on pre-Ampere GPUs, "
                         "model keeps the weights' dtype; softmax stays float32 either way")
    args = ap.parse_args()
    if args.sdpa == "chunked":
        mm = {"float16": torch.float16, "float32": torch.float32}.get(args.sdpa_matmul)
        torch.nn.functional.scaled_dot_product_attention = functools.partial(chunked_attention, mm_dtype=mm)
        print(f"slayer_predict.py: chunked attention (float32 softmax, {mm or 'model'} matmuls)")
    with generation_lock(args.length_dir, "slayer_predict.py"):
        generate_length(args)


def generate_length(args):
    budgets = answer_budgets(args.ruler_dir)
    lm = slayer_lm.SlayerLM(pretrained=args.weights, dtype=args.dtype, device="cuda")
    tokenizer, model = lm.tokenizer, lm.model
    block, bos = model.slayer.blok, model.slayer.bos
    raw_dir = args.length_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for task in args.tasks:
        if (args.length_dir / "data" / task / "skip.json").exists():  # RULER could not generate it (run.sh)
            print(f"slayer_predict.py: {task}: skipped, no RULER data")
            continue
        samples = read_jsonl(args.length_dir / "data" / task / "validation.jsonl")
        if not samples:
            sys.exit(f"slayer_predict.py: no data for {task}")
        raw_file = raw_dir / f"{task}.jsonl"
        done = {i for i, r in latest_records(raw_file).items() if "output" in r}
        todo = [s for s in samples if s["index"] not in done]
        print(f"slayer_predict.py: {task}: {len(samples) - len(todo)} done, {len(todo)} to generate")
        with open(raw_file, "a", encoding="utf-8", buffering=1) as f:
            for sample in todo:
                ids = [lm.prefix_token_id] + tokenizer.encode(sample["input"] + sample["answer_prefix"],
                                                              add_special_tokens=False)
                if len(ids) - 1 + budgets[task] > block:
                    sys.exit(f"slayer_predict.py: {task} #{sample['index']}: {len(ids) - 1} input tokens + "
                             f"budget {budgets[task]} > block {block}; RULER data and Slayer tokenizer disagree")
                prompt = torch.tensor([ids], device="cuda")
                out = model.generate(prompt, max_length=len(ids) + budgets[task])[0, len(ids):].tolist()
                stopped = bos in out
                if stopped:
                    out = out[:out.index(bos)]
                record = {"index": sample["index"], "output": tokenizer.decode(out, skip_special_tokens=True),
                          "finish_reason": "stop" if stopped else "length", "prompt_tokens": len(ids),
                          "output_tokens": len(out)}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
