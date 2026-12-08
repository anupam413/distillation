"""Generate answers for a data split and score them with ROUGE-L (overall + per Dolly category).

    python -m src.evaluate --model meta-llama/Llama-3.2-1B --name S0_base_1b
    python -m src.evaluate --model $KD_OUTPUT_DIR/T1_teacher_lora_3b/final --name T1_teacher_lora_3b

Every model gets the same prompt template, greedy decoding, token budget, and post-processing
(src/generation.py). Model selection uses `val` only; `test` gives the numbers reported in the paper.

Outputs:
  results/<name>/eval_<split>.json          summary: ROUGE-L, per-category, lengths, timing
  results/<name>/predictions_<split>.jsonl  per-example predictions + scores (for bootstrap tests
                                            and error analysis)
"""
from __future__ import annotations

import argparse
import time

import torch

from src.common import (
    RESULTS_DIR,
    count_params,
    half_dtype,
    load_causal_lm,
    load_tokenizer,
    run_metadata,
    save_json,
    write_jsonl,
)
from src.data import load_split
from src.generation import generate_answers, score_records, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="hub id or path to a saved model directory")
    ap.add_argument("--name", required=True, help="run name; results go to results/<name>/")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="debug: evaluate only the first N examples")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(args.model, padding_side="left")  # left padding for batched generation
    model = load_causal_lm(args.model, half_dtype()).to(device).eval()

    rows = load_split(args.split)
    if args.limit:
        rows = rows[: args.limit]

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    preds, gen_tokens = generate_answers(model, tok, rows, args.batch_size, args.max_new_tokens)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    records = score_records(rows, preds, gen_tokens)
    summary = {
        "name": args.name,
        "model": args.model,
        "split": args.split,
        **summarize(records),
        "hit_max_new_tokens": sum(1 for r in records if r["gen_tokens"] >= args.max_new_tokens),
        "decoding": {"greedy": True, "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size},
        "n_params": count_params(model),
        "timing": {
            "seconds": round(elapsed, 1),
            "generated_tokens": sum(gen_tokens),
            "tokens_per_sec_batched": round(sum(gen_tokens) / elapsed, 1),
            "peak_gpu_mem_gb": (
                round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None
            ),
        },
        "meta": run_metadata(),
    }

    suffix = f"{args.split}_limit{args.limit}" if args.limit else args.split
    save_json(summary, RESULTS_DIR / args.name / f"eval_{suffix}.json")
    write_jsonl(records, RESULTS_DIR / args.name / f"predictions_{suffix}.jsonl")

    print(f"\n{args.name} [{args.split}]  ROUGE-L = {summary['rougeL']:.2f}  (n={summary['n']})")
    for cat, val in summary["rougeL_by_category"].items():
        print(f"  {cat:<24} {val:6.2f}  (n={summary['n_by_category'][cat]})")
    print(f"  avg words pred/ref: {summary['avg_pred_words']} / {summary['avg_ref_words']}")
    print(f"  time: {summary['timing']['seconds']}s")


if __name__ == "__main__":
    main()
