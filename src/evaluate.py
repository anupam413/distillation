"""Generate answers for a data split and score them with ROUGE-L (overall + per Dolly category).

    python -m src.evaluate --model meta-llama/Llama-3.2-1B --name S0_base_1b
    python -m src.evaluate --model $KD_OUTPUT_DIR/T1_teacher_lora_3b/final --name T1_teacher_lora_3b

Every model gets the same prompt template, greedy decoding, token budget, and post-processing.
Default split is `val`. Use `--split test` only for the final numbers in week 3 (touch test once).

Outputs:
  results/<name>/eval_<split>.json          summary: ROUGE-L, per-category, lengths, timing
  results/<name>/predictions_<split>.jsonl  per-example predictions + scores (for bootstrap tests
                                            and error analysis later)
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from statistics import mean

import torch
from rouge_score import rouge_scorer
from transformers import GenerationConfig

from src.common import (
    RESULTS_DIR,
    build_prompt,
    clean_generation,
    count_params,
    half_dtype,
    load_causal_lm,
    load_tokenizer,
    run_metadata,
    save_json,
    write_jsonl,
)
from src.data import load_split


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
    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        num_beams=1,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.bos_token_id,
    )

    rows = load_split(args.split)
    if args.limit:
        rows = rows[: args.limit]
    prompts = [build_prompt(r) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))  # similar lengths per batch
    preds: list[str] = [""] * len(rows)
    gen_tokens = [0] * len(rows)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for start in range(0, len(order), args.batch_size):
        idx = order[start : start + args.batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            out = model.generate(**enc, generation_config=gen_cfg)
        new_tokens = out[:, enc["input_ids"].shape[1] :].tolist()
        for i, ids in zip(idx, new_tokens):
            if tok.eos_token_id in ids:
                ids = ids[: ids.index(tok.eos_token_id)]
            while ids and ids[-1] == tok.pad_token_id:
                ids.pop()
            gen_tokens[i] = len(ids)
            preds[i] = clean_generation(tok.decode(ids, skip_special_tokens=True))
        print(f"[gen] {min(start + args.batch_size, len(order))}/{len(order)}", flush=True)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    records = []
    for r, p, n in zip(rows, preds, gen_tokens):
        score = scorer.score(r["response"], p)["rougeL"].fmeasure * 100 if p else 0.0
        records.append(
            {
                "id": r["id"],
                "category": r["category"],
                "rougeL": round(score, 4),
                "pred_words": len(p.split()),
                "ref_words": len(r["response"].split()),
                "gen_tokens": n,
                "prediction": p,
                "reference": r["response"],
            }
        )

    by_cat: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        by_cat[rec["category"]].append(rec["rougeL"])

    summary = {
        "name": args.name,
        "model": args.model,
        "split": args.split,
        "n": len(records),
        "rougeL": round(mean(r["rougeL"] for r in records), 3),
        "rougeL_by_category": {c: round(mean(v), 3) for c, v in sorted(by_cat.items())},
        "n_by_category": {c: len(v) for c, v in sorted(by_cat.items())},
        "avg_pred_words": round(mean(r["pred_words"] for r in records), 1),
        "avg_ref_words": round(mean(r["ref_words"] for r in records), 1),
        "empty_predictions": sum(1 for r in records if not r["prediction"]),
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
