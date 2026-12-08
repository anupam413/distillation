"""Sequence-level KD data (Kim & Rush, 2016): the teacher's greedy answer to every training prompt.

    python -m src.make_seqkd_data --teacher $KD_OUTPUT_DIR/T1v2_teacher_lora_3b/final            # GPU, ~1 h
    python -m src.make_seqkd_data --teacher $KD_OUTPUT_DIR/T1v2_teacher_lora_3b/final --repair   # CPU, ~1 min

Writes data/train_seqkd.jsonl: the same rows in the same order as data/train.jsonl, so train_fraction
selects exactly the same prompts as for the SFT and KD students. In each row:
    response          the training target (the teacher's answer, or the reference, see below)
    gold_response     the original reference answer
    teacher_response  the teacher's answer as generated
    seqkd_source      teacher | reference_empty | reference_unfinished
The teacher's answer is replaced by the reference when it is empty or *unfinished*, i.e. it ran to
the max_new_tokens limit without ending. In practice those are almost all repetition loops, and the
rest stop mid-sentence; either would teach the student to do the same. Same prompts and same step
counts as SFT/KD, so the comparison stays matched. Counts go to data/seqkd_stats.json.

--repair re-applies that rule to an existing data/train_seqkd.jsonl without generating anything
(the first version of this script only replaced empty answers). Running it again changes nothing.
Decoding is identical to evaluation: greedy, 256 new tokens, cut at the first '###'.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from statistics import mean

import torch

from src.common import (
    DATA_DIR, half_dtype, load_causal_lm, load_tokenizer, read_jsonl, run_metadata, save_json, write_jsonl,
)
from src.data import load_split
from src.generation import generate_answers, rouge_l

# Re-tokenizing a decoded, whitespace-stripped answer can give a few tokens fewer than were generated,
# so "unfinished" means within this many tokens of the limit.
UNFINISHED_SLACK = 8
_SEQKD_KEYS = ("response", "gold_response", "teacher_response", "seqkd_source")


def build_rows(rows: list[dict], answers: list[str], tok, max_new_tokens: int) -> tuple[list[dict], Counter]:
    """rows carry the reference in `response`; answers are the teacher's, in the same order."""
    limit = max_new_tokens - UNFINISHED_SLACK
    out, counts = [], Counter()
    for r, ans in zip(rows, answers):
        if not ans.strip():
            src = "reference_empty"
        elif len(tok(ans, add_special_tokens=False)["input_ids"]) >= limit:
            src = "reference_unfinished"
        else:
            src = "teacher"
        counts[src] += 1
        out.append({
            **r,
            "response": ans if src == "teacher" else r["response"],
            "gold_response": r["response"],
            "teacher_response": ans,
            "seqkd_source": src,
        })
    return out, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="saved teacher folder (LoRA adapter or full model)")
    ap.add_argument("--out_split", default="train_seqkd")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="debug: only the first N training prompts")
    ap.add_argument("--repair", action="store_true",
                    help="re-apply the replacement rule to the existing file instead of generating")
    args = ap.parse_args()

    out_path = DATA_DIR / f"{args.out_split}.jsonl"
    stats_path = DATA_DIR / "seqkd_stats.json"
    tok = load_tokenizer(args.teacher, padding_side="left")
    train = load_split("train")

    if args.repair:
        old = read_jsonl(out_path)
        if [r["id"] for r in old] != [r["id"] for r in train[: len(old)]]:
            raise SystemExit(f"{out_path} is not in data/train.jsonl order; regenerate it instead of repairing")
        answers = [r.get("teacher_response", r["response"]) for r in old]
        rows = []
        for r in old:  # back to the train.jsonl row (same key order), reference in `response`
            base = {k: v for k, v in r.items() if k not in _SEQKD_KEYS[2:]}
            base["response"] = base.pop("gold_response")
            rows.append(base)
        prev = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
        gen_info = {k: prev[k] for k in ("teacher", "seconds", "hit_max_new_tokens") if k in prev}
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = load_causal_lm(args.teacher, half_dtype()).to(device).eval()
        rows = train[: args.limit] if args.limit else train
        t0 = time.perf_counter()
        answers, gen_tokens = generate_answers(model, tok, rows, args.batch_size, args.max_new_tokens)
        gen_info = {
            "teacher": args.teacher,
            "seconds": round(time.perf_counter() - t0, 1),
            "hit_max_new_tokens": sum(1 for n in gen_tokens if n >= args.max_new_tokens),
        }

    out_rows, counts = build_rows(rows, answers, tok, args.max_new_tokens)
    write_jsonl(out_rows, out_path)

    stats = {
        **gen_info,
        "n": len(out_rows),
        "targets_from_teacher": counts["teacher"],
        "replaced_by_reference_unfinished": counts["reference_unfinished"],
        "replaced_by_reference_empty": counts["reference_empty"],
        "pct_replaced": round(100 * (len(out_rows) - counts["teacher"]) / len(out_rows), 2),
        "unfinished_rule": f">= {args.max_new_tokens - UNFINISHED_SLACK} tokens (limit {args.max_new_tokens})",
        "avg_words_teacher": round(mean(len(a.split()) for a in answers), 1),
        "avg_words_targets": round(mean(len(r["response"].split()) for r in out_rows), 1),
        "avg_words_reference": round(mean(len(r["gold_response"].split()) for r in out_rows), 1),
        # The teacher was trained on these prompts, so this shows how closely it reproduces them.
        "rougeL_teacher_vs_reference_on_train": round(
            mean(rouge_l(r["gold_response"], r["teacher_response"]) for r in out_rows), 3
        ),
        "repaired_from_existing": args.repair,
        "meta": run_metadata(),
    }
    save_json(stats, stats_path)
    print({k: v for k, v in stats.items() if k != "meta"})
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
