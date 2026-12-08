"""Greedy generation + ROUGE-L scoring, shared by evaluate.py, the per-epoch validation check in
train.py, and the sequence-level-KD data builder, so all three produce answers the same way.
"""
from __future__ import annotations

import contextlib
from collections import defaultdict
from statistics import mean

import torch
from rouge_score import rouge_scorer
from transformers import GenerationConfig

from src.common import build_prompt, clean_generation


def greedy_config(tok, max_new_tokens: int) -> GenerationConfig:
    # Pass it to generate() together with use_model_defaults=False (see generate_answers).
    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.bos_token_id,
    )


@torch.no_grad()
def generate_answers(
    model,
    tok,
    rows: list[dict],
    batch_size: int = 32,
    max_new_tokens: int = 256,
    autocast_dtype: torch.dtype | None = None,
    progress: bool = True,
) -> tuple[list[str], list[int]]:
    """Greedy answers for `rows` (cut at the first '###'), plus the number of generated tokens.

    `tok` must pad on the left. `autocast_dtype` is for models whose weights are fp32 (a student in
    the middle of training): matmuls then run in half precision, as they do during training.
    """
    assert tok.padding_side == "left", "batched generation needs left padding"
    gen_cfg = greedy_config(tok, max_new_tokens)
    device = next(model.parameters()).device
    prompts = [build_prompt(r) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))  # similar lengths per batch
    preds: list[str] = [""] * len(rows)
    gen_tokens = [0] * len(rows)
    use_autocast = autocast_dtype is not None and device.type == "cuda" and autocast_dtype != torch.float32
    amp = torch.autocast("cuda", dtype=autocast_dtype) if use_autocast else contextlib.nullcontext()

    with amp:
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
            # use_model_defaults=False is required. Without it, transformers >= 4.50 replaces every
            # setting left at its library default (do_sample=False included) with the model's own
            # generation_config.json whenever that file was written by >= 4.50, e.g. every model we
            # save. Llama-3.2 ships do_sample=True, temperature=0.6, top_p=0.9, so saved students
            # would be *sampled* while hub-loaded models stay greedy.
            out = model.generate(**enc, generation_config=gen_cfg, use_model_defaults=False)
            new_tokens = out[:, enc["input_ids"].shape[1] :].tolist()
            for i, ids in zip(idx, new_tokens):
                if tok.eos_token_id in ids:
                    ids = ids[: ids.index(tok.eos_token_id)]
                while ids and ids[-1] == tok.pad_token_id:
                    ids.pop()
                gen_tokens[i] = len(ids)
                preds[i] = clean_generation(tok.decode(ids, skip_special_tokens=True))
            if progress:
                print(f"[gen] {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return preds, gen_tokens


_SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l(reference: str, prediction: str) -> float:
    """ROUGE-L F1 x 100 (stemmed). An empty prediction scores 0."""
    return _SCORER.score(reference, prediction)["rougeL"].fmeasure * 100 if prediction else 0.0


def score_records(rows: list[dict], preds: list[str], gen_tokens: list[int]) -> list[dict]:
    return [
        {
            "id": r["id"],
            "category": r["category"],
            "rougeL": round(rouge_l(r["response"], p), 4),
            "pred_words": len(p.split()),
            "ref_words": len(r["response"].split()),
            "gen_tokens": n,
            "prediction": p,
            "reference": r["response"],
        }
        for r, p, n in zip(rows, preds, gen_tokens)
    ]


def summarize(records: list[dict]) -> dict:
    by_cat: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        by_cat[rec["category"]].append(rec["rougeL"])
    return {
        "n": len(records),
        "rougeL": round(mean(r["rougeL"] for r in records), 3),
        "rougeL_by_category": {c: round(mean(v), 3) for c, v in sorted(by_cat.items())},
        "n_by_category": {c: len(v) for c, v in sorted(by_cat.items())},
        "avg_pred_words": round(mean(r["pred_words"] for r in records), 1),
        "avg_ref_words": round(mean(r["ref_words"] for r in records), 1),
        "empty_predictions": sum(1 for r in records if not r["prediction"]),
    }
