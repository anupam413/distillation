"""Build the fixed train/val/test split of databricks-dolly-15k.

Run once on the HPC login node (needs internet + access to the Llama tokenizer):
    python -m src.prepare_data

Steps:
  1. Load Dolly-15k, strip whitespace, drop empty rows and duplicate (instruction, context) pairs
     (duplicates could leak between train and test).
  2. Drop examples longer than --max_len tokens (prompt + response + EOS) under the Llama-3 tokenizer.
  3. Stratified split by category: --n_val / --n_test held out, proportional to category sizes.
  4. Shuffle train once with a fixed seed, so prefixes give nested data-budget subsets.

Writes data/{train,val,test}.jsonl and data/split_stats.json.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict

from src.common import DATA_DIR, build_prompt, load_tokenizer, save_json, write_jsonl

DOLLY_REPO = "databricks/databricks-dolly-15k"
DOLLY_FILE = "databricks-dolly-15k.jsonl"


def load_dolly() -> list[dict]:
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(DOLLY_REPO, DOLLY_FILE, repo_type="dataset")
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except Exception as err:  # fall back to the datasets library if the file layout changed
        print(f"[info] direct download failed ({err}); falling back to datasets.load_dataset")
        from datasets import load_dataset

        return list(load_dataset(DOLLY_REPO, split="train"))


def proportional_quotas(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Largest-remainder allocation of `total` held-out examples across categories."""
    n = sum(sizes.values())
    raw = {c: total * s / n for c, s in sizes.items()}
    quotas = {c: int(v) for c, v in raw.items()}
    leftover = total - sum(quotas.values())
    for c in sorted(raw, key=lambda c: raw[c] - quotas[c], reverse=True)[:leftover]:
        quotas[c] += 1
    return quotas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--n_val", type=int, default=500)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = load_dolly()
    stats: dict = {"source": DOLLY_REPO, "n_raw": len(raw), **vars(args)}

    # 1. clean + dedupe
    seen, rows = set(), []
    n_empty = n_dup = 0
    for i, r in enumerate(raw):
        ex = {
            "id": f"dolly-{i}",
            "category": r["category"].strip(),
            "instruction": (r.get("instruction") or "").strip(),
            "context": (r.get("context") or "").strip(),
            "response": (r.get("response") or "").strip(),
        }
        if not ex["instruction"] or not ex["response"]:
            n_empty += 1
            continue
        key = (ex["instruction"].lower(), ex["context"].lower())
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        rows.append(ex)
    stats["dropped_empty"], stats["dropped_duplicate"] = n_empty, n_dup

    # 2. length filter (same tokenizer family for teacher and student)
    tok = load_tokenizer(args.tokenizer)
    kept = []
    for ex in rows:
        n_tok = len(tok(build_prompt(ex))["input_ids"]) + len(
            tok(ex["response"], add_special_tokens=False)["input_ids"]
        ) + 1
        if n_tok <= args.max_len:
            ex["n_tokens"] = n_tok
            kept.append(ex)
    stats["dropped_too_long"] = len(rows) - len(kept)
    rows = kept

    # 3. stratified split
    rng = random.Random(args.seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for ex in rows:
        by_cat[ex["category"]].append(ex)
    for cat in sorted(by_cat):
        rng.shuffle(by_cat[cat])
    sizes = {c: len(v) for c, v in sorted(by_cat.items())}
    q_test = proportional_quotas(sizes, args.n_test)
    q_val = proportional_quotas(sizes, args.n_val)

    train, val, test = [], [], []
    for cat in sorted(by_cat):
        items = by_cat[cat]
        test += items[: q_test[cat]]
        val += items[q_test[cat] : q_test[cat] + q_val[cat]]
        train += items[q_test[cat] + q_val[cat] :]

    # 4. fixed global shuffle so that train prefixes are nested random subsets
    rng.shuffle(train)
    val.sort(key=lambda e: e["id"])
    test.sort(key=lambda e: e["id"])

    for name, split in [("train", train), ("val", val), ("test", test)]:
        write_jsonl(split, DATA_DIR / f"{name}.jsonl")
        stats[f"n_{name}"] = len(split)
        stats[f"categories_{name}"] = dict(sorted(Counter(e["category"] for e in split).items()))
    save_json(stats, DATA_DIR / "split_stats.json")

    print(json.dumps({k: v for k, v in stats.items() if not k.startswith("categories")}, indent=2))
    print("train categories:", stats["categories_train"])
    print("test  categories:", stats["categories_test"])


if __name__ == "__main__":
    main()
