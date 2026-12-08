"""Gather every results/<run>/eval_<split>.json into one table.

    python -m src.collect_results                          # all runs, val split
    python -m src.collect_results --filter S1_ --sort rougeL
    python -m src.collect_results --group_seeds --filter _f0.25    # mean +- SD over seeds (_s42, _s43, ...)
    python -m src.collect_results --split test --group_seeds       # final numbers for the paper

Prints a Markdown table (paste into notes) and writes results/summary_<split>[_by_seed].csv.
For whether a difference is real, use src/significance.py (paired bootstrap), not the SDs here.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from statistics import mean, stdev

from src.common import RESULTS_DIR

SEED_SUFFIX = re.compile(r"_s(\d+)$")


def load_rows(split: str, name_filter: str) -> list[dict]:
    rows = []
    for path in sorted(RESULTS_DIR.glob(f"*/eval_{split}.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        if name_filter not in s["name"]:
            continue
        info_path = path.parent / "run_info.json"
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        rows.append(
            {
                "run": s["name"],
                "rougeL": s["rougeL"],
                "avg_pred_words": s["avg_pred_words"],
                # % of answers that ran to the token limit without ending (mostly repetition loops)
                "unfinished_pct": (
                    round(100 * s["hit_max_new_tokens"] / s["n"], 1) if "hit_max_new_tokens" in s else ""
                ),
                "epoch": info.get("selected_epoch", ""),
                "params_M": round(s["n_params"] / 1e6),
                **{f"cat:{c}": v for c, v in s["rougeL_by_category"].items()},
            }
        )
    return rows


def group_by_seed(rows: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[SEED_SUFFIX.sub("", r["run"])].append(r)
    out = []
    for name, members in groups.items():
        scores = [m["rougeL"] for m in members]
        seeds = [m.group(1) if (m := SEED_SUFFIX.search(x["run"])) else "-" for x in members]
        cats = sorted({k for m in members for k in m if k.startswith("cat:")})
        out.append(
            {
                "group": name,
                "n_seeds": len(members),
                "rougeL_mean": round(mean(scores), 2),
                "rougeL_sd": round(stdev(scores), 2) if len(scores) > 1 else "",
                "per_seed": " ".join(f"{s}:{v:.2f}" for s, v in zip(seeds, scores)),
                "avg_pred_words": round(mean(m["avg_pred_words"] for m in members), 1),
                "unfinished_pct": (
                    round(mean(m["unfinished_pct"] for m in members), 1)
                    if all(m["unfinished_pct"] != "" for m in members) else ""
                ),
                **{c: round(mean(m[c] for m in members if c in m), 2) for c in cats},
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--filter", default="", help="only runs whose name contains this text")
    ap.add_argument("--sort", default="name", choices=["name", "rougeL"])
    ap.add_argument("--group_seeds", action="store_true", help="average runs that differ only in _s<seed>")
    args = ap.parse_args()

    rows = load_rows(args.split, args.filter)
    if not rows:
        print(f"No results found for split={args.split!r} filter={args.filter!r}")
        return
    key = "rougeL"
    if args.group_seeds:
        rows, key = group_by_seed(rows), "rougeL_mean"
    rows.sort(key=(lambda r: r[key]) if args.sort == "rougeL" else (lambda r: next(iter(r.values()))),
              reverse=args.sort == "rougeL")

    cols = list(dict.fromkeys(k for r in rows for k in r))
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")

    out = RESULTS_DIR / f"summary_{args.split}{'_by_seed' if args.group_seeds else ''}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
