"""Gather every results/<run>/eval_<split>.json into one table.

    python -m src.collect_results                 # all runs, val split
    python -m src.collect_results --filter S1_    # e.g. compare the learning-rate sweep

Prints a Markdown table (paste into notes) and writes results/summary_<split>.csv.
"""
from __future__ import annotations

import argparse
import csv
import json

from src.common import RESULTS_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--filter", default="", help="only runs whose name contains this text")
    ap.add_argument("--sort", default="name", choices=["name", "rougeL"])
    args = ap.parse_args()

    rows = []
    for path in sorted(RESULTS_DIR.glob(f"*/eval_{args.split}.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        if args.filter not in s["name"]:
            continue
        rows.append(
            {
                "run": s["name"],
                "rougeL": s["rougeL"],
                "avg_pred_words": s["avg_pred_words"],
                "params_M": round(s["n_params"] / 1e6),
                "tok_per_s": s["timing"]["tokens_per_sec_batched"],
                **{f"cat:{c}": v for c, v in s["rougeL_by_category"].items()},
            }
        )
    if not rows:
        print(f"No results found for split={args.split!r} filter={args.filter!r}")
        return
    if args.sort == "rougeL":
        rows.sort(key=lambda r: r["rougeL"], reverse=True)

    cols = list(dict.fromkeys(k for r in rows for k in r))
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")

    out = RESULTS_DIR / f"summary_{args.split}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
